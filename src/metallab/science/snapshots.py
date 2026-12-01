"""Read committed objects into private, independent Git worktrees."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import uuid
from pathlib import Path, PurePosixPath

GIT = shutil.which("git", path="/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin") or "/usr/bin/git"
SHA = re.compile(r"[a-f0-9]{40}(?:[a-f0-9]{24})?")
SOURCE_SUFFIXES = {".rs", ".cpp", ".cc", ".c", ".h", ".hpp", ".metal", ".mm", ".py"}
MAX_TREE_BYTES = 2 * 1024**3
MAX_ENTRIES = 100_000


class ScienceError(ValueError):
    """Actionable error that is safe for the local API to display."""


def git(cwd, *args, data=None, env=None, check=True, timeout=90):
    settings = {
        "PATH": "/usr/bin:/bin",
        "LC_ALL": "C",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_NO_REPLACE_OBJECTS": "1",
        "GIT_OPTIONAL_LOCKS": "0",
        "GIT_ALLOW_PROTOCOL": "",
        "GIT_LFS_SKIP_SMUDGE": "1",
    }
    settings.update(env or {})
    command = [
        GIT,
        "--no-pager",
        "-c",
        "core.hooksPath=/dev/null",
        "-c",
        "core.fsmonitor=false",
        "-c",
        "core.untrackedCache=false",
        "-c",
        "core.attributesFile=/dev/null",
        "-c",
        "credential.helper=",
        "-c",
        "commit.gpgsign=false",
        "-c",
        "gc.auto=0",
        "-c",
        "maintenance.auto=false",
        "-c",
        "protocol.allow=never",
        *args,
    ]
    result = subprocess.run(
        command, check=False, cwd=cwd, env=settings, input=data, capture_output=True, timeout=timeout
    )
    if check and result.returncode:
        raise ScienceError(
            "Git could not resolve or copy the requested committed inputs. Check the revision and repository integrity."
        )
    return result


def _out(cwd, *args, **kwargs):
    return git(cwd, *args, **kwargs).stdout.decode("utf-8", "strict").strip()


def _private_dir(path):
    if path.is_symlink():
        raise ScienceError("The managed directory must be a private local directory.")
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.stat().st_uid != os.getuid() or path.stat().st_mode & 0o077:
        raise ScienceError("Set owner-only permissions on the managed snapshot directory.")
    return path


def _tree(repo, commit, **kwargs):
    rows = git(repo, "ls-tree", "-r", "-t", "-l", "-z", commit, **kwargs).stdout
    if len(rows) > 32 * 1024**2:
        raise ScienceError("The tree exceeds the snapshot metadata limit.")
    entries = []
    for row in rows.split(b"\0"):
        if row:
            head, path = row.split(b"\t", 1)
            mode, _kind, oid, size = head.split()
            entries.append(
                (
                    mode.decode(),
                    oid.decode(),
                    int(size) if size != b"-" else 0,
                    path.decode("utf-8", "strict"),
                )
            )
    return entries


def _owned(managed_root, snap):
    ident = snap.get("id", "")
    if not isinstance(ident, str) or not re.fullmatch("[a-f0-9]{32}", ident):
        raise ScienceError("Invalid snapshot identity.")
    shelf = _private_dir(Path(managed_root).resolve() / "snapshots")
    directory = shelf / ident
    if directory.resolve() != directory:
        raise ScienceError("Snapshot ownership changed.")
    marker = directory / "registry.json"
    if not marker.is_file() or marker.is_symlink():
        raise ScienceError("Snapshot registry is missing.")
    record = json.loads(marker.read_text())
    if record["commit"] != snap.get("commit") or record["id"] != ident:
        raise ScienceError("The registered base revision has changed.")
    if record.get("repository") != str(directory / "repository.git") or record.get("path") != str(
        directory / "baseline"
    ):
        raise ScienceError("The registered source paths no longer match their owned directory.")
    for name in ("repository.git", "baseline"):
        item = directory / name
        identity_key = "repository_identity" if name == "repository.git" else "baseline_identity"
        if identity_key not in record:
            raise ScienceError(
                "Register this engine revision again to create an inode-verified worktree for new source proposals. Earlier measurements remain readable."
            )
        if (
            item.resolve() != item
            or not item.is_dir()
            or record.get(identity_key) != [item.stat().st_dev, item.stat().st_ino]
        ):
            raise ScienceError("Managed worktree ownership changed.")
    return directory, record


def snapshot(checkout, revision, managed_root):
    source = Path(checkout).expanduser().resolve(strict=True)
    if not source.is_dir() or not (source / ".git").exists():
        raise ScienceError("Select the root directory of a local Git checkout.")
    if not isinstance(revision, str) or not re.fullmatch(
        r"(?![-./])(?!.*\.\.)[A-Za-z0-9_./-]{1,200}", revision
    ):
        raise ScienceError("Choose HEAD, a commit, or a named branch or tag.")
    root = Path(managed_root).expanduser().resolve()
    if root == source or source in root.parents:
        raise ScienceError("Choose a workspace outside the source checkout.")
    shelf = _private_dir(root / "snapshots")
    ident = uuid.uuid4().hex
    directory = shelf / ident
    directory.mkdir(mode=0o700)
    original = directory.stat()
    try:
        return _build_snapshot(source, revision, ident, directory)
    except BaseException:
        # A failed registration only owns this newly created identity. An
        # unexpected filesystem replacement requires manual investigation.
        if (
            directory.resolve() == directory
            and os.path.samestat(original, directory.stat())
            and shutil.rmtree.avoids_symlink_attacks
        ):
            shutil.rmtree(directory)
        raise


def _build_snapshot(source, revision, ident, directory):
    # Source-side commands read metadata only. Worktree operations use our own
    # config, object store, index and detached refs.
    commit = _out(source, "rev-parse", "--verify", "--end-of-options", revision + "^{commit}")
    if not SHA.fullmatch(commit):
        raise ScienceError("The selected revision could not be resolved.")
    if len(commit) != 40:
        raise ScienceError("This release supports SHA-1 format Git repositories.")
    objects = _out(source, "rev-parse", "--path-format=absolute", "--git-path", "objects")
    shallow = _out(source, "rev-parse", "--is-shallow-repository") == "true"
    source_index = Path(_out(source, "rev-parse", "--path-format=absolute", "--git-path", "index"))
    head = _out(source, "rev-parse", "HEAD")
    repo = directory / "repository.git"
    git(directory, "init", "--quiet", "--bare", "--template=", str(repo))
    # The committed tree retains link blobs. Every materialized worktree treats
    # their target text as a regular file, including links into developer homes.
    git(repo, "config", "--local", "core.symlinks", "false")
    # Quoted alternate syntax handles colons and avoids interpreting another
    # path. This environment exists only while reading the source snapshot.
    alt = {"GIT_ALTERNATE_OBJECT_DIRECTORIES": json.dumps(objects, ensure_ascii=False)}
    tree = _out(repo, "rev-parse", commit + "^{tree}", env=alt)
    entries = _tree(repo, commit, env=alt)
    if len(entries) > MAX_ENTRIES or sum(row[2] for row in entries) > MAX_TREE_BYTES:
        raise ScienceError("The selected tree exceeds the local snapshot size limit.")
    oids = {tree, commit}
    for mode, oid, size, name in entries:
        if mode == "160000":
            raise ScienceError(
                "This revision uses submodules. Register a checkout with a fully self-contained engine tree."
            )
        oids.add(oid)
    # Git histories in engine repositories may contain many gigabytes. Copy the
    # exact tree and commit, then retain a bounded history of commit subjects.
    history = (
        git(
            repo,
            "log",
            "--no-show-signature",
            "--format=%H%x00%s",
            "-n",
            "120",
            commit,
            env=alt,
            check=False,
        )
        .stdout.decode("utf-8", "replace")
        .splitlines()
    )
    (directory / "history.json").write_text(
        json.dumps([line.split("\0", 1) for line in history if "\0" in line])
    )
    git(
        repo,
        "pack-objects",
        "--no-reuse-delta",
        str(repo / "objects" / "pack" / "pack"),
        data=("\n".join(sorted(oids)) + "\n").encode(),
        env=alt,
        timeout=240,
    )
    (repo / "shallow").write_text(commit + "\n")
    git(repo, "update-ref", "refs/heads/snapshot", commit)
    worktree = directory / "baseline"
    git(repo, "worktree", "add", "--detach", "--quiet", str(worktree), commit)
    for mode, _, _, name in entries:
        target = worktree / name
        if mode == "120000":
            if target.is_symlink() or not target.is_file():
                raise ScienceError("Git failed to materialize a tracked link as inert text.")
            target.chmod(0o400)
        elif mode in {"100755", "100644"}:
            target.chmod(0o500 if mode == "100755" else 0o400)
    # Compare the original index and worktree to their actual HEAD without
    # running its configured filters, diff drivers, fsmonitor or hooks.
    dirty = None
    if source_index.is_file():
        shadow = directory / "inspection.index"
        shutil.copyfile(source_index, shadow)
        check_env = {
            **alt,
            "GIT_INDEX_FILE": str(shadow),
            "GIT_WORK_TREE": str(source),
            "GIT_DIR": str(repo),
        }
        status = git(
            source,
            "diff-index",
            "--quiet",
            "--no-ext-diff",
            "--ignore-submodules=all",
            head,
            "--",
            env=check_env,
            check=False,
        )
        untracked = git(
            source,
            "ls-files",
            "--others",
            "--exclude-standard",
            "--directory",
            "-z",
            env=check_env,
            check=False,
        )
        if status.returncode in (0, 1) and not untracked.returncode:
            dirty = bool(status.returncode or untracked.stdout)
        shadow.unlink()
    lfs = [
        name
        for mode, _, size, name in entries
        if mode == "100644"
        and 100 <= size <= 1024
        and (worktree / name).read_bytes().startswith(b"version https://git-lfs.github.com/spec/v1\n")
    ]
    if lfs:
        raise ScienceError(
            "The committed tree contains Git LFS pointers. Register a self-contained source revision."
        )
    # Only explicitly recognized public upstreams receive outbound links.
    address = _out(source, "config", "--local", "--get", "remote.origin.url", check=False)
    upstream = None
    for project in ("HENK0O/mlxl3", "ml-explore/mlx-lm", "ml-explore/mlx"):
        if address.removesuffix(".git").lower() in (
            f"https://github.com/{project}".lower(),
            f"git@github.com:{project}".lower(),
        ):
            upstream = f"https://github.com/{project}"
    result = {
        "id": ident,
        "commit": commit,
        "tree": tree,
        "path": str(worktree),
        "repository": str(repo),
        "upstream": upstream,
        "dirty": dirty,
        "shallow_source": shallow,
        "inert_symlinks": sum(mode == "120000" for mode, _, _, _ in entries),
        "history_depth": len(history),
        "extractor": "git-object-v1",
        "repository_identity": [repo.stat().st_dev, repo.stat().st_ino],
        "baseline_identity": [worktree.stat().st_dev, worktree.stat().st_ino],
    }
    (directory / "registry.json").write_text(json.dumps(result, sort_keys=True))
    return result


def validate_patch(patch, allowed_paths):
    if (
        not isinstance(patch, str)
        or len(patch.encode()) > 48 * 1024
        or len(patch.splitlines()) > 500
        or "\0" in patch
    ):
        raise ScienceError("Submit a UTF-8 unified diff under 48 KiB and 500 lines.")
    allowed = set(allowed_paths)
    targets = []
    for line in patch.splitlines():
        if line.startswith(("diff --git ", "--- ", "+++ ")):
            if line.startswith("diff --git "):
                match = re.fullmatch(r"diff --git a/([\w./-]+) b/([\w./-]+)", line, re.ASCII)
                if not match or match[1] != match[2]:
                    raise ScienceError(
                        "Only in-place edits to existing approved source files are supported."
                    )
                targets.append(match[1])
                path = match[1]
            else:
                prefix = "--- a/" if line.startswith("--- ") else "+++ b/"
                if not line.startswith(prefix) or not targets:
                    raise ScienceError("A patch header has no matching approved file.")
                path = line[len(prefix) :]
                if path != targets[-1]:
                    raise ScienceError("Patch file headers disagree.")
            parts = PurePosixPath(path).parts
            protected = re.compile(
                r"(^|[._-])(tests?|benches|benchmarks?|bench|setup|build|conftest|validat(?:e|or|ion)s?|harness|scor(?:e|er|ing)|conformance|fixtures?|protocol)([._-]|$)",
                re.IGNORECASE,
            )
            if (
                path not in allowed
                or PurePosixPath(path).as_posix() != path
                or path.startswith("/")
                or any(p.startswith(".") or protected.search(p) for p in parts)
                or PurePosixPath(path).suffix not in SOURCE_SUFFIXES
            ):
                raise ScienceError("The diff changes a path outside the approved engine source scope.")
        elif line.startswith(
            (
                "old mode",
                "new mode",
                "new file",
                "deleted file",
                "rename ",
                "copy ",
                "Binary files",
                "GIT binary patch",
            )
        ):
            raise ScienceError("Binary, mode, rename, copy, deletion and creation patches are unsupported.")
        elif not line.startswith((" ", "+", "-", "@@", "index ", "\\ No newline at end of file")):
            raise ScienceError("Unrecognized unified diff record.")
    if not targets or len(targets) > 4 or len(set(targets)) != len(targets):
        raise ScienceError("Select between one and four distinct approved engine source files.")
    return targets


def review_patch(snap, managed_root, patch, allowed_paths, job_id):
    targets = validate_patch(patch, allowed_paths)
    directory, record = _owned(managed_root, snap)
    if not isinstance(job_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", job_id):
        raise ScienceError("Invalid experiment identity.")
    repo = directory / "repository.git"
    base_modes = {}
    for name in targets:
        mode = _out(repo, "ls-tree", record["commit"], "--", name).split(" ", 1)[0]
        base_modes[name] = mode
        if mode not in {"100644", "100755"}:
            raise ScienceError("Each changed path must be a regular file tracked at the base commit.")
    candidates = _private_dir(directory / "candidates")
    candidate = candidates / uuid.uuid4().hex
    git(repo, "worktree", "add", "--quiet", "--detach", str(candidate), record["commit"])
    payload = patch.encode()
    try:
        git(candidate, "apply", "--index", "--check", "--whitespace=nowarn", "-", data=payload)
        git(candidate, "apply", "--index", "--whitespace=nowarn", "-", data=payload)
        actual = git(candidate, "diff", "--cached", "--name-only", "-z").stdout.decode().split("\0")[:-1]
        for name, mode in base_modes.items():
            staged = _out(candidate, "ls-files", "--stage", "--", name)
            if not staged.startswith(mode + " "):
                raise ScienceError("The patch changed a tracked source file mode.")
        if set(actual) != set(targets):
            raise ScienceError("The staged change differs from the authorized path list.")
    except Exception:
        git(repo, "worktree", "remove", "--force", str(candidate))
        raise
    normalized = git(candidate, "diff", "--cached", "--no-ext-diff", "--no-textconv").stdout
    result = {
        "job_id": job_id,
        "base": record["commit"],
        "paths": targets,
        "path": str(candidate),
        "worktree_identity": [candidate.stat().st_dev, candidate.stat().st_ino],
        "sha256": hashlib.sha256(normalized).hexdigest(),
        "patch": normalized.decode(),
        "execution": "review_only",
        "validation": "Run paired control and candidate measurements on a verified worker.",
    }
    (candidates / (candidate.name + ".json")).write_text(json.dumps(result, sort_keys=True))
    return result


def allocated_bytes(path: Path) -> int:
    """Estimate allocated blocks without following symbolic links."""
    if path.is_symlink() or not path.is_dir():
        return 0
    total = 0
    for folder, dirs, names in os.walk(path, followlinks=False):
        for item in (Path(folder), *(Path(folder) / name for name in (*dirs, *names))):
            try:
                # Directories are counted when visited rather than from their parent.
                if item == Path(folder) or item.is_symlink() or not item.is_dir():
                    total += item.lstat().st_blocks * 512
            except FileNotFoundError:
                continue
    return total


def inspect_recovery(managed_root, *, sizes=False):
    """Dry-run inventory of complete registrations and interrupted directories."""
    shelf = Path(managed_root).resolve() / "snapshots"
    if not shelf.exists():
        return []
    if shelf.is_symlink():
        raise ScienceError("Snapshot ownership changed.")
    results: list[dict] = []
    for path in sorted(shelf.iterdir()):
        if not re.fullmatch("[a-f0-9]{32}", path.name) or path.resolve() != path:
            continue
        usage = {"allocated_bytes": allocated_bytes(path)} if sizes else {}
        marker = path / "registry.json"
        if not marker.is_file() or marker.is_symlink():
            results.append({"snapshot_id": path.name, "status": "incomplete snapshot", **usage})
            continue
        try:
            record = json.loads(marker.read_text())
            _owned(managed_root, record)
        except (ValueError, OSError, KeyError):
            results.append({"snapshot_id": path.name, "status": "ownership changed", **usage})
            continue
        results.append(
            {"snapshot_id": path.name, "commit": record["commit"], "status": "registered", **usage}
        )
        candidates = path / "candidates"
        if candidates.resolve() != candidates or not candidates.is_dir():
            continue
        for worktree in sorted(candidates.iterdir()):
            if not re.fullmatch("[a-f0-9]{32}", worktree.name):
                continue
            review_path = candidates / f"{worktree.name}.json"
            status = "unregistered candidate"
            job = None
            if review_path.is_file() and not review_path.is_symlink():
                try:
                    review = json.loads(review_path.read_text())
                    job = review["job_id"]
                    if (
                        worktree.resolve() == worktree
                        and review.get("path") == str(worktree)
                        and review.get("worktree_identity")
                        == [worktree.stat().st_dev, worktree.stat().st_ino]
                    ):
                        status = "registered candidate"
                    else:
                        status = "ownership changed"
                except (OSError, ValueError, KeyError):
                    status = "ownership changed"
            results.append(
                {
                    "snapshot_id": path.name,
                    "job_id": job,
                    "candidate_id": worktree.name,
                    "status": status,
                    **({"allocated_bytes": allocated_bytes(worktree)} if sizes else {}),
                }
            )
    return results


def _review_markers_only(directory, commit):
    if directory.is_symlink():
        return False
    if not directory.exists():
        return True
    if not directory.is_dir():
        return False
    for marker in directory.iterdir():
        if (
            marker.is_symlink()
            or not marker.is_file()
            or not re.fullmatch(r"[a-f0-9]{32}\.json", marker.name)
        ):
            return False
        review = json.loads(marker.read_text())
        if review.get("base") != commit or review.get("path") != str(directory / marker.stem):
            return False
    return True


def cleanup_unused_snapshot(managed_root, snapshot_id, *, registered_ids, confirm=False, preview_key=None):
    """Remove an unreferenced and unchanged source copy after a fresh preview."""
    if not re.fullmatch("[a-f0-9]{32}", snapshot_id) or snapshot_id in registered_ids:
        raise ScienceError("Registered source copies are kept for their engines and past reports.")
    shelf = Path(managed_root).resolve() / "snapshots"
    original = shelf / snapshot_id
    marker = original / "registry.json"
    if shelf.is_symlink() or original.is_symlink() or marker.is_symlink() or not marker.is_file():
        raise ScienceError("Select an intact MetalLab source copy.")
    directory, record = _owned(managed_root, json.loads(marker.read_text()))
    if directory != original or directory.stat().st_uid != os.getuid():
        raise ScienceError("The source copy no longer belongs to MetalLab.")
    baseline = directory / "baseline"
    if (
        {path.name for path in directory.iterdir()}
        - {"baseline", "repository.git", "registry.json", "history.json", "candidates"}
        or not _review_markers_only(directory / "candidates", record["commit"])
        or _out(baseline, "rev-parse", "HEAD") != record["commit"]
        or git(baseline, "status", "--porcelain", "--untracked-files=all").stdout
        or git(baseline, "ls-files", "--others", "-z").stdout
    ):
        raise ScienceError("This source copy has edits or candidate files. Review them before cleanup.")
    stamp = directory.stat()
    key = hashlib.sha256(
        f"{snapshot_id}:{stamp.st_dev}:{stamp.st_ino}:{stamp.st_ctime_ns}".encode()
    ).hexdigest()
    result = {
        "snapshot_id": snapshot_id,
        "commit": record["commit"],
        "allocated_bytes": allocated_bytes(directory),
        "status": "preview",
        "preview_key": key,
    }
    if confirm:
        if preview_key != key or not shutil.rmtree.avoids_symlink_attacks:
            raise ScienceError("Preview the same source copy again before removing it.")
        if not os.path.samestat(stamp, directory.lstat()):
            raise ScienceError("The source copy changed after inspection.")
        shutil.rmtree(directory)
        result["status"] = "removed"
    return result


def cleanup_worktree(snap, managed_root, job_id, *, active_job_ids, confirm=False):
    """Remove only the unchanged, registered worktree for one experiment."""
    if not isinstance(job_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", job_id):
        raise ScienceError("Invalid experiment identity.")
    if job_id in active_job_ids:
        raise ScienceError("This experiment still holds a worktree lease.")
    directory, record = _owned(managed_root, snap)
    candidates = directory / "candidates"
    if candidates.resolve() != candidates or not candidates.is_dir():
        raise ScienceError("No registered worktree for this experiment.")
    matches = []
    for path in candidates.glob("*.json"):
        if path.resolve() != path or not re.fullmatch("[a-f0-9]{32}", path.stem):
            continue
        if json.loads(path.read_text()).get("job_id") == job_id:
            matches.append(path)
    if len(matches) != 1:
        raise ScienceError("Exactly one registered worktree must match the experiment identity.")
    marker = matches[0]
    with os.fdopen(os.open(marker, os.O_RDONLY | os.O_NOFOLLOW), "r") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ScienceError("The candidate worktree is leased.") from exc
        review = json.load(lock)
        candidate = candidates / marker.stem
        if (
            review.get("job_id") != job_id
            or review.get("base") != record["commit"]
            or review.get("path") != str(candidate)
        ):
            raise ScienceError("Registered candidate identity changed.")
        result = {
            "snapshot_id": snap["id"],
            "job_id": job_id,
            "paths": [f"candidates/{candidate.name}"],
            "patch_sha256": review["sha256"],
            "status": "preview",
        }
        if not candidate.exists() and not candidate.is_symlink():
            return {**result, "status": "already absent", "bytes": 0}
        if (
            candidate.resolve() != candidate
            or candidate.stat().st_uid != os.getuid()
            or [candidate.stat().st_dev, candidate.stat().st_ino] != review.get("worktree_identity")
            or Path(_out(candidate, "rev-parse", "--path-format=absolute", "--git-common-dir"))
            != directory / "repository.git"
            or _out(candidate, "rev-parse", "HEAD") != record["commit"]
        ):
            raise ScienceError("The worktree no longer belongs to its registered snapshot.")
        actual = git(candidate, "diff", "--cached", "--no-ext-diff", "--no-textconv").stdout
        changed = git(candidate, "diff", "--quiet", "--no-ext-diff", check=False).returncode
        unknown = git(candidate, "ls-files", "--others", "-z").stdout
        if changed or unknown or hashlib.sha256(actual).hexdigest() != review["sha256"]:
            raise ScienceError(
                "The candidate has changes beyond the reviewed patch. Preserve them before cleanup."
            )
        result["bytes"] = sum(
            (Path(root) / name).lstat().st_size for root, _, files in os.walk(candidate) for name in files
        )
        if confirm is True:
            git(directory / "repository.git", "worktree", "remove", "--force", str(candidate))
            result["status"] = "removed"
        return result
