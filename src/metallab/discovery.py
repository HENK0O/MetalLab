"""Discover local input candidates without hashing or importing checkpoint code."""

import os
import platform
import re
import shlex
import subprocess
import sys
import time
from itertools import islice
from pathlib import Path
from typing import NotRequired, TypedDict

from .adapters.identity import checkpoint_metadata, installed_mlxl3_paths, json_file, probe_installed_mlxl3
from .adapters.runner import AdapterError
from .hub_cache import is_hub_snapshot
from .science.snapshots import git

MAX_DIRECTORIES = 512
MAX_CHILDREN = 256
MAX_MODELS = 100
MODEL_DEPTH = 4


def _entries(folder: Path, limit: int = MAX_CHILDREN) -> tuple[list[os.DirEntry[str]], bool]:
    try:
        with os.scandir(folder) as entries:
            listing = list(islice(entries, limit + 1))
    except (OSError, ValueError):
        return [], False
    return sorted(listing[:limit], key=lambda entry: entry.name.lower()), len(listing) > limit


class ModelCandidate(TypedDict):
    path: str
    name: str
    kind: str
    source: str
    architecture: str | None
    size_bytes: int | None
    context_limit: int | None
    ready: bool
    reason: str
    preparation_command: NotRequired[str]


def inspect_candidate(path: str | Path, *, source: str = "Selected folder") -> ModelCandidate:
    """Report preliminary eligibility. Registration still verifies full manifests and file digests."""
    candidate = Path(path).expanduser().resolve(strict=True)
    result: ModelCandidate = {
        "path": str(candidate),
        "name": candidate.stem if candidate.suffix.lower() == ".gguf" else candidate.name,
        "kind": "unsupported",
        "source": source,
        "architecture": None,
        "size_bytes": None,
        "context_limit": None,
        "ready": False,
        "reason": "",
    }
    if candidate.is_file() and candidate.suffix.lower() == ".gguf":
        return {
            **result,
            "size_bytes": candidate.stat().st_size,
            "reason": "GGUF requires a different inference engine. Find an EXL3 or MLX safetensors checkpoint.",
        }
    if not candidate.is_dir():
        result["reason"] = "Choose a directory containing model weights and a tokenizer."
        return result
    try:
        files, config, _, kind = checkpoint_metadata(candidate, lightweight=True)
        text_config = config.get("text_config", config)
        limit = text_config.get("max_position_embeddings") if isinstance(text_config, dict) else None
        return {
            **result,
            "kind": kind,
            "architecture": config["model_type"],
            "size_bytes": sum(file.stat().st_size for file in files if file.suffix == ".safetensors"),
            "context_limit": limit if type(limit) is int and limit > 0 else None,
            "ready": True,
        }
    except (AdapterError, OSError) as exc:
        if is_hub_snapshot(candidate) and any(
            entry.is_symlink()
            and (
                entry.name in {"config.json", "special_tokens_map.json", "vocab.json", "merges.txt"}
                or entry.name.startswith("tokenizer")
                or entry.name.endswith((".safetensors", ".safetensors.index.json"))
            )
            for entry in _entries(candidate)[0]
        ):
            model_name = re.sub(r"[^A-Za-z0-9._-]", "-", candidate.parent.parent.name[8:])[:80]
            output = f"./{model_name}-{candidate.name[:8]}-prepared"
            result["reason"] = (
                "This snapshot uses cached links. Prepare a local copy, then search the new folder."
            )
            result["preparation_command"] = shlex.join(
                ["metallab", "model", "prepare-cache", str(candidate), "--output", output]
            )
        else:
            result["reason"] = (
                str(exc) if isinstance(exc, AdapterError) else "Checkpoint files are unreadable."
            )
    return result


def _model_roots(home: Path) -> list[tuple[Path, str]]:
    hf_home = Path(os.environ.get("HF_HOME") or home / ".cache" / "huggingface")
    hub = Path(os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE") or hf_home / "hub")
    support = home / "Library" / "Application Support"
    return [
        (support / "io.mlxl3.desktop" / "Models", "MLXL3 Desktop"),
        (support / "MLXL3 Desktop" / "Models", "MLXL3 Desktop"),
        (home / "Models", "Models"),
        (home / "models", "Models"),
        (hub, "Hugging Face cache"),
        (home / ".lmstudio" / "models", "LM Studio"),
        (support / "LM Studio" / "models", "LM Studio"),
    ]


def find_models(*, folder: str | None = None) -> dict:
    """Scan known stores or one user-selected location with fixed search limits."""
    if folder:
        selected = Path(folder).expanduser().resolve(strict=True)
        if not selected.is_dir() and not selected.is_file():
            raise ValueError("Choose a model directory or GGUF file.")
        roots = [(selected, "Selected folder")]
    else:
        roots = _model_roots(Path.home())
    found: dict[str, ModelCandidate] = {}
    searched: list[str] = []
    visited: set[Path] = set()
    truncated = False
    for location, source in roots:
        try:
            root = location.expanduser().resolve(strict=True)
        except OSError:
            continue
        if root.is_file() and folder:
            return {"items": [inspect_candidate(root)], "searched": [str(root.parent)], "truncated": False}
        if not root.is_dir() or str(root) in searched:
            continue
        searched.append(str(root))
        pending = [(root, 0)]
        while pending and len(visited) < MAX_DIRECTORIES and len(found) < MAX_MODELS:
            candidate, depth = pending.pop()
            if candidate in visited:
                continue
            visited.add(candidate)
            entries, capped = _entries(candidate)
            truncated |= capped
            model_files = any(
                entry.name == "config.json" or entry.name.endswith(".safetensors") for entry in entries
            )
            if source == "Hugging Face cache":
                if depth == 3 and any(entry.name == "model_index.json" for entry in entries):
                    # Diffusers pipeline snapshots contain separate non-text components.
                    continue
                model_files = model_files and depth == 3
            if model_files:
                try:
                    item = inspect_candidate(candidate, source=source)
                except (OSError, RuntimeError):
                    continue
                if (
                    source == "Hugging Face cache"
                    and candidate.parent.name == "snapshots"
                    and candidate.parent.parent.name.startswith("models--")
                ):
                    item["name"] = "/".join(
                        candidate.parent.parent.name.removeprefix("models--").split("--")
                    )
                found[item["path"]] = item
                continue
            children = []
            for entry in entries:
                if entry.name.startswith(".") or entry.is_symlink():
                    continue
                if entry.name.lower().endswith(".gguf") and entry.is_file(follow_symlinks=False):
                    try:
                        item = inspect_candidate(entry.path, source=source)
                    except OSError:
                        continue
                    found[item["path"]] = item
                    if len(found) >= MAX_MODELS:
                        truncated = True
                        break
                elif entry.is_dir(follow_symlinks=False):
                    if source == "Hugging Face cache" and not (
                        depth == 0
                        and entry.name.startswith("models--")
                        or depth == 1
                        and entry.name == "snapshots"
                        or depth == 2
                        and re.fullmatch(r"[a-f0-9]{40}", entry.name)
                    ):
                        continue
                    if depth >= MODEL_DEPTH:
                        truncated = True
                    elif entry.name not in {"blobs", "refs", "node_modules", "__pycache__"}:
                        children.append((Path(entry.path), depth + 1))
            pending.extend(reversed(children))
        truncated |= bool(pending)
    return {
        "items": sorted(
            found.values(), key=lambda item: (not item["ready"], item["name"].lower(), item["path"])
        ),
        "searched": searched,
        "truncated": truncated,
    }


def _directories(folder: Path, limit: int = MAX_CHILDREN) -> list[Path]:
    entries, _ = _entries(folder, limit)
    return [
        Path(entry.path)
        for entry in entries
        if not entry.name.startswith(".") and entry.is_dir(follow_symlinks=False)
    ]


def _project_checkouts(kind: str, home: Path, project: Path) -> list[Path]:
    source_root = Path(__file__).resolve().parents[2]
    patterns = ("mlxl3",) if kind == "mlxl3" else ("mlx-lm", "mlx_lm")
    bases = [
        project,
        project.parent,
        source_root.parent,
        home,
        home / "Code",
        home / "Developer",
        home / "Projects",
        home / "Documents",
        home / "Documents" / "Code",
    ]
    sources = [
        child
        for base in dict.fromkeys(bases)
        for child in [base, *_directories(base)]
        if any(pattern in child.name.lower() for pattern in patterns) and (child / ".git").exists()
    ]
    return list(dict.fromkeys(sources))


def _source_options(kind: str, home: Path, project: Path):
    projects = _project_checkouts(kind, home, project)
    yield from projects
    for repo in projects:
        for name in ("worktrees", "build", "checkouts"):
            yield from (path for path in _directories(repo / name) if (path / ".git").exists())
    if kind == "mlx-lm":
        uv = Path(os.environ.get("UV_CACHE_DIR") or home / ".cache" / "uv")
        for package in _directories(uv / "git-v1" / "checkouts", 48):
            for checkout in _directories(package, 48):
                if (checkout / "mlx_lm" / "generate.py").is_file() and (checkout / ".git").exists():
                    yield checkout


def _find_checkout(kind: str, commit: str, home: Path, project: Path) -> tuple[str | None, str | None]:
    deadline = time.monotonic() + 8
    marker = "Cargo.lock" if kind == "mlxl3" else "mlx_lm/generate.py"
    seen: set[Path] = set()
    for path in _source_options(kind, home, project):
        if path in seen:
            continue
        remaining = deadline - time.monotonic()
        if len(seen) >= 128 or remaining <= 0:
            break
        seen.add(path)
        try:
            rev = (
                git(
                    path,
                    "rev-parse",
                    "--verify",
                    "--end-of-options",
                    f"{commit}^{{commit}}",
                    check=False,
                    timeout=min(remaining, 1),
                )
                .stdout.decode()
                .strip()
            )
            if not re.fullmatch(r"[a-f0-9]{40}", rev) or not rev.startswith(commit):
                continue
            exists = git(path, "cat-file", "-e", f"{rev}:{marker}", check=False, timeout=1)
            if exists.returncode == 0:
                return str(path), rev
        except (OSError, subprocess.TimeoutExpired, UnicodeError):
            continue
    return None, None


def _desktop_runtime(home: Path) -> tuple[Path, dict] | None:
    for executable in installed_mlxl3_paths(home):
        try:
            return executable, probe_installed_mlxl3(executable)
        except (OSError, ValueError, RuntimeError):
            continue
    return None


def _mlx_lm_runtimes(home: Path, project: Path):
    prefixes = [
        Path(sys.prefix),
        project / ".venv",
        home / ".venvs" / "mlx-lm",
        home / ".virtualenvs" / "mlx-lm",
        *[repo / ".venv" for repo in _project_checkouts("mlx-lm", home, project)],
    ]
    for prefix in dict.fromkeys(prefixes):
        binary = Path(sys.executable) if prefix == Path(sys.prefix) else prefix / "bin" / "python"
        if not binary.is_file() or not os.access(binary, os.X_OK):
            continue
        for lib in _directories(prefix / "lib", 24):
            if not lib.name.startswith("python3."):
                continue
            site = lib / "site-packages"
            if not (site / "mlx_lm" / "generate.py").is_file():
                continue
            for package in _directories(site, 512):
                if package.name.startswith("mlx_lm-") and package.name.endswith(".dist-info"):
                    try:
                        data = json_file(package / "direct_url.json", limit=64 * 1024)
                        vcs = data.get("vcs_info")
                        commit = (
                            vcs.get("commit_id")
                            if isinstance(vcs, dict) and vcs.get("vcs") == "git"
                            else None
                        )
                        if isinstance(commit, str) and re.fullmatch(r"[a-f0-9]{40}", commit):
                            yield binary, commit
                    except (OSError, AdapterError):
                        continue


def find_engine(kind: str, *, project_root: Path | None = None) -> dict:
    """Resolve a trusted installed runtime with a matching local Git commit."""
    if kind not in {"mlxl3", "mlx-lm"}:
        return {"ready": False, "reason": "Choose an EXL3 or MLX safetensors checkpoint."}
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return {"ready": False, "reason": "Native inference requires an Apple Silicon Mac."}
    home = Path.home()
    project = (project_root or Path.cwd()).resolve()
    runtime_info: dict = {}
    if kind == "mlxl3":
        runtime = _desktop_runtime(home)
        if runtime:
            executable, runtime_info = runtime
            runtimes = [(executable, runtime_info["commit"])]
        else:
            runtimes = []
        name = "MLXL3 Desktop"
    else:
        runtimes = list(_mlx_lm_runtimes(home, project))
        name = "MLX-LM"
    if not runtimes:
        return {
            "ready": False,
            "reason": f"No compatible {name} runtime was found. Add your installed runtime in Advanced setup.",
        }
    for executable, commit in runtimes[:4]:
        path, revision = _find_checkout(kind, commit, home, project)
        if path is not None:
            return {
                "name": name,
                "adapter": kind,
                "ready": True,
                "reason": "",
                "path": path,
                "revision": revision,
                "executable": str(executable),
                "runtime_info": runtime_info,
            }
    executable, commit = runtimes[0]
    if kind == "mlxl3":
        return {
            "name": name,
            "adapter": kind,
            "ready": True,
            "reason": "Uses MLXL3 Desktop. Code evidence requires a matching source checkout.",
            "path": None,
            "revision": commit,
            "executable": str(executable),
            "runtime_info": runtime_info,
        }
    return {
        "name": name,
        "adapter": kind,
        "ready": False,
        "executable": str(executable),
        "revision": commit,
        "reason": f"{name} was found. Add the source checkout that matches its runtime in Advanced setup.",
    }
