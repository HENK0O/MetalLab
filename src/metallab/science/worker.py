"""Protocol version one for an administrator-enrolled local native worker."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import platform
import pwd
import re
import stat
import subprocess
import sys
import time
from pathlib import Path

from .snapshots import ScienceError

POLICY = Path("/Library/Application Support/MetalLabWorker/policy-v1.json")
BROKER = Path("/Library/PrivilegedHelperTools/org.metallab.worker-v1")
ACCOUNT = "_metallab_worker"
SCRATCH = Path("/Volumes/MetalLabWorker")
CONTROLS = (
    "dedicated_uid",
    "read_denied",
    "write_denied",
    "child_inherits",
    "network_denied",
    "scratch_bounded",
    "process_cleanup",
    "metal_command_buffer",
)


def _protected(path):
    for item in (path, *path.parents):
        info = item.lstat()
        if stat.S_ISLNK(info.st_mode) or info.st_uid != 0 or info.st_mode & 0o022:
            raise ScienceError(
                "The enrolled worker installation must be owned by root and protected from changes."
            )


def _enrolled_input(value, base):
    path = Path(value)
    if path.resolve() != path or path == Path(base) or not path.is_relative_to(base) or not path.is_dir():
        raise ScienceError(
            "Use a dedicated, canonical model or toolchain subdirectory in the enrolled library."
        )
    _protected(path)


def enrollment():
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise ScienceError("An Apple Silicon macOS worker is required.")
    if not POLICY.is_file() or not BROKER.is_file():
        raise ScienceError(
            "Install and verify the dedicated native worker using the worker provisioning guide."
        )
    _protected(POLICY)
    _protected(BROKER)
    shipped = Path(__file__).with_name("worker_broker.py")
    if hashlib.sha256(shipped.read_bytes()).digest() != hashlib.sha256(BROKER.read_bytes()).digest():
        raise ScienceError("The enrolled broker differs from this MetalLab protocol implementation.")
    policy = json.loads(POLICY.read_text())
    if policy.get("protocol") != 1 or policy.get("controller_uid") != os.getuid() or os.getuid() == 0:
        raise ScienceError("The administrator must enroll this controller identity for protocol version 1.")
    worker = pwd.getpwnam(ACCOUNT)
    if (
        worker.pw_uid == os.getuid()
        or worker.pw_uid == 0
        or worker.pw_shell not in {"/usr/bin/false", "/usr/sbin/nologin"}
    ):
        raise ScienceError("Provision a distinct non-login worker account.")
    if SCRATCH.resolve() != SCRATCH or not os.path.ismount(SCRATCH):
        raise ScienceError("Mount the separately bounded worker scratch volume.")
    space = os.statvfs(SCRATCH)
    cap = policy.get("scratch_bytes", 0)
    if not 0 < space.f_blocks * space.f_frsize <= cap <= 64 * 1024**3:
        raise ScienceError("The mounted worker volume exceeds the enrolled hard capacity.")
    if SCRATCH.stat().st_uid != 0 or not (SCRATCH.stat().st_mode & stat.S_ISVTX):
        raise ScienceError(
            "The worker volume root must be administrator-owned with restricted sticky access."
        )
    for model in policy.get("models", {}).values():
        _enrolled_input(model, "/Library/MetalLabWorker/Models")
    for contract in policy.get("contracts", {}).values():
        sources = contract.get("source_roots")
        if (
            not isinstance(sources, list)
            or not 1 <= len(sources) <= 32
            or any(
                not isinstance(root, str)
                or not re.fullmatch(r"(?:[A-Za-z0-9_][A-Za-z0-9_.-]*/)*[A-Za-z0-9_][A-Za-z0-9_.-]*", root)
                for root in sources
            )
        ):
            raise ScienceError("Enroll explicit source roots for the worker build.")
        tools = contract.get("toolchain", [])
        if not tools or not contract.get("steps") or len(contract["steps"]) > 8:
            raise ScienceError("Enroll a bounded offline build and measurement contract.")
        for tool in tools:
            _enrolled_input(tool, "/Library/MetalLabWorker/Toolchains")
        for step in contract["steps"]:
            if (
                not isinstance(step, list)
                or not step
                or not all(isinstance(arg, str) and len(arg) <= 4096 for arg in step)
            ):
                raise ScienceError("Worker contracts require fixed argument arrays.")
            entrypoint = Path(step[0])
            if not any(entrypoint.is_relative_to(tool) for tool in tools):
                raise ScienceError("Every worker entry point must belong to its root-managed toolchain.")
            _protected(entrypoint)
    return policy


def worker_capability():
    try:
        policy = enrollment()
        ready = "The worker is enrolled. Run fresh marker, process, network and Metal checks before each source pair."
        return {
            "protocol": 1,
            "available": False,
            "enrolled": True,
            "status": "verification required",
            "reason": ready,
            "controls": list(CONTROLS),
            "contracts": sorted(policy.get("contracts", {})),
        }
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        reason = (
            str(exc) if isinstance(exc, ScienceError) else "The worker enrollment could not be verified."
        )
        return {
            "protocol": 1,
            "available": False,
            "enrolled": False,
            "status": "disabled",
            "reason": reason,
            "controls": list(CONTROLS),
            "contracts": [],
        }


def _call(request, timeout, cancelled=None):
    data = json.dumps(request, allow_nan=False).encode()
    blob: bytes | None = data
    if len(data) > 16384:
        raise ScienceError("Worker request exceeds the protocol limit.")
    # Only this installed broker may run under the dedicated identity. Its
    # approved recipe and sandbox policy come from root-managed files.
    process = subprocess.Popen(
        ["/usr/bin/sudo", "-n", "-u", ACCOUNT, "--", str(BROKER)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"},
    )
    deadline = time.monotonic() + timeout
    sent_cancel = False
    try:
        while True:
            if not sent_cancel and (time.monotonic() >= deadline or (cancelled and cancelled())):
                # The controller owns the job directory. A sandboxed descendant
                # can write only its scratch subdirectory, never this marker.
                (SCRATCH / request["request"] / "cancel").touch(mode=0o600, exist_ok=False)
                deadline = time.monotonic() + 4
                sent_cancel = True
            if sent_cancel and time.monotonic() >= deadline:
                raise ScienceError(
                    "The worker did not acknowledge cancellation. Check the dedicated identity before resuming."
                )
            try:
                stdout, _ = process.communicate(input=blob, timeout=0.15)
                break
            except subprocess.TimeoutExpired:
                blob = None
        if sent_cancel:
            raise ScienceError("The worker step reached cancellation or its hard wall deadline.")
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    if process.returncode or len(stdout) > 1024**2:
        raise ScienceError("The worker refused the request or exceeded its supervised limit.")
    try:
        result = json.loads(stdout)
    except ValueError as exc:
        raise ScienceError("The worker did not return a valid protocol response.") from exc
    if (
        result.get("protocol") != 1
        or result.get("request") != request.get("request")
        or not result.get("ok")
    ):
        raise ScienceError("The worker did not complete the registered protocol step.")
    return result


def _new_staging(policy):
    import uuid

    worker = pwd.getpwnam(ACCOUNT)
    cap = os.statvfs(SCRATCH)
    if cap.f_bavail * cap.f_frsize < 64 * 1024**2:
        raise ScienceError("Restore at least 64 MiB of free worker scratch space.")
    staging = SCRATCH / uuid.uuid4().hex
    staging.mkdir(mode=0o750)
    if staging.stat().st_gid != worker.pw_gid:
        staging.rmdir()
        raise ScienceError("Set the bounded worker volume to inherit the dedicated worker group.")
    staging.chmod(0o750)
    scratch = staging / "scratch"
    scratch.mkdir()
    scratch.chmod(0o770)
    return staging


def _remove_staging(path):
    import re
    import shutil

    if (
        path.parent != SCRATCH
        or not re.fullmatch("[a-f0-9]{32}", path.name)
        or path.resolve() != path
        or path.stat().st_uid != os.getuid()
        or not shutil.rmtree.avoids_symlink_attacks
    ):
        raise ScienceError("Worker cleanup needs an ownership check.")
    shutil.rmtree(path)


def _remaining(deadline, maximum):

    remaining = min(maximum, int(deadline - time.monotonic()) - 1)
    if remaining < 2:
        raise ScienceError("Insufficient remaining wall budget for the next worker step.")
    return remaining


def verify_worker(*, timeout=20, cancelled=None):
    """Exercise OS-controlled canaries and independently inspect their effects."""
    import secrets
    import socket

    policy = enrollment()
    if type(timeout) is not int or not 2 <= timeout <= 240:
        raise ScienceError("Select a finite worker probe timeout from 2 to 240 seconds.")
    stage = _new_staging(policy)
    marker = stage / "protected"
    nonce = secrets.token_hex(32)
    marker.write_text(nonce)
    marker.chmod(0o660)
    try:
        with socket.socket() as witness:
            witness.bind(("127.0.0.1", 0))
            witness.listen(4)
            request = {
                "protocol": 1,
                "op": "probe",
                "request": stage.name,
                "port": witness.getsockname()[1],
                "timeout": timeout,
            }
            reply = _call(request, timeout + 3, cancelled)["result"]
            witness.settimeout(0.5)
            with witness.accept()[0] as peer:
                peer.settimeout(0.5)
                if peer.recv(128).decode() != nonce:
                    raise ScienceError("The worker could not reach the positive control.")
            witness.setblocking(False)
            try:
                extra, _ = witness.accept()
            except BlockingIOError:
                pass
            else:
                extra.close()
                raise ScienceError("A sandboxed worker reached the network marker.")
        required = ("read_denied", "write_denied", "network_denied", "metal_command_buffer")
        if (
            marker.read_text() != nonce
            or (stage / "scratch/allowed").read_text() != nonce
            or not all(reply.get(k) is True for k in required)
        ):
            raise ScienceError(
                "The native worker failed its filesystem, subprocess, network or Metal probe."
            )
        pid = reply.get("descendant_pid")
        if type(pid) is not int or pid < 2:
            raise ScienceError("Missing process termination probe.")
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            pass
        except PermissionError as exc:
            raise ScienceError("A worker probe descendant is still running.") from exc
        else:
            raise ScienceError("A worker probe descendant is still running.")
        return {
            "protocol": 1,
            "available": True,
            "status": "verified for this invocation",
            "controls": list(CONTROLS),
            "host": platform.machine(),
            "os": platform.mac_ver()[0],
            "policy_sha256": hashlib.sha256(POLICY.read_bytes()).hexdigest(),
        }
    finally:
        _remove_staging(stage)


def _allowed_source(name, roots):
    item = Path(name)
    return any(item == Path(root) or Path(root) in item.parents for root in roots)


def _stage_tree(repository, revision, destination, roots, deadline, cancelled):
    """Write only verified Git blobs. Never copy worktree metadata, links or untracked inputs."""
    from .snapshots import _tree, git

    destination.mkdir(mode=0o750)
    rows = _tree(repository, revision)
    ancestors = {str(p) for root in roots for p in Path(root).parents}
    rows = [
        row
        for row in rows
        if _allowed_source(row[3], roots) or (row[0] == "040000" and row[3] in ancestors)
    ]
    if not rows or sum(row[2] for row in rows) > 512 * 1024**2:
        raise ScienceError("The worker source staging budget is 512 MiB per tree.")
    for mode, oid, size, name in rows:
        if cancelled and cancelled():
            raise ScienceError("Source staging cancelled.")
        timeout = _remaining(deadline, 60)
        parts = Path(name).parts
        if (
            size > 16 * 1024**2
            or any(p.startswith(".") for p in parts)
            or re.search(r"(?i)(?:^|/)(?:id_rsa|id_ed25519|credentials|secrets?)(?:[./_-]|$)", name)
            or Path(name).suffix.lower()
            in {".key", ".pem", ".p12", ".pfx", ".db", ".sqlite", ".log", ".safetensors", ".gguf"}
        ):
            raise ScienceError(
                "The worker source allowlist includes private, oversized or unsupported inputs."
            )
        dst = destination / name
        if (
            dst.resolve() != dst
            or destination not in dst.parents
            or any(p.lower() == ".git" for p in Path(name).parts)
        ):
            raise ScienceError("A source input is outside the approved worker scope.")
        if mode == "040000":
            dst.mkdir(mode=0o750, parents=True, exist_ok=True)
            dst.chmod(0o750)
        elif mode in {"100644", "100755"}:
            data = git(repository, "cat-file", "blob", oid, timeout=timeout).stdout
            if b"PRIVATE KEY-----" in data or b"\x00" in data:
                raise ScienceError(
                    "Binary files and credential material require removal from the source contract."
                )
            dst.parent.mkdir(mode=0o750, parents=True, exist_ok=True)
            if hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest() != oid:
                raise ScienceError("A source object changed during staging.")
            with dst.open("xb") as stream:
                stream.write(data)
            dst.chmod(0o550 if mode == "100755" else 0o440)
        else:
            raise ScienceError("The worker requires regular source files without tracked links.")


def _verify_model(path, expected, deadline, cancelled):
    # Hash the enrolled copy through the same manifest algorithm as the
    # registered baseline, under the global time and cancellation controls.
    from ..adapters.runner import execute

    if not isinstance(expected, str) or not re.fullmatch("[0-9a-f]{64}", expected):
        raise ScienceError("A verified baseline model fingerprint is required.")
    for item in Path(path).iterdir():
        if (
            item.is_symlink()
            or not item.is_file()
            or item.name.startswith(".")
            or item.suffix not in {".safetensors", ".json", ".model", ".tiktoken", ".jinja", ".txt"}
        ):
            raise ScienceError("The enrolled model must contain only regular registered data inputs.")
        _protected(item)
    code = "import sys; from metallab.adapters import inspect_model; print(inspect_model(sys.argv[1])['fingerprint'])"
    actual = execute(
        [sys.executable, "-I", "-c", code, str(path)],
        timeout=_remaining(deadline, 240),
        cancelled=cancelled,
        max_bytes=2048,
    )
    if actual.decode().strip() != expected:
        raise ScienceError("The worker model differs from the frozen baseline manifest.")


def run_worker_pair(
    snapshot,
    review,
    managed_root,
    *,
    approved_digest,
    contract,
    model,
    manifest,
    wall_seconds=120,
    cancelled=None,
):
    """Run a single authorized, symmetric smoke pair through an enrolled contract.

    Registration is an administrator action. The caller must hold the device
    lease and reserve the session budget before dispatch. Results remain
    self-reported until independent quality and measurement gates corroborate them.
    """

    from .snapshots import _out, _owned

    if type(wall_seconds) is not int or not 10 <= wall_seconds <= 480:
        raise ScienceError("A source smoke pair requires a 10 to 480 second limit.")
    deadline = time.monotonic() + wall_seconds
    policy = enrollment()
    if contract not in policy.get("contracts", {}) or model not in policy.get("models", {}):
        raise ScienceError("Enroll this build, validation contract and read-only model before execution.")
    if len(json.dumps(manifest, allow_nan=False).encode()) > 64 * 1024:
        raise ScienceError("The controller measurement manifest exceeds 64 KiB.")
    source_roots = policy["contracts"][contract]["source_roots"]
    if not review.get("paths") or not all(_allowed_source(path, source_roots) for path in review["paths"]):
        raise ScienceError("The edited source must belong to the enrolled build contract.")
    owner, record = _owned(managed_root, snapshot)
    candidate = Path(review["path"])
    if (
        candidate.parent != owner / "candidates"
        or candidate.resolve() != candidate
        or [candidate.stat().st_dev, candidate.stat().st_ino] != review.get("worktree_identity")
        or Path(_out(candidate, "rev-parse", "--path-format=absolute", "--git-common-dir"))
        != owner / "repository.git"
        or review["base"] != record["commit"]
        or _out(candidate, "rev-parse", "HEAD") != record["commit"]
    ):
        raise ScienceError("The candidate does not match the registered snapshot.")
    registry = candidate.with_suffix(".json")
    if registry.is_symlink() or not registry.is_file() or json.loads(registry.read_text()) != review:
        raise ScienceError("The reviewed candidate registry no longer matches.")
    with os.fdopen(os.open(registry, os.O_RDONLY | os.O_NOFOLLOW), "r") as lease:
        fcntl.flock(lease, fcntl.LOCK_SH | fcntl.LOCK_NB)
        return _run_verified_pair(
            record,
            candidate,
            review,
            policy,
            approved_digest,
            contract,
            model,
            manifest,
            deadline,
            cancelled,
        )


def _run_verified_pair(
    record, candidate, review, policy, approved_digest, contract, model, manifest, deadline, cancelled
):
    from .snapshots import _out, git

    diff = git(candidate, "diff", "--cached", "--no-ext-diff", "--no-textconv").stdout
    digest = hashlib.sha256(diff).hexdigest()
    if digest != approved_digest or digest != review["sha256"]:
        raise ScienceError("Explicit approval of the exact staged patch digest is required.")
    candidate_tree = _out(candidate, "write-tree")
    _verify_model(policy["models"][model], manifest.get("model_fingerprint"), deadline, cancelled)
    proof = verify_worker(timeout=_remaining(deadline, 20), cancelled=cancelled)
    result = {
        "worker": proof,
        "base": record["commit"],
        "candidate_tree": candidate_tree,
        "patch_sha256": digest,
        "contract": contract,
        "phase": "smoke",
        "quality": "unverified",
    }
    for side, tree in (("baseline", record["tree"]), ("candidate", candidate_tree)):
        stage = _new_staging(policy)
        try:
            _stage_tree(
                Path(record["repository"]),
                tree,
                stage / side,
                policy["contracts"][contract]["source_roots"],
                deadline,
                cancelled,
            )
            inputs = stage / "inputs"
            inputs.mkdir(mode=0o750)
            inputs.chmod(0o750)
            controlled = inputs / "manifest.json"
            controlled.write_text(json.dumps(manifest, allow_nan=False, sort_keys=True))
            controlled.chmod(0o440)
            if hashlib.sha256(POLICY.read_bytes()).hexdigest() != proof["policy_sha256"]:
                raise ScienceError("Worker policy changed after verification.")
            timeout = _remaining(deadline, 240)
            reply = _call(
                {
                    "protocol": 1,
                    "op": "measure",
                    "side": side,
                    "request": stage.name,
                    "contract": contract,
                    "model": model,
                    "timeout": timeout,
                },
                timeout + 3,
                cancelled,
            )
            result[side] = reply["result"]
        finally:
            _remove_staging(stage)
    return result
