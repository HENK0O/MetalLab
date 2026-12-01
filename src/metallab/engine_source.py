"""Preview a local runtime and the exact committed source available for it."""

import os
import re
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path

from . import discovery
from .adapters.identity import stamp
from .science.snapshots import git
from .store import Problem, digest


@dataclass(frozen=True)
class EngineSource:
    status: str
    adapter: str | None
    reason: str = ""
    name: str | None = None
    path: str | None = None
    revision: str | None = None
    executable: str | None = None
    runtime_stamp: list[int] | None = None
    engine: dict | None = None

    @property
    def engine_id(self) -> str | None:
        return self.engine.get("id") if self.engine else None

    @property
    def selection(self) -> str | None:
        if self.status == "matched":
            return digest([self.adapter, self.path, self.revision, self.executable, self.runtime_stamp])
        return None

    def preview(self) -> dict:
        return {
            "status": self.status,
            "adapter": self.adapter,
            "reason": self.reason,
            "name": self.name,
            "path": self.path,
            "revision": self.revision,
            "executable": self.executable,
            "engine_id": self.engine_id,
            "selection": self.selection,
        }


def _runtime_stamp(executable: str | None) -> list[int] | None:
    if not executable:
        return None
    path = Path(executable)
    try:
        if path.is_file() and os.access(path, os.X_OK):
            return stamp(path)
    except OSError:
        pass
    return None


def _runtime_files_changed(engine: dict) -> bool:
    try:
        return any(
            stamp(Path(path)) != data["stamp"] for path, data in engine.get("runtime_files", {}).items()
        )
    except OSError:
        return True


def _contains_commit(folder: str, commit: str) -> bool:
    path = Path(folder)
    try:
        return (path / ".git").exists() and git(
            path, "cat-file", "-e", f"{commit}^{{commit}}", check=False, timeout=1
        ).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _registered_source(engine: dict) -> EngineSource:
    adapter = engine["kind"]
    name = engine.get("name") or ("MLXL3" if adapter == "mlxl3" else "MLX-LM")
    runtime = engine.get("runtime")
    commit = engine.get("commit")
    source = EngineSource("matched", adapter, name=name, revision=commit, executable=runtime, engine=engine)
    if engine.get("archived_at"):
        return replace(
            source,
            status="engine_archived",
            reason="This build is archived. Register it again to use it for new work.",
        )
    current = _runtime_stamp(runtime)
    if current is None:
        return replace(
            source,
            status="runtime_missing",
            reason=f"The saved {name} runtime is unavailable. Connect its executable.",
        )
    if _runtime_files_changed(engine):
        return replace(
            source,
            status="runtime_changed",
            reason=f"The saved {name} runtime changed. Reconnect the repository to pin its current version.",
        )
    snapshot = engine.get("snapshot") or {}
    pinned = engine.get("path")
    repository = snapshot.get("repository")
    if not (
        not engine.get("runtime_only")
        and isinstance(commit, str)
        and re.fullmatch(r"[0-9a-f]{40}", commit)
        and snapshot.get("commit") == commit
        and pinned
        and Path(pinned).is_dir()
        and repository
        and Path(repository).is_dir()
    ):
        needed = f"revision {commit}" if commit else "the runtime revision"
        return replace(
            source,
            status="source_missing",
            reason=f"Connect a local {name} checkout containing {needed}.",
        )
    original = engine.get("source_path")
    path = original if original and _contains_commit(original, commit) else pinned
    return replace(source, path=path, runtime_stamp=current)


def _discovered_source(adapter: str, found: dict) -> EngineSource:
    name = found.get("name") or ("MLXL3 Desktop" if adapter == "mlxl3" else "MLX-LM")
    executable, revision, path = (found.get(key) for key in ("executable", "revision", "path"))
    runtime = {"runtime": executable, "commit": revision, "runtime_info": found.get("runtime_info", {})}
    source = EngineSource(
        "matched", adapter, name=name, executable=executable, revision=revision, engine=runtime
    )
    if not executable:
        return replace(source, status="runtime_missing", reason=found["reason"])
    current = _runtime_stamp(executable)
    if current is None or not revision:
        return replace(
            source,
            status="runtime_changed",
            reason=f"The detected {name} runtime could not be verified. Check its installation.",
        )
    if not (
        found.get("ready") and path and Path(path).is_dir() and re.fullmatch(r"[0-9a-f]{40}", revision)
    ):
        return replace(
            source,
            status="source_missing",
            reason=f"No local checkout matches {name} at {revision}. Connect a repository containing that revision.",
        )
    return replace(source, path=path, runtime_stamp=current)


def discovered_build_archived(found: dict, saved: list[dict]) -> bool:
    executable, revision = found.get("executable"), found.get("revision")
    if not executable or not revision:
        return False
    matching = [
        engine
        for engine in saved
        if engine.get("runtime") == executable and (engine.get("commit") or "").startswith(revision)
    ]
    return bool(matching) and all(engine.get("archived_at") for engine in matching)


def choose_engine_source(adapter: str, saved: list[dict], *, explicit: dict | None = None) -> EngineSource:
    if explicit:
        return _registered_source(explicit)
    found = discovery.find_engine(adapter, project_root=Path.cwd())
    detected = _discovered_source(adapter, found)
    saved = [engine for engine in saved if engine.get("kind") == adapter]
    candidates = [engine for engine in saved if not engine.get("archived_at")]
    if discovered_build_archived(found, saved):
        detected = replace(
            detected,
            status="engine_archived",
            reason="The detected build is archived. Register it again to use it for new work.",
        )
    if detected.executable and detected.revision:
        for engine in candidates:
            if engine.get("runtime") == detected.executable and (engine.get("commit") or "").startswith(
                detected.revision
            ):
                source = _registered_source(engine)
                if source.status == "matched":
                    return source
        if detected.status != "engine_archived":
            return detected
    stale = None
    for engine in candidates:
        source = _registered_source(engine)
        if source.status == "matched":
            return source
        if source.status == "runtime_changed" and stale is None:
            stale = source
    return stale or detected


def verify_engine_selection(selection: dict, engine: dict | None = None) -> None:
    """Keep preparation on the runtime and revision resolved at submission."""
    changed = _runtime_stamp(selection["executable"]) != selection["runtime_stamp"]
    if engine is not None:
        changed |= (
            engine.get("commit") != selection["revision"]
            or engine.get("runtime") != selection["executable"]
            or (engine.get("snapshot") or {}).get("commit") != selection["revision"]
            or _runtime_files_changed(engine)
        )
    if changed:
        raise Problem(
            "engine_selection_changed",
            "The runtime or its source changed. Find optimizations again to use the current engine.",
            409,
        )
