"""Archive local engine registrations without deleting measurement history."""

from pathlib import Path

from .science.snapshots import ScienceError, cleanup_unused_snapshot
from .store import Problem, now


def require_active_engine(engine):
    if engine.get("archived_at"):
        raise Problem(
            "engine_archived",
            "This build is archived. Register the build again to use it for new work.",
            409,
        )
    return engine


def snapshots_in_use(engines, managed_root):
    """Include source registrations and runtimes stored inside a managed source copy."""
    shelf = Path(managed_root).resolve() / "snapshots"
    copies: dict[str, list[str]] = {}
    for engine in engines:
        if engine.get("archived_at"):
            continue
        identities = set()
        if identity := (engine.get("snapshot") or {}).get("id"):
            identities.add(identity)
        paths = set(engine.get("runtime_files") or {})
        if runtime := engine.get("runtime"):
            paths.add(runtime)
        for path in paths:
            lexical = Path(path)
            try:
                resolved = lexical.resolve()
            except (OSError, RuntimeError):
                resolved = lexical
            for candidate in {lexical, resolved}:
                if candidate.is_relative_to(shelf) and len(parts := candidate.relative_to(shelf).parts) > 1:
                    identities.add(parts[0])
        for identity in identities:
            copies.setdefault(identity, []).append(engine.get("name") or engine["kind"])
    return copies


def _working(db, rid):
    # Most relationships have stored edges. The investigations pipeline also
    # fills engine_id and run_id after preparation, so inspect live target fields.
    return db.execute(
        """
        WITH RECURSIVE linked(id) AS (
            SELECT :engine
            UNION
            SELECT id FROM record WHERE kind = 'runs' AND json_extract(body, '$.engine_id') = :engine
            UNION
            SELECT edge.child FROM edge JOIN linked ON edge.parent = linked.id
        )
        SELECT 1 FROM record AS work
        LEFT JOIN record AS target ON target.id = json_extract(work.body, '$.target_id')
        WHERE (
            (work.kind = 'jobs' AND json_extract(work.body, '$.status')
                IN ('queued', 'preparing', 'running', 'validating'))
            OR (work.kind = 'sessions' AND json_extract(work.body, '$.status')
                IN ('running', 'paused', 'pausing'))
            OR (work.kind = 'investigations' AND json_extract(work.body, '$.status')
                IN ('queued', 'preparing', 'benchmarking', 'analyzing', 'experimenting'))
        )
        AND (
            work.id IN linked
            OR json_extract(work.body, '$.engine_id') = :engine
            OR json_extract(work.body, '$.run_id') IN linked
            OR json_extract(target.body, '$.engine_id') = :engine
            OR json_extract(target.body, '$.run_id') IN linked
            OR json_extract(target.body, '$.candidate.id') = :engine
            OR json_extract(target.body, '$.trace_engine_id') = :engine
        )
        LIMIT 1
        """,
        {"engine": rid},
    ).fetchone()


def archive_build(store, db, rid, *, confirm):
    engine = store.get(db, rid, "engines")
    if engine.get("fixture") or engine.get("kind") not in {"mlxl3", "mlx-lm"}:
        raise Problem("archive_unavailable", "Only registered native builds can be archived.", 409)
    if not engine.get("archived_at") and _working(db, rid):
        raise Problem(
            "engine_in_use", "Finish or stop the jobs and research sessions using this build first.", 409
        )
    snapshot_id = (engine.get("snapshot") or {}).get("id")
    size = 0
    reason = None
    if snapshot_id:
        managed_root = store.root / "sources"
        remaining_engines = (e for e in store.items(db, "engines") if e["id"] != rid)
        copies = snapshots_in_use(remaining_engines, managed_root)
        if snapshot_id in copies:
            reason = "This source copy is still used by another registered build."
        elif not (managed_root / "snapshots" / snapshot_id).exists():
            reason = "The managed source copy is already absent."
        else:
            try:
                size = cleanup_unused_snapshot(managed_root, snapshot_id, registered_ids=copies)[
                    "allocated_bytes"
                ]
            except (OSError, ValueError, KeyError) as exc:
                reason = "Review the source copy and its candidate worktrees before cleanup."
                if isinstance(exc, ScienceError):
                    reason = str(exc)
    if confirm and not engine.get("archived_at"):
        engine = store.update(db, rid, archived_at=now())
        store.event(db, rid, "archived", "Archived the build registration and retained its history.")
    return {
        "id": rid,
        "archived_at": engine.get("archived_at"),
        "snapshot_id": snapshot_id,
        "reclaimable_bytes": size,
        "reclaim_reason": reason,
    }
