"""Revision-scoped retrieval. All indexed text is untrusted evidence."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from pathlib import Path, PurePosixPath
from urllib.parse import quote

from .snapshots import SOURCE_SUFFIXES, _owned, _tree, git

VERSION = "symbols-v2"
SCHEMAS = [
    """CREATE TABLE IF NOT EXISTS science_coverage (
        snapshot_id TEXT PRIMARY KEY, commit_sha TEXT NOT NULL, report TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS science_blob (
        digest TEXT NOT NULL, extractor TEXT NOT NULL, chunks TEXT NOT NULL,
        PRIMARY KEY (digest, extractor))""",
    """CREATE TABLE IF NOT EXISTS science_evidence (
        rowid INTEGER PRIMARY KEY, id TEXT UNIQUE NOT NULL, snapshot_id TEXT NOT NULL,
        commit_sha TEXT NOT NULL, blob TEXT, path TEXT, symbol TEXT, line_start INTEGER,
        line_end INTEGER, kind TEXT NOT NULL, text TEXT NOT NULL, upstream TEXT)""",
    "CREATE INDEX IF NOT EXISTS science_by_snapshot ON science_evidence(snapshot_id, kind)",
    """CREATE VIRTUAL TABLE IF NOT EXISTS science_fts USING fts5(
        path, symbol, text, tokenize='unicode61')""",
]
REGIONS = {
    "prefill scheduling": r"prefill|prompt.step.size|chunk.size",
    "speculative decoding": r"speculat|acceptance.rate|verify.tokens|draft.model",
    "cache reuse": r"kv.cache|prompt.cache|cached.tokens|cache.hit",
    "state management": r"state.commit|rollback|recurrent.state",
    "kernel dispatch": r"dispatch|fused.kernel|metal.kernel|threadgroup",
    "quantized weights": r"quantiz|exl3|weight.pack",
}
SYMBOL = re.compile(
    r"^\s*(?:(?:pub(?:\([^)]*\))?|unsafe|async|extern(?: \"C\")?|static|inline)\s+)*"
    r"(?:(?:fn|def|class|struct|enum|mod|trait)\s+([A-Za-z_]\w*)|"
    r"(?:kernel|void|bool|float|int)\s+(\w+)\s*\()"
)
DENY_DIRS = {
    ".git",
    ".github",
    ".aws",
    ".ssh",
    "node_modules",
    "vendor",
    "third_party",
    "target",
    "dist",
    "__pycache__",
    ".codex",
    ".agents",
}
ALLOW_META = {"cargo.toml", "pyproject.toml", "cmakelists.txt", "makefile", "readme.md", "opti.md"}
MAX_BODY = 4 * 1024**2
MAX_CORPUS = 64 * 1024**2


def init_evidence(db: sqlite3.Connection):
    for statement in SCHEMAS:
        db.execute(statement)


def _supported(path):
    item = PurePosixPath(path)
    if any(p.startswith(".") or p.lower() in DENY_DIRS for p in item.parts):
        return False
    if re.search(r"(?i)(secret|credential|private.key|api.key|token.dump)", item.name):
        return False
    if item.suffix.lower() == ".json" and "manifest" in item.name.lower() and "measurements" in item.parts:
        return True
    return (
        item.suffix.lower() in SOURCE_SUFFIXES
        or item.name.lower() in ALLOW_META
        or (
            item.suffix.lower() == ".md"
            and any(x in path.lower() for x in ("bench", "optim", "perf", "tuning"))
        )
    )


def _chunks(content):
    if b"\x00" in content:
        return []
    try:
        lines = content.decode("utf-8", "strict").splitlines()
    except UnicodeError:
        return []
    chunks = []
    start = 0
    symbol = ""
    for i, line in enumerate(lines):
        match = SYMBOL.match(line)
        heading = line.startswith(("# ", "## ", "### "))
        if i > start and (match or heading or i - start >= 36):
            chunks.append([symbol, start + 1, i, "\n".join(x[:640] for x in lines[start:i])])
            start = i
        if match:
            symbol = match[1] or match[2]
        elif heading:
            symbol = line.lstrip("# ")[:160]
    if start < len(lines):
        chunks.append([symbol, start + 1, len(lines), "\n".join(x[:640] for x in lines[start:])])
    return chunks


def _insert(db, snap, commit, oid, path, kind, chunks):
    for sym, first, last, body in chunks:
        ident = hashlib.sha256(
            json.dumps(
                [snap["id"], commit, oid, path, first, kind, VERSION], separators=(",", ":")
            ).encode()
        ).hexdigest()[:32]
        row = db.execute(
            """INSERT INTO science_evidence
            (id,snapshot_id,commit_sha,blob,path,symbol,line_start,line_end,kind,text,upstream)
            VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (ident, snap["id"], commit, oid, path, sym, first, last, kind, body, snap.get("upstream")),
        ).lastrowid
        db.execute(
            "INSERT INTO science_fts(rowid,path,symbol,text) VALUES(?,?,?,?)", (row, path, sym, body)
        )


def index_snapshot(db: sqlite3.Connection, snap: dict):
    init_evidence(db)
    existing = db.execute(
        "SELECT report FROM science_coverage WHERE snapshot_id=? AND commit_sha=?",
        (snap["id"], snap["commit"]),
    ).fetchone()
    if existing and json.loads(existing[0]).get("extractor") == VERSION:
        return json.loads(existing[0])
    repo = Path(snap["repository"])
    _, checked = _owned(repo.parent.parent.parent, snap)
    repo = Path(checked["repository"])
    entries = _tree(repo, snap["commit"])
    report = {
        "snapshot_id": snap["id"],
        "commit": snap["commit"],
        "extractor": VERSION,
        "tracked_files": 0,
        "indexed_files": 0,
        "skipped_files": 0,
        "indexed_bytes": 0,
        "history_subjects": 0,
        "limitations": "Static symbol and text coverage. Runtime activation requires run-scoped evidence.",
    }
    # Prepare Git objects before taking the write lock so a stop request can be recorded.
    prepared = []
    uncached = {}
    for mode, oid, size, name in entries:
        if mode == "040000":
            continue
        report["tracked_files"] += 1
        if (
            mode not in {"100644", "100755"}
            or size > MAX_BODY
            or report["indexed_bytes"] + size > MAX_CORPUS
            or not _supported(name)
        ):
            report["skipped_files"] += 1
            continue
        cached = db.execute(
            "SELECT chunks FROM science_blob WHERE digest=? AND extractor=?", (oid, VERSION)
        ).fetchone()
        if cached:
            chunks = json.loads(cached[0])
        else:
            if oid not in uncached:
                uncached[oid] = _chunks(git(repo, "cat-file", "blob", oid).stdout)
            chunks = uncached[oid]
        if not chunks:
            report["skipped_files"] += 1
            continue
        kind = "source"
        if "opti" in name.lower() and name.endswith(".md"):
            kind = "journal"
        elif name.endswith(".json"):
            kind = "measurement manifest"
        prepared.append((oid, name, kind, chunks))
        report["indexed_files"] += 1
        report["indexed_bytes"] += size
    history = repo.parent / "history.json"
    subjects = json.loads(history.read_text()) if history.exists() else []
    # Release a failed index atomically. Never expose partially indexed coverage.
    db.execute("SAVEPOINT rebuild_evidence")
    try:
        db.execute(
            "DELETE FROM science_fts WHERE rowid IN (SELECT rowid FROM science_evidence WHERE snapshot_id=?)",
            (snap["id"],),
        )
        db.execute("DELETE FROM science_evidence WHERE snapshot_id=?", (snap["id"],))
        db.executemany(
            "INSERT OR IGNORE INTO science_blob VALUES(?,?,?)",
            ((oid, VERSION, json.dumps(chunks)) for oid, chunks in uncached.items()),
        )
        for oid, name, kind, chunks in prepared:
            _insert(db, snap, snap["commit"], oid, name, kind, chunks)
        for commit, subject in subjects:
            _insert(db, snap, commit, None, "", "history", [("", None, None, subject[:500])])
        report["history_subjects"] = len(subjects)
        db.execute(
            "INSERT OR REPLACE INTO science_coverage VALUES(?,?,?)",
            (snap["id"], snap["commit"], json.dumps(report)),
        )
        db.execute("RELEASE rebuild_evidence")
    except BaseException:
        db.execute("ROLLBACK TO rebuild_evidence")
        db.execute("RELEASE rebuild_evidence")
        raise
    return report


def _record(row):
    ident, snapshot_id, commit, blob, path, symbol, first, last, kind, body, upstream = row
    history = kind in {"history", "journal", "measurement manifest"}
    rejected = history and bool(
        re.search(
            r"\b(reject(?:ed)?|regress(?:ed|ion)?|revert(?:ed)?|slower|no gain)\b", body, re.IGNORECASE
        )
    )
    mechanisms = [name for name, pattern in REGIONS.items() if re.search(pattern, body, re.IGNORECASE)]
    conditional = re.search(r"\b(if|match|guard|fallback|cfg)\b", body, re.IGNORECASE)
    state = (
        ("historically rejected" if rejected else "historically attempted")
        if history
        else ("partial or model-specific" if conditional and mechanisms else "unknown or unverified")
    )
    url = None
    if upstream:
        url = (
            f"{upstream}/commit/{commit}"
            if kind == "history"
            else f"{upstream}/blob/{commit}/{quote(path)}#L{first}-L{last}"
        )
    return {
        "id": ident,
        "snapshot_id": snapshot_id,
        "commit": commit,
        "blob": blob,
        "path": path,
        "symbol": symbol,
        "line_start": first,
        "line_end": last,
        "kind": kind,
        "excerpt": body[:3000],
        "url": url,
        "mechanisms": mechanisms,
        "status": state,
        "implementation": "source reference" if not history else "unknown",
        "activation": "unverified",
        "historical_outcome": ("negative mention" if rejected else "historical mention")
        if history
        else None,
        "phase": "prefill"
        if "prefill" in body.lower()
        else "decode"
        if "decod" in body.lower()
        else "unknown",
        "confidence": "Historical text; verify comparability against the current workload."
        if history
        else "Static reference; no run-scoped dispatch observation.",
    }


def search(db: sqlite3.Connection, query: str, snapshot_id=None, limit=30):
    init_evidence(db)
    tokens = list(dict.fromkeys(re.findall(r"[^\W_]+", query[:512], re.UNICODE)))[:12]
    cols = "e.id,e.snapshot_id,e.commit_sha,e.blob,e.path,e.symbol,e.line_start,e.line_end,e.kind,e.text,e.upstream"
    where = ["e.snapshot_id=?"] if snapshot_id else []
    params = [snapshot_id] if snapshot_id else []
    if tokens:
        where.append("science_fts MATCH ?")
        params.append(" OR ".join('"' + t + '"*' for t in tokens))
        source = "science_fts JOIN science_evidence e ON e.rowid=science_fts.rowid"
        order = "bm25(science_fts,4.0,5.0,1.0), e.rowid"
    else:
        source = "science_evidence e"
        order = "e.rowid"
    sql = f"SELECT {cols} FROM {source} "
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += f" ORDER BY {order} LIMIT ?"
    params.append(min(max(int(limit), 1), 100))
    return [_record(row) for row in db.execute(sql, params)]


def runtime_inventory(db, snap, *, run_id, workload_id, artifact_sha256, measurement, engine_commit=None):
    """Join explicit bridge protocol markers to source without inferring GPU time."""
    raw = measurement.get("raw", {})
    ready = raw.get("ready", {})
    stats = raw.get("stats", {})
    commit = snap["commit"] if snap else engine_commit
    if (
        not commit
        or not run_id
        or not workload_id
        or not re.fullmatch("[a-f0-9]{64}", artifact_sha256)
        or ready.get("bridge_protocol") != 1
    ):
        return []
    observed_commit = str(ready.get("runtime_commit", ""))
    if not re.fullmatch("[a-f0-9]{7,40}", observed_commit) or not commit.startswith(observed_commit):
        return []
    init_evidence(db)
    records = []
    mappings = {
        "dflash": ("dflash_blocks: dflash.as_ref().map(|session| session.blocks)",),
        "mtp": (
            "mtp_blocks: mtp_session.as_ref().map(|s| s.blocks)",
            "mtp_blocks: mtp_session.as_ref().map(|s| s.stats().2)",
        ),
    }
    for technique, producers in mappings.items():
        supported = ready.get(technique + "_supported")
        if type(supported) is not bool:
            continue
        counter = technique + "_blocks"
        match = None
        for mapping in producers if snap else ():
            match = db.execute(
                """SELECT blob,path,symbol,line_start,text FROM science_evidence
                WHERE snapshot_id=? AND commit_sha=? AND path='native/src/main.rs'
                AND instr(text,?)>0 ORDER BY line_start LIMIT 1""",
                (snap["id"], snap["commit"], mapping),
            ).fetchone()
            if match:
                break
        status = "unknown or unverified"
        activation = "unverified"
        rationale = "The ready marker describes model support. A matched execution counter is unavailable."
        count = stats.get(counter)
        if type(count) is int and count >= 0 and supported:
            activation = "active" if count else "inactive"
            status = "active on this run" if count else "implemented but inactive"
            rationale = (
                f"The engine reported support and {count} executed {technique} blocks for this request."
            )
        elif supported and counter in stats and count is None and match:
            status, activation = "implemented but inactive", "inactive"
            rationale = "The bridge reported support and an explicit null block counter. The pinned producer maps an absent session to null."
        elif (
            supported
            and count is None
            and measurement.get("effective_config", {}).get(
                "dflash2" if technique == "dflash" else technique
            )
            is False
        ):
            status, activation = "disabled for this run", "inactive"
            rationale = (
                "The engine reported model support. The reference workload requested this feature off."
            )
        elif supported is False and (type(count) is int and count > 0):
            rationale = "A positive block count conflicts with the model-support marker. Inspect the original event."
        elif supported is False:
            status = "partial or model-specific"
            rationale = "The ready marker excluded this model from the reported capability."
        anchor = {}
        if snap and match:
            blob, path, symbol, start, body = match
            line = start + next(i for i, value in enumerate(body.splitlines()) if mapping in value)
            anchor = {
                "blob": blob,
                "path": path,
                "symbol": symbol,
                "line_start": line,
                "line_end": line,
                "url": f"{snap['upstream']}/blob/{snap['commit']}/{path}#L{line}"
                if snap.get("upstream")
                else None,
            }
        records.append(
            {
                **anchor,
                "kind": "runtime observation",
                "status": status,
                "activation": activation,
                "implementation": "bridge capability reported",
                "historical_outcome": None,
                "phase": "decode",
                "mechanisms": [technique],
                "commit": commit,
                "snapshot_id": snap["id"] if snap else None,
                "run_id": run_id,
                "workload_id": workload_id,
                "artifact_sha256": artifact_sha256,
                "source_field": "stats." + counter,
                "blocks": count,
                "text": f"{technique.upper()} — {status}. {rationale}",
                "confidence": rationale,
            }
        )
    return records
