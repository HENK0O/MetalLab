"""Transactional records, append-only progress and content-addressed local artifacts."""

import hashlib
import json
import os
import sqlite3
import tempfile
import threading
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from .paths import workspace


class Problem(Exception):
    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code, self.message, self.status = code, message, status


def now():
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


_SCHEMA = """
CREATE TABLE record (
    id TEXT PRIMARY KEY, kind TEXT NOT NULL, created_at TEXT NOT NULL,
    body TEXT NOT NULL CHECK(json_valid(body))
);
CREATE INDEX record_kind ON record(kind, created_at);
CREATE TABLE edge (
    child TEXT REFERENCES record(id), parent TEXT REFERENCES record(id),
    role TEXT NOT NULL, PRIMARY KEY(child, parent, role)
);
CREATE TABLE submission (
    key TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, target TEXT NOT NULL REFERENCES record(id)
);
CREATE TABLE event (
    id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT NOT NULL,
    target TEXT REFERENCES record(id), state TEXT NOT NULL, message TEXT NOT NULL
);
CREATE TABLE lease (
    name TEXT PRIMARY KEY, job TEXT NOT NULL REFERENCES record(id),
    attempt TEXT NOT NULL, heartbeat TEXT NOT NULL
);
PRAGMA user_version=1;
"""


class Store:
    def __init__(self, root: Path):
        self.root = workspace(root)
        self.path = self.root / "state.sqlite"
        self.lock = threading.RLock()
        self.path.touch(mode=0o600, exist_ok=True)
        with self.connection() as db:
            db.execute("PRAGMA journal_mode=WAL")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                db.executescript("BEGIN IMMEDIATE;\n" + _SCHEMA + "\nCOMMIT;")
            elif version != 1:
                raise Problem("schema_version", "Use an agent compatible with this workspace schema.")
        self.files = root / "artifacts"
        self.files.mkdir(mode=0o700, exist_ok=True)

    @contextmanager
    def connection(self):
        db = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            yield db
        finally:
            db.close()

    @contextmanager
    def transaction(self):
        with self.lock, self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                yield db
                db.commit()
            except BaseException:
                db.rollback()
                raise

    @staticmethod
    def unpack(row):
        return {**json.loads(row["body"]), "id": row["id"], "created_at": row["created_at"]}

    def add(self, db, kind, body, links=None):
        rid = uuid.uuid4().hex
        at = now()
        db.execute("INSERT INTO record VALUES(?,?,?,?)", (rid, kind, at, encode(body)))
        for role, target in (links or {}).items():
            db.execute("INSERT INTO edge VALUES(?,?,?)", (rid, target, role))
        return {**body, "id": rid, "created_at": at}

    def get(self, db, rid, kind=None):
        row = db.execute("SELECT * FROM record WHERE id=?", (rid,)).fetchone()
        if row is None or (kind and row["kind"] != kind):
            raise Problem("unknown_id", "The selected workspace record does not exist.", 404)
        return self.unpack(row)

    def items(self, db, kind, **filters):
        rows = db.execute("SELECT * FROM record WHERE kind=? ORDER BY rowid DESC", (kind,))
        items = (self.unpack(row) for row in rows)
        return [item for item in items if all(item.get(k) == v for k, v in filters.items())]

    def update(self, db, rid, **change):
        item = self.get(db, rid)
        updated = {**item, **change}
        body = {k: v for k, v in updated.items() if k not in {"id", "created_at"}}
        db.execute("UPDATE record SET body=? WHERE id=?", (encode(body), rid))
        return updated

    def event(self, db, rid, state, message):
        db.execute(
            "INSERT INTO event(at,target,state,message) VALUES(?,?,?,?)", (now(), rid, state, message)
        )

    def events(self, cursor=0):
        with self.connection() as db:
            return [
                dict(r)
                for r in db.execute("SELECT * FROM event WHERE id>? ORDER BY id LIMIT 256", (cursor,))
            ]

    def submit(self, key, request, create):
        with self.transaction() as db:
            if key:
                if len(key) > 128:
                    raise Problem("invalid_key", "Use an idempotency key of at most 128 characters.")
                row = db.execute("SELECT * FROM submission WHERE key=?", (key,)).fetchone()
                if row:
                    if row["fingerprint"] != digest(request):
                        raise Problem("key_conflict", "This key belongs to a different request.", 409)
                    return self.get(db, row["target"])
            item = create(db)
            if key:
                db.execute("INSERT INTO submission VALUES(?,?,?)", (key, digest(request), item["id"]))
            return item

    def artifact(self, db, raw, label, parent):
        data = raw if isinstance(raw, bytes) else encode(raw).encode()
        sha = hashlib.sha256(data).hexdigest()
        destination = self.files / sha
        if not destination.exists():
            with tempfile.NamedTemporaryFile(dir=self.files, delete=False) as stream:
                tmp = Path(stream.name)
                try:
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
                    os.replace(tmp, destination)
                finally:
                    tmp.unlink(missing_ok=True)
            fd = os.open(self.files, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        if hashlib.sha256(destination.read_bytes()).hexdigest() != sha:
            raise Problem("artifact_corrupt", "The stored artifact failed digest verification.", 409)
        return self.add(
            db,
            "artifacts",
            {"sha256": sha, "size": len(data), "name": label, "owner_id": parent},
            {"owner": parent},
        )

    def artifact_bytes(self, item):
        data = (self.files / item["sha256"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != item["sha256"]:
            raise Problem("artifact_corrupt", "The artifact digest no longer matches.", 409)
        return data
