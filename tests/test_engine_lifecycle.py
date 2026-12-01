"""Archiving keeps measured evidence and can release only a verified local source copy."""

import subprocess
from pathlib import Path

from fastapi.testclient import TestClient

from metallab.api import make_app
from metallab.contracts import WorkloadInput
from metallab.engine_source import choose_engine_source
from metallab.science import index_snapshot, snapshot


def _client(app):
    return TestClient(
        app, base_url="http://127.0.0.1:8765", headers={"Authorization": "Bearer " + app.state.auth.cli}
    )


def test_archived_build_keeps_exact_export_and_can_release_its_managed_source(tmp_path):
    original = tmp_path / "engine"
    original.mkdir()

    def git(*args):
        subprocess.run(["git", *args], cwd=original, capture_output=True, check=True)

    git("init", "--quiet")
    (original / "infer.py").write_text("def prefill_step_size():\n    return 32\n")
    git("add", "infer.py")
    git(
        "-c",
        "user.name=MetalLab Test",
        "-c",
        "user.email=fixture@example.test",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "--quiet",
        "-m",
        "Record prefill",
    )
    root = tmp_path / "workspace"
    app = make_app(root)
    store = app.state.lab.s
    copied = snapshot(original, "HEAD", root / "sources")
    with store.transaction() as db:
        engine = store.add(
            db,
            "engines",
            {
                "name": "Engine A",
                "kind": "mlx-lm",
                "adapter": "mlx-lm",
                "commit": copied["commit"],
                "snapshot": copied,
                "coverage": index_snapshot(db, copied),
            },
        )
        model = store.add(db, "models", {"kind": "mlx-lm"})
        workload = store.add(db, "workloads", WorkloadInput(name="Baseline", prompt="Hello").model_dump())
        run = store.add(
            db,
            "runs",
            {
                "engine_id": engine["id"],
                "model_id": model["id"],
                "workload_id": workload["id"],
                "status": "completed",
                "fixture": False,
                "metrics": {"decode_tps": 50},
            },
        )
        artifact = store.artifact(db, {"count": 16}, "measurements.json", run["id"])
        investigation = store.add(db, "investigations", {"status": "completed", "run_id": run["id"]})
        report = store.artifact(db, b"# Historical report\n", "report.md", investigation["id"])
        store.update(db, investigation["id"], report_id=report["id"])
        # A separate registration can share the copy but locks its bytes.
        duplicate = store.add(db, "engines", {"kind": "mlx-lm", "name": "Engine B", "snapshot": copied})

    client = _client(app)
    endpoint = f"/api/v1/maintenance/builds/{engine['id']}/archive"
    cleanup = f"/api/v1/maintenance/snapshots/{copied['id']}/cleanup"
    export = f"/api/v1/exports/{run['id']}?format=json"
    before = client.get(export)
    assert before.status_code == 200 and before.json()["source_references"]
    blocked = client.post(cleanup, json={"confirm": False})
    assert blocked.status_code == 400
    shared = client.post(endpoint, json={"confirm": False}).json()
    assert shared["reclaimable_bytes"] == 0 and shared["reclaim_reason"]
    assert client.post(
        f"/api/v1/maintenance/builds/{duplicate['id']}/archive", json={"confirm": True}
    ).is_success
    preview = client.post(endpoint, json={"confirm": False}).json()
    assert preview["reclaimable_bytes"] > 0 and not preview["archived_at"]
    archived = client.post(endpoint, json={"confirm": True}).json()
    assert archived["archived_at"] and Path(copied["path"]).is_dir()
    assert client.post(endpoint, json={"confirm": True}).json()["archived_at"] == archived["archived_at"]
    repeat = client.post(f"/api/v1/baselines/{run['id']}/repeat", json={})
    assert repeat.status_code == 409 and repeat.json()["error"]["code"] == "engine_archived"
    inventory = client.get("/api/v1/maintenance/recovery").json()["items"]
    assert inventory[0]["can_preview_cleanup"] and not inventory[0]["engines"]

    reviewed = client.post(cleanup, json={"confirm": False}).json()
    assert (
        client.post(cleanup, json={"confirm": True, "preview_key": reviewed["preview_key"]}).json()[
            "status"
        ]
        == "removed"
    )
    assert (original / "infer.py").is_file() and not Path(copied["path"]).exists()
    assert client.get(export).content == before.content
    assert client.get(f"/api/v1/artifacts/{artifact['id']}").json() == {"count": 16}
    frozen = client.get(f"/api/v1/investigations/{investigation['id']}/report")
    assert frozen.content == b"# Historical report\n"


def test_archive_is_blocked_for_each_engine_in_an_active_operation_trace(tmp_path):
    app = make_app(tmp_path / "workspace")
    store = app.state.lab.s
    with store.transaction() as db:
        reference, instrumented = [store.add(db, "engines", {"kind": "mlxl3"}) for _ in range(2)]
        run = store.add(db, "runs", {"engine_id": reference["id"], "status": "completed"})
        trace = store.add(
            db, "operation_traces", {"run_id": run["id"], "trace_engine_id": instrumented["id"]}
        )
        job = app.state.lab.job(db, "operation_trace", trace["id"])
    client = _client(app)
    for engine in (reference, instrumented):
        path = f"/api/v1/maintenance/builds/{engine['id']}/archive"
        scheduled = client.post(path, json={"confirm": True})
        assert scheduled.status_code == 409 and scheduled.json()["error"]["code"] == "engine_in_use"
    with store.transaction() as db:
        store.update(db, job["id"], status="completed")
    assert client.post(
        f"/api/v1/maintenance/builds/{instrumented['id']}/archive", json={"confirm": True}
    ).json()["archived_at"]


def test_discovery_does_not_reactivate_an_archived_build(tmp_path, monkeypatch):
    executable = tmp_path / "mlxl3"
    executable.touch(mode=0o700)
    found = {"executable": str(executable), "revision": "a" * 40, "ready": True, "path": str(tmp_path)}
    monkeypatch.setattr("metallab.discovery.find_engine", lambda *args, **kwargs: found)
    archived = {
        "kind": "mlxl3",
        "id": "stopped",
        "commit": found["revision"],
        "runtime": found["executable"],
        "archived_at": "2026-12-01",
    }
    assert choose_engine_source("mlxl3", [archived]).status == "engine_archived"
    assert choose_engine_source("mlxl3", [], explicit=archived).status == "engine_archived"
    assert choose_engine_source("mlxl3", []).status == "matched"
