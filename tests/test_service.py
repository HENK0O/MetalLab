import hashlib
import io
import json
import os
import zipfile

import pytest
from fastapi.testclient import TestClient

from metallab.api import make_app
from metallab.contracts import SessionInput
from metallab.lab import Lab
from metallab.reports import archive, bundle
from metallab.scheduler import Scheduler
from metallab.store import Problem, Store
from metallab.system import accelerator_lock


@pytest.fixture(autouse=True)
def isolate_fixture_accelerator(tmp_path, monkeypatch):
    # Fixture tests on the same host may run alongside an explicitly launched agent.
    monkeypatch.setattr("metallab.system.tempfile.gettempdir", lambda: str(tmp_path))


def make_lab(root):
    lab = Lab(Store(root))
    lab.fixture()
    worker = Scheduler(lab)
    return lab, worker


def test_native_demo_is_replayable_and_does_not_create_workspace_records(tmp_path):
    from metallab.science.compare import compare
    from metallab.store import digest

    app = make_app(tmp_path / "workspace")
    client = TestClient(
        app, base_url="http://127.0.0.1:8765", headers={"Authorization": "Bearer " + app.state.auth.cli}
    )
    before = client.get("/api/v1/state").json()
    demo = client.get("/api/v1/demo/comparison?download=true")
    assert demo.is_success and "attachment" in demo.headers["content-disposition"]
    assert str(tmp_path).encode() not in demo.content and b"/Users/" not in demo.content
    document = demo.json()
    for pair in document["pairs"]:
        for side in ("baseline", "candidate"):
            record = pair[side]
            assert record["artifact_sha256"] == digest(
                {key: value for key, value in record.items() if key != "artifact_sha256"}
            )
    decision = compare(document["pairs"], document["decision"]["plan"], allow_token_digests=True)
    assert decision == document["decision"]
    assert decision["quality"] == "passed" and decision["verdict"] == "inconclusive"
    assert client.get("/api/v1/state").json() == before


def test_loopback_host_origin_ticket_csrf_and_artifacts(tmp_path):
    app = make_app(tmp_path)
    client = TestClient(app, base_url="http://127.0.0.1:8765")
    endpoint = "/api/v1"
    assert client.get(endpoint + "/state").status_code == 401
    assert client.get(endpoint + "/state", headers={"host": "rebinding.invalid:8765"}).status_code == 403
    assert client.get(endpoint + "/artifacts/unknown").status_code == 401
    origin = {"origin": "http://127.0.0.1:8765"}
    ticket = {"token": app.state.auth.issue()}
    assert (
        client.post(
            endpoint + "/auth/exchange", json=ticket, headers={"origin": "https://elsewhere.invalid"}
        ).status_code
        == 403
    )
    res = client.post(endpoint + "/auth/exchange", json=ticket, headers=origin)
    assert res.is_success and "HttpOnly" in res.headers["set-cookie"]
    assert client.post(endpoint + "/auth/exchange", json=ticket, headers=origin).status_code == 401
    assert client.get(endpoint + "/state").json()["runs"] == []
    assert client.post(endpoint + "/fixture", json={}, headers=origin).status_code == 403
    assert client.post(
        endpoint + "/fixture", json={}, headers={**origin, "X-CSRF-Token": res.json()["csrf"]}
    ).is_success


def test_submission_and_restart(tmp_path):
    app = make_app(tmp_path)
    client = TestClient(
        app, base_url="http://127.0.0.1:8765", headers={"Authorization": "Bearer " + app.state.auth.cli}
    )
    lab = app.state.lab
    lab.fixture()
    run = lab.state()["runs"][0]
    inputs = {k: run[k] for k in ("engine_id", "model_id", "workload_id")}
    first = client.post("/api/v1/baselines", json=inputs, headers={"Idempotency-Key": "trial1"})
    second = client.post("/api/v1/baselines", json=inputs, headers={"Idempotency-Key": "trial1"})
    assert first.is_success and first.json() == second.json()
    changed = client.post(
        "/api/v1/baselines", json={**inputs, "model_id": "different"}, headers={"Idempotency-Key": "trial1"}
    )
    assert changed.status_code == 409
    with lab.s.transaction() as db:
        lab.s.update(db, first.json()["id"], status="running")
    Scheduler(Lab(Store(tmp_path))).recover()
    events = lab.s.events()
    assert events[-1]["state"] == "interrupted"
    assert lab.s.events(events[-2]["id"]) == events[-1:]


def test_repeat_baseline_uses_recorded_inputs_and_profile(tmp_path):
    app = make_app(tmp_path)
    client = TestClient(
        app, base_url="http://127.0.0.1:8765", headers={"Authorization": "Bearer " + app.state.auth.cli}
    )
    lab = app.state.lab
    lab.fixture()
    run = lab.state()["runs"][0]
    url = f"/api/v1/baselines/{run['id']}/repeat"
    assert client.post(url, json={}).status_code == 409
    profile = {"label": "MLXL3 Desktop", "settings": {"mtp": False}}
    with lab.s.transaction() as db:
        lab.s.update(db, run["id"], status="completed", manifest={"runtime_profile": profile})
    headers = {"Idempotency-Key": "repeat-run"}
    response = client.post(url, json={}, headers=headers)
    assert response.is_success and client.post(url, json={}, headers=headers).json() == response.json()
    repeated = client.get(f"/api/v1/runs/{response.json()['run_id']}").json()
    assert all(repeated[key] == run[key] for key in ("engine_id", "model_id", "workload_id"))
    assert repeated["runtime_profile"] == profile
    assert repeated["repeat_run_id"] == run["id"] and repeated["status"] == "queued"


def test_bounded_search_and_redacted_export(tmp_path, monkeypatch):
    monkeypatch.setattr("metallab.scheduler.disk_guard", lambda _: None)
    lab, worker = make_lab(tmp_path)
    assert worker.step()
    state = lab.state()
    run = state["runs"][0]
    assert run["status"] == "completed", run.get("reason")
    with lab.s.transaction() as db:
        session = lab.session(db, SessionInput(run_id=run["id"], max_candidates=3).model_dump())
    for _ in range(4):
        worker.plan()
        worker.step()
    state = lab.state()
    result = state["sessions"][0]
    assert result["status"] == "completed" and result["attempts"] == 3
    assert len({e["delta"]["prefill_step_size"] for e in state["experiments"]}) == 3
    assert all(e["decision"] for e in state["experiments"])
    report = bundle(lab.s, session["id"])
    assert report["fixture"] and len(report["experiments"]) == 3
    assert run["manifest"]["workload"]["prompt"] not in json.dumps(report)
    assert str(tmp_path) not in json.dumps(report)
    with zipfile.ZipFile(io.BytesIO(archive(report))) as z:
        for line in z.read("SHA256SUMS").decode().splitlines():
            sha, name = line.split("  ")
            assert hashlib.sha256(z.read(name)).hexdigest() == sha


def test_reservations_survive_pause_restart_stop(tmp_path, monkeypatch):
    monkeypatch.setattr("metallab.scheduler.disk_guard", lambda _: None)
    lab, worker = make_lab(tmp_path)
    worker.step()
    with lab.s.transaction() as db:
        run = lab.s.items(db, "runs")[0]
        session = lab.session(db, SessionInput(run_id=run["id"]).model_dump())
    worker.plan()
    worker.recover()
    with lab.s.transaction() as db:
        row = lab.s.get(db, session["id"])
        assert row["status"] == "paused" and row["attempts"] == 1
        lab.control(db, row["id"], "resume")
        lab.control(db, row["id"], "stop")
        with pytest.raises(Problem):
            lab.control(db, row["id"], "resume")
    worker.plan()
    assert lab.state()["sessions"][0]["status"] == "stopped"


def test_resource_guard_and_gpu_exclusivity(tmp_path, monkeypatch):
    lab, worker = make_lab(tmp_path)
    fd = accelerator_lock()
    try:
        assert not worker.step()
        assert lab.state()["jobs"][0]["status"] == "queued"
    finally:
        os.close(fd)
    monkeypatch.setattr("metallab.scheduler.disk_guard", lambda _: "Disk is full.")
    worker.step()
    run = lab.state()["runs"][0]
    assert run["guard"] and run["status"] == "failed"
    assert not lab.state()["artifacts"]


def test_atomic_artifact_integrity(tmp_path, monkeypatch):
    lab, _ = make_lab(tmp_path)
    run = lab.state()["runs"][0]
    with lab.s.transaction() as db:
        item = lab.s.artifact(db, {"v": 1}, "test.json", run["id"])
    (lab.s.files / item["sha256"]).write_bytes(b"corrupt")
    with pytest.raises(Problem):
        lab.s.artifact_bytes(item)

    def interrupt(*args):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", interrupt)
    with pytest.raises(OSError), lab.s.transaction() as db:
        lab.s.artifact(db, {"v": 2}, "partial.json", run["id"])
    assert len(lab.state()["artifacts"]) == 1


def test_research_source_proposal_reserves_attempt_without_execution(tmp_path, monkeypatch):
    import subprocess

    from metallab import science

    repo = tmp_path / "engine"
    repo.mkdir()

    def git(*args):
        subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)

    git("init")
    (repo / "kernel.py").write_text("def step():\n    return 1\n")
    git("add", "kernel.py")
    git("-c", "user.name=Example", "-c", "user.email=dev@example.invalid", "commit", "-m", "Initial kernel")
    lab, worker = make_lab(tmp_path / "state")
    monkeypatch.setattr("metallab.scheduler.disk_guard", lambda _: None)
    worker.step()
    with lab.s.transaction() as db:
        run = lab.s.items(db, "runs")[0]
        snap = science.snapshot(repo, "HEAD", lab.s.root / "sources")
        lab.s.update(db, run["engine_id"], snapshot=snap)
        session = lab.session(
            db, SessionInput(run_id=run["id"], max_candidates=1, review_source=True).model_dump()
        )
    patch = "diff --git a/kernel.py b/kernel.py\n--- a/kernel.py\n+++ b/kernel.py\n@@ -1,2 +1,2 @@\n def step():\n-    return 1\n+    return 2\n"
    monkeypatch.setattr(
        science,
        "source_proposal",
        lambda *a, **k: {
            "patch": patch,
            "allowed_paths": ["kernel.py"],
            "signature": "test",
            "mechanism": "Synthetic source proposal",
        },
    )
    worker.draft()
    worker.plan()
    state = lab.state()
    assert state["sessions"][0]["attempts"] == 1 and state["sessions"][0]["status"] == "completed"
    exp = state["experiments"][0]
    assert exp["status"] == "awaiting_approval"
    assert all(j["kind"] != "source_smoke" for j in state["jobs"])
    report = bundle(lab.s, session["id"])
    from metallab.reports import attachments

    assert not attachments(lab.s, report)
    files = attachments(lab.s, report, include_patch=True, include_raw=True)
    uploaded = files["patches/" + exp["id"] + ".patch"]
    assert hashlib.sha256(uploaded).hexdigest() == report["experiments"][0]["source_patch_digest"]
    assert any(k.startswith("raw/") for k in files)
    assert (repo / "kernel.py").read_text() == "def step():\n    return 1\n"


def test_guided_investigation_queues_baseline_and_screening(tmp_path, monkeypatch):
    from metallab import adapters, discovery, investigations

    monkeypatch.setattr("metallab.scheduler.disk_guard", lambda _: None)
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    candidate = {"path": str(checkpoint), "name": "Local MLX model", "kind": "mlx-lm", "ready": True}
    monkeypatch.setattr(discovery, "inspect_candidate", lambda _: candidate)
    monkeypatch.setattr(discovery, "find_models", lambda **_: {"items": [candidate.copy()]})
    monkeypatch.setattr(discovery, "find_engine", lambda *_, **__: pytest.fail("Use the registered engine"))
    app = make_app(tmp_path / "state")
    lab = app.state.lab
    lab.prepare_model = lambda path: {"path": path, "kind": "mlx-lm", "files": {}, "context_limit": 2048}
    with lab.s.transaction() as db:
        lab.s.add(
            db,
            "engines",
            {"kind": "mlx-lm", "adapter": "mlx-lm", "path": str(tmp_path), "runtime": __file__},
        )
    real_benchmark = adapters.benchmark

    def known_measurement(engine, model, workload, config, **kwargs):
        if progress := kwargs.get("progress"):
            progress("loading_model")
            progress("model_ready")
            progress("generating")
        measurement = real_benchmark({"kind": "fixture"}, {"kind": "fixture"}, workload, {}, **kwargs)
        measurement["prompt_tokens"] = 180
        if config:
            measurement["metrics"]["prefill_tps"] *= 1.2
        return measurement

    monkeypatch.setattr(adapters, "benchmark", known_measurement)
    client = TestClient(
        app, base_url="http://127.0.0.1:8765", headers={"Authorization": "Bearer " + app.state.auth.cli}
    )
    scan = client.post("/api/v1/local-models/search", json={})
    assert scan.json()["items"][0]["engine_ready"] is True
    response = client.post("/api/v1/investigations", json={"model_path": str(checkpoint)})
    assert response.status_code == 200
    investigation_id = response.json()["id"]
    worker = app.state.worker
    worker.step()
    worker.step()
    investigations.advance(lab)
    worker.step()
    investigations.advance(lab)
    result = client.get("/api/v1/investigations/" + investigation_id).json()
    assert result["status"] == "completed"
    baseline_job = client.get("/api/v1/jobs/" + result["baseline_job_id"]).json()
    assert baseline_job["measurement_phase"] == "saving_measurement"
    assert [
        e["state"]
        for e in baseline_job["events"]
        if e["state"] in {"loading_model", "model_ready", "generating"}
    ] == ["loading_model", "model_ready", "generating"]
    assert baseline_job["model_loaded_at"] <= baseline_job["measurement_phase_at"]
    assert result["findings"][-1]["status"] == "promising"
    assert "confirmation" in result["findings"][-1]["summary"]
    experiment = client.get("/api/v1/experiments/" + result["experiment_id"]).json()
    assert experiment["decision"]["phase"] == "screening"
    assert len(experiment["pairs"]) == 2

    response = client.post(
        "/api/v1/investigations",
        json={"model_path": str(checkpoint), "measure_only": True, "workload_preset": "long"},
    )
    assert response.is_success and response.json()["measure_only"] is True
    measure_id = response.json()["id"]
    worker.step()
    worker.step()
    investigations.advance(lab)
    measured = client.get("/api/v1/investigations/" + measure_id).json()
    assert measured["status"] == "completed" and "experiment_id" not in measured
    with lab.s.connection() as db:
        run = lab.s.get(db, measured["run_id"], "runs")
        workload = lab.s.get(db, run["workload_id"], "workloads")
    assert workload["preset"] == "long" and workload["max_tokens"] == 128

    response = client.post("/api/v1/investigations", json={"model_path": str(checkpoint)})
    other_id = response.json()["id"]
    worker.step()
    cancelled = client.post("/api/v1/investigations/" + other_id + "/cancel", json={}).json()
    assert cancelled["status"] == "cancelled"
    assert client.get("/api/v1/runs/" + cancelled["run_id"]).json()["status"] == "cancelled"
    assert worker.step() is False


def test_research_reuses_saved_measurement_without_a_new_baseline(tmp_path):
    app = make_app(tmp_path / "workspace")
    store = app.state.lab.s
    with store.transaction() as db:
        engine = store.add(
            db, "engines", {"kind": "mlxl3", "commit": "a", "runtime_digest": "b", "snapshot": {"id": "c"}}
        )
        model = store.add(db, "models", {"kind": "mlxl3", "path": str(tmp_path), "fingerprint": "d"})
        workload = store.add(
            db, "workloads", {"prompt": "List three colors.", "seed": 12, "max_tokens": 24}
        )
        run = store.add(
            db,
            "runs",
            {
                "status": "completed",
                "engine_id": engine["id"],
                "model_id": model["id"],
                "workload_id": workload["id"],
                "manifest": {"engine": engine, "model": model, "workload": workload},
                "effective_config": {"temperature": 0, "max_tokens": 24},
                "metrics": {"decode_tps": 50},
            },
        )
        original = store.add(
            db,
            "investigations",
            {"name": "Local model", "status": "completed", "measure_only": True, "run_id": run["id"]},
        )
        store.update(db, workload["id"], seed=13)

    client = TestClient(
        app, base_url="http://127.0.0.1:8765", headers={"Authorization": "Bearer " + app.state.auth.cli}
    )
    path = "/api/v1/investigations/" + original["id"] + "/research/reuse"
    assert client.post(path, json={}).json()["error"]["code"] == "measurement_scope"
    with store.transaction() as db:
        store.update(db, workload["id"], seed=12)

    response = client.post(path, json={}, headers={"Idempotency-Key": "reuse"})
    assert response.is_success, response.text
    item = response.json()
    assert item["status"] == "analyzing"
    assert item["run_id"] == run["id"]
    assert item["reused_measurement_id"] == original["id"]
    assert client.post(path, json={}, headers={"Idempotency-Key": "reuse"}).json() == item
    assert client.post(path, json={}).json()["error"]["code"] == "investigation_active"
    with store.connection() as db:
        assert store.items(db, "runs") == [run]
        assert store.get(db, original["id"], "investigations") == original
        assert [job["kind"] for job in store.items(db, "jobs")] == ["optimization_research"]


@pytest.mark.parametrize(
    "ending", ["complete", "failed baseline", "queued", "preparation", "benchmark", "source review"]
)
def test_optimization_agent_saves_reports_from_connected_revision(tmp_path, monkeypatch, ending):
    import subprocess

    from metallab import adapters, discovery, investigations, science
    from metallab.science import deep_research

    repository = tmp_path / "engine"
    repository.mkdir()

    def git(*args):
        subprocess.run(["git", "-C", str(repository), *args], check=True, capture_output=True)

    git("init")
    (repository / "inference.py").write_text(
        "def prefill_step_size():\n    # Evaluate prompt cache in chunks.\n    return 2048\n"
        "\n\ndef take_token(output):\n    return output.item()\n"
    )
    (repository / "opti.md").write_text("Tested chunked prefill. Exact token outputs are required.\n")
    git("add", ".")
    git("-c", "user.name=Example", "-c", "user.email=dev@example.invalid", "commit", "-m", "Record prefill")
    app = make_app(tmp_path / "workspace")
    lab = app.state.lab
    worker = app.state.worker
    checkpoint = tmp_path / "weights"
    checkpoint.mkdir()
    candidate = {"path": str(checkpoint), "name": "Example local model", "kind": "mlx-lm", "ready": True}
    monkeypatch.setattr(discovery, "inspect_candidate", lambda _: candidate)
    monkeypatch.setattr("metallab.scheduler.disk_guard", lambda _: None)
    lab.prepare_model = lambda path: {
        "path": path,
        "name": "Example local model",
        "kind": "mlx-lm",
        "files": {},
        "context_limit": 2048,
        "fingerprint": "b" * 64,
    }
    snapshot = science.snapshot(repository, "HEAD", lab.s.root / "sources")
    with lab.s.transaction() as db:
        engine = lab.save_engine(
            db,
            {
                "kind": "mlx-lm",
                "adapter": "mlx-lm",
                "path": snapshot["path"],
                "runtime": __file__,
                "runtime_digest": "c" * 64,
                "snapshot": snapshot,
                "commit": snapshot["commit"],
            },
        )
    native = adapters.benchmark
    stopped_early = ending in {"queued", "preparation", "benchmark", "source review"}
    measured = ending in {"complete", "source review"}

    def measurement(engine, _model, workload, config, **kwargs):
        if ending == "benchmark":
            stopped = client.post(f"/api/v1/investigations/{rid}/finish", json={}).json()
            assert stopped["finish_requested_at"]
            assert kwargs["cancelled"]()
        if not measured:
            raise adapters.AdapterError("memory_pressure", "The test runtime stopped.")
        record = native({"kind": "fixture"}, {"kind": "fixture"}, workload, config, **kwargs)
        return {**record, "adapter": engine["kind"], "engine_commit": engine["commit"]}

    monkeypatch.setattr(adapters, "benchmark", measurement)
    client = TestClient(
        app,
        base_url="http://127.0.0.1:8765",
        headers={"Authorization": "Bearer " + app.state.auth.cli},
    )
    start = client.post(
        "/api/v1/investigations",
        json={
            "model_path": str(checkpoint),
            "engine_id": engine["id"],
            "research": {
                "profile": "controlled",
                "objective": "prefill_tps",
                "max_tokens": 8,
                "goal": "Check cache behavior.",
                "prompt": (
                    "List the first three prime numbers."
                    if ending == "complete"
                    else "This private workload text stays out of the report."
                ),
            },
        },
    )
    assert start.status_code == 200, start.text
    rid = start.json()["id"]
    assert start.json()["research_progress"]["completed"] == 0
    if ending == "queued":
        stop = client.post(f"/api/v1/investigations/{rid}/finish", json={}).json()
        repeated = client.post(f"/api/v1/investigations/{rid}/finish", json={}).json()
        assert repeated["analysis_job_id"] == stop["analysis_job_id"]
    elif ending == "preparation":
        prepare_model = lab.prepare_model

        def finish_during_preparation(path):
            stopped = client.post(f"/api/v1/investigations/{rid}/finish", json={}).json()
            assert stopped["status"] == "preparing"
            return prepare_model(path)

        lab.prepare_model = finish_during_preparation
    elif ending == "source review":
        analyze = deep_research.analyze_repository

        def finish_at_first_inventory(*args, checkpoint, **kwargs):
            def stop_at_checkpoint(stage, data):
                if stage.startswith("inventory."):
                    assert data["inventory"]
                    stopped = client.post(f"/api/v1/investigations/{rid}/finish", json={}).json()
                    assert stopped["status"] == "analyzing"
                    worker.shutdown.set()
                checkpoint(stage, data)

            return analyze(*args, **kwargs, checkpoint=stop_at_checkpoint)

        monkeypatch.setattr(deep_research, "analyze_repository", finish_at_first_inventory)
    while worker.step():
        investigations.advance(lab)
    detail = client.get(f"/api/v1/investigations/{rid}").json()
    assert detail.get("status") == ("stopped" if stopped_early else "completed"), detail
    baseline_status = {
        "queued": "not started",
        "preparation": "not started",
        "benchmark": "cancelled",
        "failed baseline": "failed",
    }.get(ending, "completed")
    assert detail["research_summary"]["baseline_status"] == baseline_status
    assert detail["research_summary"]["commit"] == snapshot["commit"]
    markdown = client.get(f"/api/v1/investigations/{rid}/report")
    assert markdown.is_success
    assert "attachment;" in markdown.headers["content-disposition"]
    assert "# MetalLab optimization investigation" in markdown.text
    assert snapshot["commit"] in markdown.text and "private workload text" not in markdown.text
    config = client.get(f"/api/v1/investigations/{rid}/report?format=json").json()
    assert config["result_summary"] == detail["research_summary"]["result_summary"]
    assert "## Research result" in markdown.text and config["result_summary"]["headline"]
    summary = client.get(f"/api/v1/investigations/{rid}/summary").json()
    assert summary == detail["research_summary"]["result_summary"] == config["result_summary"]
    assert summary["headline"]
    assert summary["baseline_id"] == config["baseline"]["id"]
    if ending == "complete":
        verification = client.get(f"/api/v1/investigations/{rid}/verification/template")
        assert verification.is_success, verification.text
        saved = verification.json()["workloads"]
        assert saved["primary"]["prompt"] == "List the first three prime numbers."
        assert saved["held_out"]["prompt"] == "Name a fruit."
        # Reports made before the result screen was introduced can still be summarized.
        config.pop("result_summary")
        prior = {key: value for key, value in detail["research_summary"].items() if key != "result_summary"}
        with lab.s.transaction() as db:
            legacy = lab.s.artifact(db, config, "legacy-report.json", rid)
            lab.s.update(db, rid, research_data_id=legacy["id"], research_summary=prior)
        assert client.get(f"/api/v1/investigations/{rid}/summary").json() == summary
    if stopped_early:
        progress = detail["research_progress"]
        assert detail["report_status"] == config["status"] == "partial"
        assert progress["completed"] < progress["total"]
        assert config["stopped_at"] == progress
        assert "-partial.md" in markdown.headers["content-disposition"]
        assert "Last checkpoint" in markdown.text
        assert bool(config["analysis"].get("inventory")) == (ending == "source review")
    else:
        assert detail["research_progress"]["completed"] == detail["research_progress"]["total"]
        assert config["analysis"]["depth"] == "deep"
        assert "revision_study" in markdown.text
    if measured:
        assert config["baseline"]["metrics"]["prefill_tps"] > 0
    else:
        assert config["baseline"]["metrics"] == {}
        if ending == "failed baseline":
            assert "The test runtime stopped." in markdown.text
    assert config["public"]["calls"] == 0
    assert config["engine"]["source_connected"] is True
