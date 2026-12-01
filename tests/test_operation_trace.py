import hashlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from metallab import adapters
from metallab.api import make_app
from metallab.operation_trace import OPERATION, PHASE, parse_cache_trace
from metallab.science.result_summary import PROPOSAL_SELECTION_VERSION
from metallab.store import digest

CAPTURE = {
    "version": 1,
    "operation": OPERATION,
    "phase": PHASE,
    "calls": 0,
    "wall_ns": 0,
    "window_ns": 320_000_000,
    "generated_tokens": 16,
}
QUALITY = {"token_hash": "1" * 16, "generated_tokens": 16, "stop_reason": "length"}


def test_trace_requires_one_event_inside_the_correct_completed_request():
    ready = {"type": "ready"}
    event = {"type": "operation_trace", "request_id": "measurement", **CAPTURE}
    complete = {"type": "complete", "request_id": "measurement"}
    assert parse_cache_trace([ready, event, complete], ready, complete, 16) == CAPTURE
    positive = {**event, "calls": 12, "wall_ns": 6_000_000}
    assert parse_cache_trace([ready, positive, complete], ready, complete, 16)["calls"] == 12
    for events in (
        [ready, complete],
        [ready, complete, event],
        [ready, event, event, complete],
        [ready, {**event, "request_id": "another-request"}, complete],
        [ready, {**event, "wall_ns": 25}, complete],
    ):
        with pytest.raises(adapters.AdapterError, match="complete, request-scoped"):
            parse_cache_trace(events, ready, complete, 16)


@pytest.mark.parametrize("match_output", [True, False])
def test_report_trace_keeps_only_an_exact_replay_and_links_the_capture(tmp_path, monkeypatch, match_output):
    monkeypatch.setattr("metallab.system.tempfile.gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr("metallab.scheduler.disk_guard", lambda _: None)
    app = make_app(tmp_path / "workspace")
    lab = app.state.lab
    store = lab.s
    runtime = str(Path(__file__).resolve())
    with store.transaction() as db:
        engine = store.add(
            db,
            "engines",
            {
                "kind": "mlxl3",
                "commit": "a" * 40,
                "runtime": runtime,
                "runtime_files": {runtime: {"sha256": "b" * 64}},
                "runtime_digest": "b" * 64,
                "dependency_digest": "c" * 40,
                "snapshot": {"id": "test"},
                "adapter_version": 1,
                "runtime_info": {"bridge_protocol": 1, "operation_trace_protocol": 1},
            },
        )
        model = store.add(db, "models", {"kind": "mlxl3", "fingerprint": "d" * 64})
        work = store.add(db, "workloads", {"prompt": "The original request", "seed": 0, "max_tokens": 16})
        run = store.add(
            db,
            "runs",
            {
                "status": "completed",
                "fixture": False,
                "engine_id": engine["id"],
                "model_id": model["id"],
                "workload_id": work["id"],
                "manifest": {"engine": engine},
                "effective_config": {"max_tokens": 16},
                "quality": QUALITY,
            },
        )
        item = store.add(db, "investigations", {"status": "completed", "run_id": run["id"]})
        report = store.artifact(
            db,
            {
                "engine": {"commit": engine["commit"]},
                "model": model,
                "workload": {"digest": digest([work["prompt"], 0, 16])},
                "baseline": {"id": run["id"], "effective_config": run["effective_config"]},
                "result_summary": {
                    "proposal_selection_version": PROPOSAL_SELECTION_VERSION,
                    "capture_plan": {"operation": OPERATION},
                },
            },
            "report.json",
            item["id"],
        )
        store.update(db, item["id"], research_data_id=report["id"])

    def benchmark(engine_arg, model_arg, work_arg, *, trace_cache_clear, **options):
        assert trace_cache_clear and engine_arg == engine and model_arg == model and work_arg == work
        return {
            "effective_config": run["effective_config"],
            "quality": QUALITY if match_output else {**QUALITY, "token_hash": "2" * 16},
            "raw": {"operation_trace": CAPTURE},
        }

    monkeypatch.setattr(adapters, "benchmark", benchmark)
    client = TestClient(
        app, base_url="http://127.0.0.1:8765", headers={"Authorization": "Bearer " + app.state.auth.cli}
    )
    route = f"/api/v1/investigations/{item['id']}/operation-trace"
    assert client.get(route).json()["available"]
    queued = client.post(route, json={}).json()
    assert queued["job"]["state"] == "queued"
    assert client.post(route, json={}).json()["job"]["id"] == queued["job"]["id"]
    assert app.state.worker.step()
    finished = client.get(route).json()
    if match_output:
        assert finished["job"]["state"] == "completed" and finished["result"]["calls"] == 0
        artifact_id = finished["result"]["artifact_id"]
        response = client.get("/api/v1/artifacts/" + artifact_id)
        assert response.json()["capture"] == CAPTURE
        assert response.json()["scope"]["run_id"] == run["id"]
        assert work["prompt"] not in response.text
        with store.connection() as db:
            sha = store.get(db, artifact_id, "artifacts")["sha256"]
        assert hashlib.sha256(response.content).hexdigest() == sha
    else:
        assert finished["job"]["state"] == "failed"
        assert finished["result"] is None
