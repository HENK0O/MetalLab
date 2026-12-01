"""An external comparison reuses the saved investigation and native decision gates."""

import hashlib
import json

import pytest
from fastapi.testclient import TestClient

from metallab.api import make_app
from metallab.store import digest


@pytest.fixture
def comparison(tmp_path):
    app = make_app(tmp_path / "workspace")
    store = app.state.lab.s
    client = TestClient(
        app,
        base_url="http://127.0.0.1:8765",
        headers={"Authorization": "Bearer " + app.state.auth.cli},
    )
    proposal = "c" * 64
    with store.transaction() as db:
        engine = store.add(
            db,
            "engines",
            {"kind": "mlxl3", "commit": "a" * 40, "runtime_digest": "b" * 64, "snapshot": {"id": "source"}},
        )
        model = store.add(db, "models", {"kind": "mlxl3", "fingerprint": "d" * 64})
        workload = store.add(
            db,
            "workloads",
            {
                "prompt": "Private primary workload",
                "held_out_prompt": "Private holdout",
                "seed": 2,
                "max_tokens": 8,
            },
        )
        run = store.add(
            db,
            "runs",
            {
                "status": "completed",
                "engine_id": engine["id"],
                "model_id": model["id"],
                "workload_id": workload["id"],
                "fixture": False,
                "effective_config": {"temperature": 0},
                "manifest": {"hardware": {"chip": "Apple Silicon", "arch": "arm64"}},
            },
        )
        inv = store.add(db, "investigations", {"status": "completed", "run_id": run["id"]})
        report = store.artifact(
            db,
            {
                "baseline": {"id": run["id"]},
                "model": {"fingerprint": model["fingerprint"]},
                "engine": {"commit": engine["commit"]},
                "workload": {
                    "digest": digest([workload["prompt"], workload["seed"], workload["max_tokens"]])
                },
                "objective": "decode_tps",
                "result_summary": {"headline": "Test a measured kernel", "hypothesis_signature": proposal},
            },
            "report.json",
            inv["id"],
        )
        store.update(db, inv["id"], research_data_id=report["id"])
    path = f"/api/v1/investigations/{inv['id']}/verification"
    response = client.get(path + "/template")
    assert response.is_success and "attachment;" in response.headers["content-disposition"]
    data = response.json()
    assert data["workloads"]["primary"]["prompt"] == "Private primary workload"
    assert data["context"]["proposal_signature"] == proposal
    data["candidate"].update(revision="e" * 40, runtime_digest="f" * 64)
    data["conditions"]["protocol"] = "Matched greedy captures with alternating order."

    def arm(case, i, side):
        candidate = side == "candidate"
        return {
            "run_id": f"{case}-{i}-{side}",
            "artifact_sha256": digest([case, i, side]),
            "metrics": {
                "decode_tps": 120.0 if candidate else 100.0,
                "ttft_ms": 199.0 if candidate else 200.0,
                "peak_memory_bytes": 1000000000,
            },
            "quality": {"token_ids": [1, 7], "generated_tokens": 2, "stop_reason": "eos"},
        }

    data["pairs"] = [
        {
            "case": case,
            "order": "AB" if i % 2 == 0 else "BA",
            "baseline": arm(case, i, "baseline"),
            "candidate": arm(case, i, "candidate"),
        }
        for case in ("primary", "held-out")
        for i in range(8)
    ]
    return client, store, path, data


def test_import_persists_paired_verdict_and_reuses_identical_submission(comparison):
    client, store, path, data = comparison
    assert client.get(path).json() == {"available": True, "reason": None, "comparison": None}
    response = client.post(path, json=data, headers={"Idempotency-Key": "comparison"})
    assert response.is_success, response.text
    entry = response.json()
    assert "pairs" not in entry
    assert entry["source"] == "external_comparison"
    assert entry["decision"]["verdict"] == "validated improvement"
    assert entry["decision"]["quality"] == "passed"
    assert {row["objective"]["n"] for row in entry["decision"]["cases"]} == {8}
    assert entry["decision"]["cases"][0]["guards"]["ttft_ms"]["samples"]["candidate"] == 199.0
    assert client.post(path, json=data, headers={"Idempotency-Key": "comparison"}).json() == entry
    assert client.post(path, json=data, headers={"Idempotency-Key": "another-key"}).json() == entry
    assert client.get(path).json()["comparison"] == entry
    with store.connection() as db:
        assert store.items(db, "jobs") == []
        assert len(store.items(db, "experiments")) == 1
    evidence = client.get(f"/api/v1/artifacts/{entry['artifact_ids'][0]}")
    assert evidence.is_success and "Private" not in evidence.text
    assert len(evidence.json()["pairs"]) == 16


@pytest.mark.parametrize("method", ["ids", "hashes", "stopping"])
def test_parity_divergence_is_recorded_as_failed(comparison, method):
    client, _, path, data = comparison
    pair = data["pairs"][0]
    if method == "hashes":
        pair["baseline"]["quality"].pop("token_ids")
        pair["candidate"]["quality"].pop("token_ids")
        pair["baseline"]["quality"]["mlxl3_token_hash"] = "1" * 16
        pair["candidate"]["quality"]["mlxl3_token_hash"] = "2" * 16
    elif method == "ids":
        pair["candidate"]["quality"]["token_ids"] = [7, 1]
    else:
        pair["candidate"]["quality"]["stop_reason"] = "max_tokens"
    response = client.post(path, json=data)
    assert response.is_success, response.text
    decision = response.json()["decision"]
    assert decision["verdict"] == "validation failed" and decision["quality"] == "failed"


def test_incomplete_captures_keep_a_descriptive_result(comparison):
    client, _, path, data = comparison
    data["pairs"] = data["pairs"][:2]
    response = client.post(path, json=data)
    assert response.is_success, response.text
    assert response.json()["decision"]["verdict"] == "incomplete"


def test_scope_and_nonfinite_metrics_fail_without_saving(comparison):
    client, store, path, data = comparison
    data["workloads"]["primary"]["prompt"] = "A different prompt"
    rejected = client.post(path, json=data)
    assert rejected.status_code == 409 and rejected.json()["error"]["code"] == "comparison_scope"
    del data["workloads"]
    data["pairs"][0]["baseline"]["metrics"]["decode_tps"] = float("nan")
    rejected = client.post(path, content=json.dumps(data), headers={"Content-Type": "application/json"})
    assert rejected.status_code == 422
    with store.connection() as db:
        assert store.items(db, "experiments") == []


def test_import_checks_raw_bytes_and_claims_before_retaining_private_capture(comparison):
    client, store, path, data = comparison
    data["pairs"] = data["pairs"][:2]
    arm = data["pairs"][0]["baseline"]
    capture = json.dumps({key: arm[key] for key in ("metrics", "quality")}, indent=2) + "\n"
    sha = hashlib.sha256(capture.encode()).hexdigest()
    arm["artifact_sha256"] = sha
    data["raw_samples"] = {sha: capture.strip()}
    wrong_digest = client.post(path, json=data)
    assert wrong_digest.json()["error"]["code"] == "capture_digest"
    data["raw_samples"][sha] = capture
    arm["metrics"]["decode_tps"] = 101.0
    wrong_value = client.post(path, json=data)
    assert wrong_value.json()["error"]["code"] == "capture_claim"
    arm["metrics"]["decode_tps"] = 100.0
    with store.connection() as db:
        assert store.items(db, "experiments") == []
    imported = client.post(path, json=data)
    assert imported.is_success, imported.text
    entry = imported.json()
    assert entry["sample_provenance"] == {"hashes_verified": 1, "hashes_reported": 4}
    assert client.get("/api/v1/artifacts/" + entry["raw_artifact_id"]).json() == {sha: capture}
    assert "raw_samples" not in client.get("/api/v1/artifacts/" + entry["artifact_ids"][0]).json()
    assert client.post(path, json=data).json()["id"] == entry["id"]


def test_legacy_text_report_preserves_original_comparisons_and_reuses_the_baseline(
    comparison, monkeypatch, tmp_path
):
    client, store, path, data = comparison
    context = data["context"]
    rid = context["investigation_id"]
    imported = client.post(path, json=data)
    assert imported.is_success, imported.text
    old_comparison = imported.json()
    monkeypatch.setattr("metallab.science.snapshots._owned", lambda *_: None)
    with store.transaction() as db:
        investigation = store.get(db, rid, "investigations")
        artifact = store.get(db, investigation["research_data_id"], "artifacts")
        old = json.loads(store.artifact_bytes(artifact))
        old["version"] = 1
        old["goal"] = "Review the original request."
        old["engine"]["adapter"] = "mlxl3"
        old["baseline"]["status"] = "completed"
        old["result_summary"].update(
            headline="Time the image encoder",
            benchmark_details_version=2,
            capture_plan={},
        )
        vision = {
            "signature": context["proposal_signature"],
            "status": "review only",
            "baseline_run_id": context["baseline_id"],
            "experiment": "Time an image-only operation.",
            "rank_score": 30,
            "target": {"id": "vision", "path": "native/src/inkling2_vision.rs", "line_start": 512},
        }
        text = {
            **vision,
            "signature": "b" * 64,
            "rank_score": 20,
            "experiment": "Measure the text decode call.",
            "target": {"id": "text", "path": "native/src/inkling2.rs", "line_start": 35},
        }
        old["analysis"] = {"hypotheses": [vision, text]}
        archive = store.artifact(db, old, "legacy-report.json", rid)
        store.update(
            db,
            rid,
            research_data_id=archive["id"],
            research_summary={"result_summary": old["result_summary"]},
        )
        run = store.get(db, context["baseline_id"], "runs")
        engine = store.get(db, run["engine_id"], "engines")
        model = store.update(db, run["model_id"], path=str(tmp_path))
        workload = store.get(db, run["workload_id"], "workloads")
        run = store.update(
            db,
            run["id"],
            manifest={**run["manifest"], "engine": engine, "model": model, "workload": workload},
        )
        store.add(
            db,
            "experiments",
            {
                "name": "Unrelated comparison",
                "investigation_id": rid,
                "run_id": run["id"],
                "context": {"proposal_signature": "e" * 64},
                "decision": {"verdict": "inconclusive"},
            },
        )

    report_path = f"/api/v1/investigations/{rid}"
    updated = client.get(report_path + "/summary").json()
    assert updated["hypothesis_signature"] == text["signature"]
    assert updated["archived_proposal_excluded"]
    details = updated["legacy_reanalysis"]
    assert details["available"]
    assert [row["id"] for row in details["comparisons"]] == [old_comparison["id"]]
    assert client.get(path).json()["available"] is False
    assert client.get(path + "/template").status_code == 409
    with store.transaction() as db:
        store.update(db, run["engine_id"], archived_at="2026-12-01T22:00:00Z")
    assert not client.get(report_path + "/summary").json()["legacy_reanalysis"]["available"]
    assert client.post(report_path + "/research/reuse", json={}).status_code == 409
    with store.transaction() as db:
        store.update(db, run["engine_id"], archived_at=None)

    response = client.post(report_path + "/research/reuse", json={})
    assert response.is_success, response.text
    reanalysis = response.json()
    assert reanalysis["reanalyzed_report_id"] == rid
    assert reanalysis["run_id"] == run["id"] and reanalysis["status"] == "analyzing"
    assert reanalysis["research"]["goal"] == old["goal"]
    assert reanalysis["research"]["objective"] == old["objective"]
    assert client.post(report_path + "/research/reuse", json={}).json() == reanalysis
    assert (
        client.get(report_path + "/summary").json()["legacy_reanalysis"]["investigation_id"]
        == reanalysis["id"]
    )
    assert client.get(report_path + "/report?format=json").json() == old
    with store.connection() as db:
        assert store.items(db, "runs") == [run]
        assert [job["kind"] for job in store.items(db, "jobs")] == ["optimization_research"]
