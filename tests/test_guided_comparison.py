"""Guided native comparisons use the existing measured schedule and raw evidence store."""

import hashlib
import json

import pytest
from fastapi.testclient import TestClient

from metallab import adapters, guided_comparison
from metallab.api import make_app
from metallab.store import digest


@pytest.fixture
def ready(tmp_path, monkeypatch):
    app = make_app(tmp_path / "workspace")
    client = TestClient(
        app,
        base_url="http://127.0.0.1:8765",
        headers={"Authorization": "Bearer " + app.state.auth.cli},
    )
    store = app.state.lab.s
    profile = {"saved": "settings"}
    settings = {
        "context_length": 4096,
        "temperature": 0,
        "mtp_depth": 3,
        "runtime_profile": {
            "settings": {"mtp_depth": 3},
            "draft_fingerprint": digest("draft"),
            "verified_tuning": True,
        },
    }
    primary, held_out = "First private prompt", "Second private prompt"
    hardware = {"native_arm64": True, "arch": "arm64", "chip": "Apple M5", "memory_bytes": 32000000000}
    monkeypatch.setattr(adapters, "hardware_profile", lambda: hardware)
    monkeypatch.setattr(guided_comparison, "read_system", lambda *args: "Now drawing from 'AC Power'")

    def engine(db, name, revision, lock="shared lock"):
        runtime = tmp_path / name
        runtime.touch()
        return store.add(
            db,
            "engines",
            {
                "name": name,
                "kind": "mlxl3",
                "commit": revision * 40,
                "runtime_digest": digest(name),
                "runtime": str(runtime),
                "runtime_files": {str(runtime): {}},
                "runtime_info": {"bridge_protocol": 1},
                "adapter_version": 1,
                "dependency_digest": lock,
                "snapshot": {"id": "source"},
            },
        )

    with store.transaction() as db:
        control = engine(db, "Control", "a")
        candidate = engine(db, "Candidate", "b")
        wrong = engine(db, "Unmatched dependencies", "c", "different lock")
        model = store.add(db, "models", {"kind": "mlxl3", "fingerprint": digest("model")})
        work = store.add(
            db,
            "workloads",
            {"prompt": primary, "held_out_prompt": held_out, "seed": 123, "max_tokens": 8},
        )
        run = store.add(
            db,
            "runs",
            {
                "engine_id": control["id"],
                "model_id": model["id"],
                "workload_id": work["id"],
                "status": "completed",
                "fixture": False,
                "runtime_profile": profile,
                "effective_config": settings,
                "manifest": {"hardware": hardware},
            },
        )
        investigation = store.add(db, "investigations", {"status": "completed", "run_id": run["id"]})
        artifact = store.artifact(
            db,
            {
                "baseline": {"id": run["id"]},
                "model": {"fingerprint": model["fingerprint"]},
                "engine": {"commit": control["commit"]},
                "workload": {"digest": digest([primary, 123, 8])},
                "objective": "decode_tps",
                "result_summary": {"hypothesis_signature": digest("proposal"), "headline": "Proposal"},
            },
            "research.json",
            investigation["id"],
        )
        store.update(db, investigation["id"], research_data_id=artifact["id"])

    calls = []

    def benchmark(engine, checkpoint, workload, config, *, runtime_profile, **kwargs):
        assert checkpoint["id"] == model["id"] and config == {}
        assert runtime_profile == profile
        assert workload["max_tokens"] == 8 and workload["seed"] == 123
        assert kwargs["timeout"] <= 300
        calls.append((workload["prompt"], engine["name"]))
        return {
            "metrics": {
                "decode_tps": 112 if engine == candidate else 100,
                "ttft_ms": 100,
                "peak_memory_bytes": 4096,
            },
            "effective_config": settings,
            "quality": {"token_hash": "1" * 16, "generated_tokens": 8, "stop_reason": "length"},
            "prompt_tokens": 3,
            "raw": {"test_capture": len(calls)},
        }

    monkeypatch.setattr(adapters, "benchmark", benchmark)

    return {
        "app": app,
        "client": client,
        "route": f"/api/v1/investigations/{investigation['id']}/verification/guided",
        "candidate": candidate,
        "control": control,
        "invalid": wrong,
        "calls": calls,
        "prompts": [primary, held_out],
        "benchmark": benchmark,
    }


def _start(ready):
    return ready["client"].post(ready["route"], json={"candidate_engine_id": ready["candidate"]["id"]})


@pytest.mark.parametrize("power", ["AC Power", "Battery Power"])
def test_guided_native_job_alternates_and_keeps_verifiable_evidence(ready, monkeypatch, power):
    monkeypatch.setattr(guided_comparison, "read_system", lambda *args: f"Now drawing from '{power}'")
    client, route, candidate = ready["client"], ready["route"], ready["candidate"]
    initial = client.get(route).json()
    assert initial["available"] and initial["reference"]["id"] == ready["control"]["id"]
    assert [item["id"] for item in initial["candidates"]] == [candidate["id"]]
    invalid = client.post(route, json={"candidate_engine_id": ready["invalid"]["id"]})
    assert invalid.status_code == 409 and invalid.json()["error"]["code"] == "incompatible_candidate"
    assert client.post(route, json={"candidate_engine_id": "/tmp/run-unknown"}).status_code == 422

    started = _start(ready).json()
    assert started["job"]["state"] == "queued" and started["job"]["progress"]["total"] == 16
    assert _start(ready).json()["job"]["id"] == started["job"]["id"]
    assert ready["app"].state.worker.step()

    result = client.get(route).json()
    assert result["job"]["state"] == "completed" and result["job"]["progress"]["completed"] == 16
    comparison = result["comparison"]
    assert comparison["comparison_conditions"]["power"] == power
    assert comparison["decision"]["verdict"] == "validated improvement"
    assert comparison["decision"]["quality"] == "passed"
    assert comparison["sample_provenance"] == {"hashes_reported": 36, "hashes_verified": 36}
    artifact = client.get(f"/api/v1/artifacts/{comparison['raw_artifact_id']}")
    assert all(prompt not in artifact.text for prompt in ready["prompts"])
    captures = artifact.json()
    assert captures["conditions"]["power"] == power
    assert len(captures["samples"]) == 36 and len(captures["pairs"]) == 16
    assert all(sample["power_verified"] for sample in captures["samples"])
    assert all(
        hashlib.sha256(sample["raw_capture"].encode()).hexdigest() == sample["sha256"]
        for sample in captures["samples"]
    )
    assert {"primary", "held-out"} == {pair["case"] for pair in captures["pairs"]}
    alternation = ["Control", "Candidate", "Candidate", "Control"] * 4
    expected_order = ["Control", "Candidate", *alternation]
    assert ready["calls"] == [
        (prompt, variant) for prompt in ready["prompts"] for variant in expected_order
    ]


def test_guided_native_job_rejects_token_mismatch(ready, monkeypatch):
    def divergent(engine, *args, **kwargs):
        sample = ready["benchmark"](engine, *args, **kwargs)
        if engine["id"] == ready["candidate"]["id"]:
            sample["quality"]["token_hash"] = "2" * 16
        return sample

    monkeypatch.setattr(adapters, "benchmark", divergent)
    assert _start(ready).is_success and ready["app"].state.worker.step()
    decision = ready["client"].get(ready["route"]).json()["comparison"]["decision"]
    assert decision["verdict"] == "validation failed" and decision["quality"] == "failed"


def test_guided_native_job_preserves_partial_samples_if_power_changes(ready, monkeypatch):
    monkeypatch.setattr(
        guided_comparison,
        "read_system",
        lambda *args: (
            "Now drawing from 'Battery Power'" if ready["calls"] else "Now drawing from 'AC Power'"
        ),
    )
    assert _start(ready).is_success and ready["app"].state.worker.step()
    response = ready["client"].get(ready["route"]).json()
    job = response["job"]
    assert job["state"] == "failed" and "changed from AC Power to Battery Power" in job["error"]
    assert response["comparison"] is None and len(ready["calls"]) == 1
    raw = ready["client"].get(f"/api/v1/artifacts/{job['raw_artifact_id']}")
    samples = raw.json()["samples"]
    assert len(samples) == 1 and not samples[0]["power_verified"]


def test_guided_native_job_stops_when_power_cannot_be_observed(ready, monkeypatch):
    monkeypatch.setattr(guided_comparison, "read_system", lambda *args: None)
    assert _start(ready).is_success and ready["app"].state.worker.step()
    job = ready["client"].get(ready["route"]).json()["job"]
    assert job["state"] == "failed" and "could not verify" in job["error"]
    assert ready["calls"] == []


@pytest.mark.parametrize("depth", [3, 2])
def test_guided_native_job_distinguishes_calibration_provenance_from_settings(ready, monkeypatch, depth):
    def candidate_profile(engine, *args, **kwargs):
        sample = ready["benchmark"](engine, *args, **kwargs)
        if engine["id"] == ready["candidate"]["id"]:
            effective = sample["effective_config"]
            sample["effective_config"] = {
                **effective,
                "runtime_profile": {
                    **effective["runtime_profile"],
                    "settings": {"mtp_depth": depth},
                    "verified_tuning": False,
                },
            }
        return sample

    monkeypatch.setattr(adapters, "benchmark", candidate_profile)
    assert _start(ready).is_success and ready["app"].state.worker.step()
    outcome = ready["client"].get(ready["route"]).json()
    job = outcome["job"]
    if depth == 3:
        assert job["state"] == "completed" and outcome["comparison"]["decision"]["quality"] == "passed"
    else:
        assert job["state"] == "failed" and "effective settings" in job["error"]
        assert outcome["comparison"] is None

    samples = ready["client"].get(f"/api/v1/artifacts/{job['raw_artifact_id']}").json()["samples"]
    assert {
        json.loads(sample["raw_capture"])["effective_config"]["runtime_profile"]["verified_tuning"]
        for sample in samples
    } == {True, False}


def test_guided_native_job_can_stop_and_retry(ready, monkeypatch):
    client, route = ready["client"], ready["route"]
    started = _start(ready).json()["job"]

    def cancel_after_capture(*args, **kwargs):
        sample = ready["benchmark"](*args, **kwargs)
        assert client.post(f"/api/v1/jobs/{started['id']}/cancel", json={}).is_success
        return sample

    monkeypatch.setattr(adapters, "benchmark", cancel_after_capture)
    assert ready["app"].state.worker.step()
    stopped = client.get(route).json()
    assert stopped["job"]["state"] == "cancelled" and stopped["job"]["raw_artifact_id"]
    assert stopped["comparison"] is None

    restarted = _start(ready).json()["job"]
    assert restarted["id"] != started["id"] and restarted["state"] == "queued"
