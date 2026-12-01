"""Guided native comparisons use the existing measured schedule and raw evidence store."""

import hashlib
import json

import pytest
from fastapi.testclient import TestClient

from metallab import adapters, guided_comparison, science
from metallab.api import make_app
from metallab.science.snapshots import git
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
        "run_id": run["id"],
        "calls": calls,
        "prompts": [primary, held_out],
        "benchmark": benchmark,
    }


def _start(ready, **options):
    return ready["client"].post(
        ready["route"], json={"candidate_engine_id": ready["candidate"]["id"], **options}
    )


@pytest.mark.parametrize("power", ["AC Power", "Battery Power"])
def test_guided_native_job_alternates_and_keeps_verifiable_evidence(ready, monkeypatch, power):
    monkeypatch.setattr(guided_comparison, "read_system", lambda *args: f"Now drawing from '{power}'")
    client, route, candidate = ready["client"], ready["route"], ready["candidate"]
    initial = client.get(route).json()
    assert initial["available"] and initial["reference"]["id"] == ready["control"]["id"]
    assert [item["id"] for item in initial["candidates"]] == [candidate["id"]]
    builds = {item["id"]: item for item in initial["builds"]}
    assert builds[candidate["id"]]["compatible"]
    rejected = builds[ready["invalid"]["id"]]
    assert not rejected["compatible"] and rejected["reasons"] == [
        "The Git dependency lock differs from the reference."
    ]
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


@pytest.mark.parametrize("outcome", ["passed", "failed", "unverified"])
def test_quick_check_reports_candidate_readiness_without_a_performance_verdict(ready, monkeypatch, outcome):
    client, route = ready["client"], ready["route"]

    def benchmark(engine, *args, **kwargs):
        sample = ready["benchmark"](engine, *args, **kwargs)
        if engine["id"] == ready["candidate"]["id"]:
            if outcome == "failed":
                sample["quality"]["token_hash"] = "2" * 16
            elif outcome == "unverified":
                sample["quality"]["token_hash"] = None
        return sample

    monkeypatch.setattr(adapters, "benchmark", benchmark)
    launched = _start(ready, mode="check")
    assert launched.is_success
    job = launched.json()["job"]
    assert job["mode"] == "check" and job["progress"]["total"] == 4
    parallel = _start(ready, mode="confirmation")
    assert parallel.status_code == 409 and parallel.json()["error"]["code"] == "comparison_active"
    assert ready["app"].state.worker.step()
    result = client.get(route).json()
    assert result["comparison"] is None
    assert result["job"]["state"] == "completed" and result["job"]["progress"]["completed"] == 4
    check = result["check"]
    assert check["state"] == outcome
    assert check["candidate"]["id"] == ready["candidate"]["id"]
    assert len(ready["calls"]) == 4
    captured = client.get(f"/api/v1/artifacts/{check['raw_artifact_id']}").json()
    assert captured["mode"] == "check" and captured["decision"] is None
    assert len(captured["pairs"]) == 2 and len(captured["samples"]) == 4
    full = _start(ready, mode="confirmation").json()
    assert full["job"]["progress"]["total"] == 16 and full["check"]["state"] == outcome


def test_guided_estimates_reload_counts_from_saved_baseline_wall_time(ready):
    store = ready["app"].state.lab.s
    with store.transaction() as db:
        store.add(
            db,
            "jobs",
            {
                "kind": "baseline",
                "target_id": ready["run_id"],
                "status": "completed",
                "elapsed_seconds": 18.5,
            },
        )
    estimate = ready["client"].get(ready["route"]).json()["estimate"]
    assert estimate["check"] == {"loads": 4, "seconds": 74}
    assert estimate["full"] == {"loads": 36, "seconds": 666}
    assert "elapsed time" in estimate["based_on"]


def test_guided_source_diff_uses_owned_pinned_trees_and_exact_proposal_path(ready, tmp_path):
    store = ready["app"].state.lab.s
    checkout = tmp_path / "source"
    checkout.mkdir()
    git(checkout, "init", "--quiet")
    qwen, vision = checkout / "qwen35.rs", checkout / "inkling2_vision.rs"
    qwen.write_text("fn qwen() {}\n")
    vision.write_text("fn vision() {}\n")

    def commit():
        git(checkout, "add", ".")
        git(
            checkout,
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.test",
            "commit",
            "-qm",
            "Fixture",
        )
        snap = science.snapshot(checkout, "HEAD", store.root / "sources")
        return {"commit": snap["commit"], "snapshot": snap}

    baseline = commit()
    qwen.write_text("fn qwen() { observe(); }\n")
    candidate = commit()
    vision.write_text("fn vision() { dirty_only(); }\n")
    changes = guided_comparison._source_changes(store, baseline, candidate, "inkling2_vision.rs")
    assert changes == {
        "paths": ["qwen35.rs"],
        "total": 1,
        "proposal_path": "inkling2_vision.rs",
        "touches_proposal": False,
    }
    assert guided_comparison._source_changes(store, baseline, candidate, "qwen35.rs")["touches_proposal"]
    assert (
        guided_comparison._source_changes(store, baseline, {**candidate, "commit": "f" * 40}, None) is None
    )


@pytest.mark.parametrize("reported_depth_offset", [0, 1])
def test_guided_same_build_changes_one_observed_setting(ready, monkeypatch, reported_depth_offset):
    store = ready["app"].state.lab.s
    with store.transaction() as db:
        run = store.get(db, ready["run_id"], "runs")
        profile = {**run["runtime_profile"], "settings": {"mtp": True, "mtp_depth": 3}, "tuning_key": "old"}
        effective = run["effective_config"]
        draft = effective["runtime_profile"]["draft_fingerprint"]
        capture = store.artifact(
            db,
            {"raw": {"generation_mode": {"mtp_active": True, "mtp_depth": 3}}},
            "baseline.json",
            run["id"],
        )
        store.update(db, run["id"], runtime_profile=profile, samples=[{"artifact_id": capture["id"]}])

    def benchmark(engine, _model, _workload, config, *, runtime_profile, **kwargs):
        depth = runtime_profile["settings"]["mtp_depth"]
        assert engine["id"] == ready["control"]["id"] and not config and kwargs["timeout"] <= 300
        assert runtime_profile["saved"] == "settings" and runtime_profile["settings"]["mtp"] is True
        assert runtime_profile["tuning_key"] == ("old" if depth == 3 else None)
        return {
            "metrics": {
                "decode_tps": 112 if depth == 2 else 100,
                "ttft_ms": 100,
                "peak_memory_bytes": 4096,
            },
            "effective_config": {
                **effective,
                "mtp_depth": depth,
                "runtime_profile": {"settings": {"mtp_depth": depth}, "draft_fingerprint": draft},
            },
            "quality": {"token_hash": "1" * 16, "generated_tokens": 8, "stop_reason": "length"},
            "prompt_tokens": 3,
            "raw": {
                "generation_mode": {
                    "mtp_active": True,
                    "mtp_depth": depth + reported_depth_offset if depth == 2 else depth,
                }
            },
        }

    monkeypatch.setattr(adapters, "benchmark", benchmark)
    client, route = ready["client"], ready["route"]
    assert client.get(route).json()["settings"] == {"key": "mtp_depth", "current": 3, "values": [1, 2]}
    attempt = {"setting": {"key": "mtp_depth", "value": 2}, "mode": "check"}
    assert (
        client.post(route, json={**attempt, "candidate_engine_id": ready["candidate"]["id"]}).status_code
        == 422
    )
    assert client.post(route, json={"setting": {"key": "mtp_depth", "value": 3}}).status_code == 409
    started = client.post(route, json=attempt)
    assert started.is_success and started.json()["job"]["setting"] == attempt["setting"]
    assert ready["app"].state.worker.step()
    status = client.get(route).json()
    if reported_depth_offset:
        assert status["job"]["state"] == "failed" and "expected depth" in status["job"]["error"]
        assert status["check"] is None and status["job"]["raw_artifact_id"]
    else:
        assert status["check"]["state"] == "passed" and status["check"]["setting"] == attempt["setting"]
    assert client.get(route).json()["settings"]["current"] == 3


@pytest.mark.parametrize("observed", [True, False, None])
def test_guided_disables_mtp_only_with_verified_per_request_modes(ready, monkeypatch, observed):
    store = ready["app"].state.lab.s
    with store.transaction() as db:
        run = store.get(db, ready["run_id"], "runs")
        settings = {"mtp": True, "mtp_depth": 3, "memory_saver": True}
        draft = {"kind": "mtp", "fingerprint": digest("draft")}
        profile = {"settings": settings, "draft": draft, "context_length": 4096, "tuning_key": "old"}
        effective = {
            "context_length": 4096,
            **settings,
            "runtime_profile": {
                "settings": settings,
                "draft_fingerprint": draft["fingerprint"],
            },
        }
        capture = store.artifact(
            db,
            {
                "raw": {
                    "generation_mode": {
                        "mtp_requested": observed is not None,
                        "mtp_active": True,
                        "mtp_depth": 3,
                    }
                }
            },
            "baseline.json",
            run["id"],
        )
        store.update(
            db,
            run["id"],
            runtime_profile=profile,
            effective_config=effective,
            samples=[{"artifact_id": capture["id"]}],
        )

    def benchmark(engine, _model, _workload, config, *, runtime_profile, **kwargs):
        configured = runtime_profile["settings"]
        mtp = configured["mtp"]
        assert engine["id"] == ready["control"]["id"] and not config and kwargs["timeout"] <= 300
        assert configured["memory_saver"] is True and configured["mtp_depth"] == 3
        assert runtime_profile["draft"] == (draft if mtp else None)
        assert runtime_profile["tuning_key"] == ("old" if mtp else None)
        reported_active = mtp or observed is False
        return {
            "metrics": {"decode_tps": 112 if mtp else 100, "ttft_ms": 100, "peak_memory_bytes": 4096},
            "effective_config": {
                **effective,
                "mtp": mtp,
                "runtime_profile": {
                    "settings": configured,
                    "draft_fingerprint": draft["fingerprint"] if mtp else None,
                },
            },
            "quality": {"token_hash": "1" * 16, "generated_tokens": 8, "stop_reason": "length"},
            "prompt_tokens": 3,
            "raw": {
                "generation_mode": {
                    "mtp_requested": mtp,
                    "mtp_active": reported_active,
                    "mtp_depth": 3 if reported_active else 0,
                },
            },
        }

    monkeypatch.setattr(adapters, "benchmark", benchmark)
    client, route = ready["client"], ready["route"]
    assert client.get(route).json()["settings"].get("can_disable_mtp", False) is (observed is not None)
    for spoofed in (0, True, "false"):
        assert client.post(route, json={"setting": {"key": "mtp", "value": spoofed}}).status_code == 422
    attempt = {"setting": {"key": "mtp", "value": False}, "mode": "check"}
    started = client.post(route, json=attempt)
    if observed is None:
        assert started.status_code == 409
        return
    assert started.is_success and started.json()["job"]["proposal_link"]["state"] == "settings_only"
    assert ready["app"].state.worker.step()
    status = client.get(route).json()
    if observed:
        assert status["check"]["state"] == "passed" and status["check"]["setting"] == attempt["setting"]
        evidence = client.get("/api/v1/artifacts/" + status["check"]["raw_artifact_id"]).json()
        assert evidence["proposal_link"]["state"] == "settings_only"
    else:
        assert status["job"]["state"] == "failed" and "record MTP disabled" in status["job"]["error"]
        assert status["check"] is None


def test_guided_keeps_readiness_when_a_build_is_archived(ready):
    client, route = ready["client"], ready["route"]
    started = _start(ready, mode="check")
    assert started.is_success and ready["app"].state.worker.step()
    store = ready["app"].state.lab.s
    with store.transaction() as db:
        store.update(db, ready["candidate"]["id"], archived_at="2026-12-01T22:00:00Z")
    state = client.get(route).json()
    assert state["candidates"] == []
    assert ready["candidate"]["id"] not in [build["id"] for build in state["builds"]]
    assert state["check"]["state"] == "passed"
    assert _start(ready, mode="check").status_code == 409
