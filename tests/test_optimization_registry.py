import json
import re
from importlib.resources import files

from fastapi.testclient import TestClient

from metallab.api import make_app
from metallab.research_agent import markdown
from metallab.science import connectors
from metallab.science.deep_research import analyze_repository, suggest_hypotheses
from metallab.science.optimization_registry import (
    consult_registry,
    link_registry_trials,
    workspace_experiments,
)
from metallab.science.result_summary import summarize_result
from metallab.store import Store

PREFILL = "METALLAB-Q36-GROUPED-EVAL-20261128"
DECODE = "METALLAB-Q36-MTP-VERIFY-READBACK-20261128"
INKLING = "METALLAB-INK2M-AFFINE8-T1-SG4-20261128"
FAMILY = {"adapter": "mlxl3", "architecture": "qwen3_5_moe"}


def test_bundled_registry_has_portable_auditable_trials():
    data = files("metallab.science").joinpath("optimization_registry.json").read_text(encoding="utf-8")
    assert "/Users/" not in data and "/private/" not in data
    registry = json.loads(data)
    assert registry["schema_version"] == 1
    ids = set()
    for trial in registry["entries"]:
        assert trial["id"] not in ids
        ids.add(trial["id"])
        assert trial["outcome"] in {"validated", "rejected", "inconclusive"}
        assert trial["mechanisms"] and trial["title"] and trial["intervention"] and trial["summary"]
        assert trial["scope"]["adapter"] and trial["scope"]["architecture"]
        assert trial["workload"]["primary_metric"] and trial["workload"]["activation"]
        assert trial["validation"] and trial["target"]["symbol"]
        evidence = trial["evidence"]
        assert re.fullmatch("[0-9a-f]{40}", evidence["base_commit"])
        assert re.fullmatch("[0-9a-f]{40}", evidence["candidate_commit"])
        assert evidence["quality"] and evidence["trials"] and evidence["artifact_sha256"]
        assert all(re.fullmatch("[0-9a-f]{64}", value) for value in evidence["artifact_sha256"].values())
    assert {PREFILL, DECODE, INKLING} <= ids


def test_scope_compares_observed_conditions_and_tolerates_older_measurements():
    assert not consult_registry({"adapter": "fixture", "architecture": "qwen3_5_moe"}, {})["entries"]
    assert not consult_registry({"adapter": "mlxl3", "architecture": "unknown"}, {})["entries"]
    trials = consult_registry(FAMILY, {})["entries"]
    decode = next(t for t in trials if t["id"] == DECODE)
    assert decode["scope_comparison"]["status"] == "incomplete evidence"
    measured = {
        "prompt_tokens": 24,
        "effective_config": {"temperature": 0, "max_tokens": 64, "reuse_prompt_cache": False},
        "raw": {
            "generation_mode": {"mtp_depth": 3},
            "ready": {"mlx_version": "0.32.2", "context_limit": 262144},
        },
    }
    scope = {
        **FAMILY,
        "objective": "decode_tps",
        "chip": "Apple M5",
        "memory_gib": 24,
        "model_fingerprint": decode["scope"]["model_fingerprint"],
        "commit": decode["evidence"]["base_commit"],
    }
    trials = {t["id"]: t for t in consult_registry(scope, measured)["entries"]}
    assert trials[DECODE]["scope_comparison"]["status"] == "recorded conditions match"
    assert trials[DECODE]["outcome"] == "rejected"
    assert trials[PREFILL]["outcome"] == "inconclusive"
    assert trials[PREFILL]["scope_comparison"]["differences"]["reuse_prompt_cache"] == {
        "observed": False,
        "tested": True,
    }
    del measured["effective_config"]["reuse_prompt_cache"]
    observed = consult_registry({**scope, "chip": "Another chip"}, measured)
    decode = next(t for t in observed["entries"] if t["id"] == DECODE)
    assert decode["scope_comparison"]["unverified"] == ["reuse_prompt_cache"]
    assert decode["scope_comparison"]["differences"]["chip"]["observed"] == "Another chip"


def test_inkling_registry_checks_saved_lookup_and_draft_settings():
    family = {"adapter": "mlxl3", "architecture": "inkling2_loop"}
    trial = next(t for t in consult_registry(family, {})["entries"] if t["id"] == INKLING)
    scope = {
        **family,
        "objective": "decode_tps",
        "chip": "Apple M5",
        "memory_gib": 24,
        "model_fingerprint": trial["scope"]["model_fingerprint"],
        "commit": trial["evidence"]["base_commit"],
    }
    effective = {
        "temperature": 0,
        "max_tokens": 64,
        "reuse_prompt_cache": False,
        "lookup": True,
        "dflash2": False,
        "dspark": False,
        "memory_saver": False,
    }
    measurement = {
        "prompt_tokens": 41,
        "effective_config": effective,
        "raw": {
            "generation_mode": {"mtp_depth": 0},
            "ready": {"mlx_version": "0.32.2", "context_limit": 1048576},
        },
    }

    def compare():
        trials = consult_registry(scope, measurement)["entries"]
        return next(t for t in trials if t["id"] == INKLING)["scope_comparison"]

    assert compare()["status"] == "recorded conditions match"
    effective.update(lookup=False, dspark=True)
    assert compare()["differences"] == {
        "lookup": {"observed": False, "tested": True},
        "dspark": {"observed": True, "tested": False},
    }
    effective["dspark"] = False
    del effective["lookup"]
    assert compare() == {
        "status": "incomplete evidence",
        "differences": {},
        "unverified": ["lookup"],
    }


def test_research_surfaces_prior_results_without_creating_an_experiment():
    analysis = analyze_repository(None, None, scope={**FAMILY, "objective": "decode_tps"}, depth="deep")
    registry = analysis["optimization_registry"]
    assert not analysis["hypotheses"]
    row = next(item for item in analysis["inventory"] if item["mechanism"] == "speculation")
    assert DECODE in row["registry_ids"]
    assert row["status"] == "evidence gap" and not row["prior_decisions"]
    target = {"path": "native/src/mtp.rs", "symbol": "Session::advance_sampled"}
    proposal = {"target": target, "status": "review only"}
    link_registry_trials(proposal, registry["entries"])
    assert (
        DECODE in proposal["registry_ids"]
        and "rejected" in proposal["novelty"]
        and proposal["status"] == "review only"
    )
    other = {"target": {**target, "symbol": "different_operation"}}
    link_registry_trials(other, registry["entries"])
    assert "registry_ids" not in other
    card = summarize_result(
        {
            "baseline": {"id": "b", "status": "completed"},
            "analysis": {
                **analysis,
                "hypotheses": [
                    {
                        **proposal,
                        "title": "Trace a different operation",
                        "target": {**target, "id": "t"},
                        "mechanism": "speculation",
                        "experiment": "Inspect the proposed scheduling change.",
                        "baseline_run_id": "b",
                        "validation": "Measure before and after.",
                    }
                ],
            },
        }
    )
    assert any(r["label"].endswith("(rejected)") for r in card["references"])
    document = markdown(
        {
            "analysis": analysis,
            "created_at": "2026-11-28",
            "model": {"name": "test"},
            "objective": "decode_tps",
            "goal": "",
            "engine": {"adapter": "mlxl3"},
            "baseline": {
                "id": None,
                "status": "failed",
                "profile": "unknown",
                "hardware": {},
                "metrics": {},
                "effective_config": {},
            },
            "workload": {"digest": None, "max_tokens": 64},
            "public": {"calls": 0, "sources": []},
            "limitations": [],
        }
    )
    assert "Benchmarked optimization candidates" in document and DECODE in document and PREFILL in document
    assert "−0.39%" in document and "Missing observations" in document


def test_prior_benchmarks_survive_restart_and_surface_without_a_proposal(tmp_path):
    store = Store(tmp_path / "workspace")
    with store.transaction() as db:
        model = store.add(db, "models", {"kind": "mlxl3", "fingerprint": "inkling"})
        duplicate = store.add(db, "models", {"kind": "mlxl3", "fingerprint": "inkling"})
        other = store.add(db, "models", {"kind": "mlxl3", "fingerprint": "another checkpoint"})
        previous = store.add(db, "engines", {"kind": "mlxl3", "commit": "older"})
        current = store.add(db, "engines", {"kind": "mlxl3", "commit": "current"})
        old_run = store.add(db, "runs", {"model_id": duplicate["id"], "engine_id": previous["id"]})
        other_run = store.add(db, "runs", {"model_id": other["id"], "engine_id": previous["id"]})
        trial = {
            "name": "An actual Inkling experiment",
            "status": "completed",
            "decision": {
                "phase": "confirmation",
                "verdict": "regression",
                "quality": "passed",
                "metric": "decode_tps",
                "cases": [{"case": "primary", "objective": {"n": 8, "effect_pct": -9.0}}],
            },
        }
        saved = store.add(db, "experiments", {**trial, "run_id": old_run["id"]})
        store.add(db, "experiments", {**trial, "run_id": other_run["id"]})
        store.add(db, "experiments", {**trial, "run_id": old_run["id"], "status": "queued"})
        store.add(db, "experiments", {**trial, "run_id": old_run["id"], "decision": {"phase": "smoke"}})

    reopened = Store(store.root)
    with reopened.connection() as db:
        history = workspace_experiments(reopened, db, model, current, {})
    scope = {"adapter": "mlxl3", "architecture": "inkling2_loop", "run_id": "new-baseline"}
    analysis = analyze_repository(None, None, scope=scope, history=history)
    card = summarize_result({"analysis": analysis, "baseline": {"status": "failed"}})
    workspace = [item for item in card["prior_benchmarks"] if item["kind"] == "workspace"]
    bundled = [item for item in card["prior_benchmarks"] if item["kind"] == "registry"]
    assert len(workspace) == 1 and workspace[0]["id"] == saved["id"]
    assert workspace[0]["outcome"] == "regression" and "-9.00%" in workspace[0]["summary"]
    assert workspace[0]["condition"] == "Workspace confirmation · different baseline"
    assert any(item["id"] == INKLING and item["outcome"] == "rejected" for item in bundled)
    assert card["proposed"] is None

    measured = {
        "status": "completed",
        "manifest": {
            "engine": {"kind": "mlxl3", "commit": "older", "runtime_digest": "ready"},
            "model": {"fingerprint": "inkling"},
            "hardware": {"chip": "Apple M5", "arch": "arm64", "os_build": "example"},
            "workload": {"prompt": "Private example prompt", "seed": 1, "max_tokens": 16},
            "protocol": "paired-v1",
            "clock": "monotonic",
            "condition": "fresh process",
        },
        "quality": {"token_ids": [1, 2], "stop_reason": "length"},
        "effective_config": {"temperature": 0},
    }
    with reopened.transaction() as db:
        reopened.update(db, old_run["id"], **measured)
        matching = workspace_experiments(reopened, db, model, previous, measured)
        altered = workspace_experiments(
            reopened,
            db,
            model,
            previous,
            {
                **measured,
                "effective_config": {"temperature": 1},
            },
        )
    assert next(row for row in matching if row["id"] == saved["id"])["matched_baseline"]
    assert not next(row for row in altered if row["id"] == saved["id"])["matched_baseline"]


def test_registered_intervention_is_marked_previously_evaluated_with_a_measured_match():
    registered = next(trial for trial in consult_registry(FAMILY, {})["entries"] if trial["id"] == DECODE)
    candidate = {
        "target": registered["target"],
        "experiment": registered["intervention"],
        "status": "review only",
    }
    link_registry_trials(candidate, [registered])
    assert candidate["status"] == "needs prior-result review"

    registered["scope_comparison"]["status"] = "recorded conditions match"
    candidate["status"] = "review only"
    different = {**candidate, "experiment": "Profile a dependency before changing it."}
    link_registry_trials(different, [registered])
    assert different["status"] == "review only"
    link_registry_trials(candidate, [registered])
    assert candidate["status"] == "previously evaluated" and DECODE in candidate["novelty"]


def test_find_optimizations_uses_scope_to_hold_near_repeats_and_guide_reuse():
    rejected = next(trial for trial in consult_registry(FAMILY, {})["entries"] if trial["id"] == DECODE)
    candidate = {
        "target": rejected["target"],
        "experiment": "Try this variant. " + rejected["intervention"],
        "rank_score": 30,
        "status": "review only",
    }
    rephrased = dict(candidate)
    link_registry_trials(rephrased, [rejected])
    assert rephrased["status"] == "needs prior-result review" and rephrased["rank_score"] == 10
    assert DECODE in rephrased["novelty"]

    rejected["scope_comparison"] = {
        "status": "different conditions",
        "differences": {"mtp_depth": {"observed": 1, "tested": 3}},
    }
    link_registry_trials(candidate, [rejected])
    assert candidate["status"] == "review only" and candidate["rank_score"] == 30
    assert "materially changes" in candidate["prior_benchmark_guidance"]

    flash_scope = {"adapter": "mlxl3", "architecture": "qwen4_exp"}
    flash = consult_registry(flash_scope, {})["entries"]
    proposal = {
        "target": {"path": "native/src/qwen4.rs", "symbol": "Qsa::forward"},
        "experiment": "Compare the index arrays before changing the gather.",
        "status": "review only",
    }
    link_registry_trials(proposal, flash)
    assert proposal["status"] == "review only" and proposal["registry_ids"]
    assert "reproduce any earlier gain" in proposal["prior_benchmark_guidance"]
    unrelated = {"target": {**proposal["target"], "symbol": "OtherKernel::forward"}}
    link_registry_trials(unrelated, flash)
    assert "registry_ids" not in unrelated


def test_local_provider_cannot_rename_a_rejected_intervention_and_rank_it_as_new(monkeypatch):
    analysis = analyze_repository(None, None, scope={**FAMILY, "objective": "decode_tps"})
    rejected = next(
        trial for trial in analysis["optimization_registry"]["entries"] if trial["id"] == DECODE
    )
    anchor = {**rejected["target"], "id": "verified-source", "kind": "implementation", "blob": "abc"}
    analysis["inventory"] = [{"mechanism": "speculation", "activation": "active", "anchors": [anchor]}]

    def proposed(_connection, _method, _path, body, _cap):
        request = json.loads(body)
        supplied = json.loads(request["messages"][-1]["content"])
        assert any(x["id"] == DECODE and x["outcome"] == "rejected" for x in supplied["prior_experiments"])
        candidate = {
            "title": "Move asynchronous verifier submission",
            "mechanism": "speculation",
            "target_id": anchor["id"],
            "experiment": "Try a variant. " + rejected["intervention"],
            "validation": "Measure paired decode rates and exact tokens.",
            "falsifier": "A dependency requires the wait.",
            "guardrails": "Preserve all output tokens.",
        }
        return json.dumps({"choices": [{"message": {"content": json.dumps({"hypotheses": [candidate]})}}]})

    monkeypatch.setattr(connectors, "_read", proposed)
    ideas = suggest_hypotheses(analysis, endpoint="http://127.0.0.1:8000", model="local", enabled=True)
    assert ideas[0]["status"] == "needs prior-result review" and DECODE in ideas[0]["novelty"]


def test_legacy_browser_report_can_display_its_persisted_registry(tmp_path):
    app = make_app(tmp_path / "workspace")
    store = app.state.lab.s
    scoped = {"adapter": "mlxl3", "architecture": "inkling2_loop"}
    analysis = analyze_repository(None, None, scope=scoped)
    with store.transaction() as db:
        item = store.add(db, "investigations", {"status": "completed"})
        artifact = store.artifact(db, {"analysis": analysis}, "old-report.json", item["id"])
        store.update(
            db,
            item["id"],
            research_data_id=artifact["id"],
            research_summary={"result_summary": {"headline": "Saved recommendation"}},
        )
    client = TestClient(
        app,
        base_url="http://127.0.0.1:8765",
        headers={"Authorization": "Bearer " + app.state.auth.cli},
    )
    response = client.get(f"/api/v1/investigations/{item['id']}/summary")
    assert response.is_success and response.json()["headline"] == "Saved recommendation"
    assert INKLING in {row["id"] for row in response.json()["prior_benchmarks"]}
