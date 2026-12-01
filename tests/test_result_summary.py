"""Result cards describe measurements and proposed experiments with distinct provenance."""

from copy import deepcopy

from metallab.research_agent import summarize_result
from metallab.science.optimization_registry import consult_registry
from metallab.science.result_summary import report_selection


def report():
    candidate = {
        "title": "Test the placement of a device evaluation in verify_tokens_exact",
        "provenance": "Pinned function body, exact operation and scoped baseline",
        "status": "review only",
        "baseline_run_id": "base",
        "signature": "selected",
        "rank_score": 19,
        "phase": "decode",
        "mechanism": "speculation",
        "experiment": "Compare the evaluation boundary.",
        "target": {"id": "site", "path": "native/verify.rs", "line_start": 27},
    }
    return {
        "objective": "decode_tps",
        "status": "partial",
        "baseline": {
            "id": "base",
            "status": "completed",
            "metrics": {"decode_tps": 82.769},
            "artifacts": ["raw"],
        },
        "analysis": {
            "diagnosis": {"generated_tokens": 64},
            "inventory": [
                {
                    "mechanism": "speculation",
                    "observations": [
                        {"id": "setting", "status": "configured", "value": True},
                        {
                            "id": "counter",
                            "run_id": "base",
                            "artifact_sha256": "raw",
                            "source_field": "stats.mtp_acceptance",
                            "status": "observed",
                            "value": {"accepted": 45, "proposed": 46, "blocks": 18},
                        },
                    ],
                }
            ],
            "hypotheses": [
                {**candidate, "status": "outside measured path", "rank_score": 999},
                {**candidate, "status": "previously evaluated", "rank_score": 1000},
                {**candidate, "signature": "lower", "rank_score": 3},
                candidate,
            ],
        },
    }


def test_summary_selects_eligible_ranked_proposal_and_keeps_baseline_evidence_separate():
    doc = report()
    previous = deepcopy(doc)
    summary = summarize_result(doc)
    assert doc == previous
    assert summary["headline"] == "Test requesting GPU results only when needed"
    assert summary["hypothesis_signature"] == "selected"
    assert summary["evidence_ids"] == ["counter", "site"]
    assert summary["observed"] == [
        "The baseline generation rate was 82.8 tokens per second.",
        "The run generated 64 tokens.",
        "The verifier accepted 45 of 46 draft tokens across 18 groups.",
    ]
    assert "If the next step" in summary["proposed"]
    assert "native/verify.rs:27" in summary["why"]
    assert "peak memory" in summary["how_to_test"] and "output tokens match" in summary["how_to_test"]


def test_summary_filters_foreign_evidence_and_preserves_incomplete_measurements():
    doc = report()
    doc["analysis"]["inventory"][0]["observations"][1]["artifact_sha256"] = "other"
    summary = summarize_result(doc)
    assert summary["evidence_ids"] == ["site"]
    assert "still needs measuring" in summary["why"]
    assert not any("verifier" in t for t in summary["observed"])
    doc["baseline"]["status"] = "cancelled"
    doc["engine"] = {"adapter": "fixture"}
    summary = summarize_result(doc)
    assert "simulated incomplete run" in summary["observed"][0]
    assert not summary["proposed"] and not summary["how_to_test"] and not summary["evidence_ids"]


def test_summary_handles_early_and_legacy_reports_and_keeps_provider_proposal_intact():
    assert summarize_result({})["proposed"] is None
    doc = report()
    doc["analysis"]["hypotheses"] = []
    partial = summarize_result(doc)
    assert partial["observed"] and partial["headline"] == "No experiment selected"
    other = report()["analysis"]["hypotheses"][-1]
    other.update(
        provenance="local provider",
        title="Alternate submission schedule",
        experiment="Try batching independent submissions.",
        validation="Count submission boundaries.",
    )
    doc["analysis"]["hypotheses"] = [other]
    proposal = summarize_result(doc)
    assert proposal["proposed"] == other["experiment"]
    assert other["validation"] in proposal["how_to_test"]
    other["baseline_run_id"] = "other"
    assert summarize_result(doc)["proposed"] is None


def test_experiment_brief_uses_pinned_scope_and_real_baseline_metrics():
    doc = report()
    doc["model"] = {"name": "Inkling", "path": "/Users/test/private-model"}
    doc["engine"] = {"adapter": "mlxl3", "commit": "a" * 40}
    doc["workload"] = {"max_tokens": 64, "prompt": "Private prompt data"}
    doc["baseline"]["metrics"].update(peak_memory_bytes=2**30, ttft_ms=float("nan"))

    summary = summarize_result(doc)
    assert summary["baseline_metrics"] == [
        {"label": "Decode throughput", "value": 82.769, "unit": "tok/s"},
        {"label": "Peak allocator memory", "value": 1024.0, "unit": "MiB"},
    ]
    brief = summary["experiment_brief"]
    for detail in ("Inkling", "a" * 40, "native/verify.rs:27", "82.77 tok/s", "partial investigation"):
        assert detail in brief
    assert "Compare the evaluation boundary." in brief and "output tokens match" in brief
    assert "Private prompt data" not in brief and "/Users/test" not in brief

    doc["analysis"]["hypotheses"][-1]["target"]["path"] = "/tmp/private-source.rs"
    assert "/tmp/private-source.rs" not in summarize_result(doc)["experiment_brief"]
    doc["baseline"]["status"] = "failed"
    failed = summarize_result(doc)
    assert failed["baseline_metrics"] == [] and failed["experiment_brief"] is None


def test_report_distinguishes_phase_timings_from_operation_attribution():
    doc = report()
    doc["engine"] = {"adapter": "mlxl3"}
    doc["baseline"]["hardware"] = {"cpu_sampler": True, "power_source": ["Now drawing from 'AC Power'"]}
    doc["analysis"]["inventory"][0]["observations"] = []
    assert summarize_result(doc)["proposal_evidence"] == {
        "measurement": "Generation measured",
        "attribution": "Operation and cost to verify",
        "profile_available": True,
    }


def test_old_text_report_reselects_an_eligible_target_and_requests_activation_capture():
    doc = report()
    doc.update(
        version=1,
        engine={"adapter": "mlxl3"},
        workload={"digest": "saved-text-workload"},
    )
    saved_target = doc["analysis"]["hypotheses"][-1]
    saved_target["target"] = {
        "id": "image-site",
        "path": "native/src/inkling2_vision.rs",
        "line_start": 512,
    }
    saved_target["rank_score"] = 102
    doc["result_summary"] = {"hypothesis_signature": "selected", "headline": "Measure the vision encoder"}
    doc["analysis"]["inventory"][0]["observations"] = []

    result = report_selection(doc)
    assert result["hypothesis_signature"] == "lower"
    assert result["archived_proposal_excluded"] is True
    assert "image-encoder target was removed" in result["workload_notice"]
    assert "vision.rs" not in result["experiment_brief"]
    capture = result["capture_plan"]
    assert capture["title"] == "Confirm the proposed operation runs"
    assert "native/verify.rs:27" in capture["instruction"]
    assert "invocation count" in capture["instruction"] and "zero calls" in capture["instruction"]
    assert doc["result_summary"]["hypothesis_signature"] == "selected"


def test_unrelated_speculation_counter_does_not_promote_a_different_verifier():
    doc = report()
    rows = doc["analysis"]["hypotheses"]
    rows[-1]["target"] = {"id": "inactive", "path": "native/src/dflash.rs", "line_start": 3}
    rows[-1]["rank_score"] = 60
    rows[-2]["target"] = {"id": "mtp-site", "path": "native/src/mtp.rs", "line_start": 15}
    rows[-2]["rank_score"] = 1
    result = summarize_result(doc)
    assert result["hypothesis_signature"] == "lower"
    assert "Mechanism observed" in result["proposal_evidence"]["attribution"]


def test_allocator_capture_instructions_keep_settings_and_other_counters_separate():
    doc = report()
    doc["engine"] = {"adapter": "mlxl3"}
    doc["baseline"]["hardware"] = {"cpu_sampler": True}
    picked = doc["analysis"]["hypotheses"][-1]
    picked["mechanism"] = "allocator"
    picked["target"] = {
        "id": "cache-site",
        "path": "native/src/generate.rs",
        "line_start": 81,
        "symbol": "clear_cache",
    }
    doc["analysis"]["inventory"] = [
        {
            "mechanism": "allocator",
            "observations": [
                {"id": "cache-limit", "status": "configured", "value": 256},
                {
                    "id": "tokens-reused",
                    "source_field": "stats.cached_prompt_tokens",
                    "status": "observed",
                    "run_id": "base",
                    "artifact_sha256": "raw",
                    "value": 32,
                },
            ],
        }
    ]
    summary = summarize_result(doc)
    capture = summary["capture_plan"]
    assert capture["operation"] == "clear_cache"
    assert "did not record" in capture["finding"]
    assert "native/src/generate.rs:81" in capture["instruction"]
    assert "first output token to completion" in capture["instruction"]
    assert "caller, call count, total wall time" in capture["instruction"]
    assert capture["instruction"] in summary["experiment_brief"]
    assert summary["baseline_id"] == "base"


def test_bundled_benchmarks_preserve_opposing_medians_and_pair_effect():
    doc = report()
    doc["engine"] = {"adapter": "mlxl3"}
    doc["baseline"]["hardware"] = {"power_source": ["Now drawing from 'AC Power'"]}
    doc["analysis"]["optimization_registry"] = consult_registry(
        {"adapter": "mlxl3", "architecture": "inkling2_loop", "commit": "other"}, {"prompt_tokens": 30}
    )
    history = summarize_result(doc)["prior_benchmarks"]
    pack = next(trial for trial in history if "QRG-PACK" in trial["id"])
    assert pack["outcome"] == "inconclusive"
    assert pack["metric"] == "Decode throughput" and pack["unit"] == "tok/s"
    assert [row["label"] for row in pack["conditions"][:2]] == ["Prompt tokens", "Model loading"]
    assert {row["label"] for row in pack["conditions"]} >= {"Engine revision", "Power"}
    row = pack["measurements"][0]
    assert row["control_tps"] == 28.44 and row["candidate_tps"] == 28.50
    assert row["median_paired_change_pct"] == -1.17
