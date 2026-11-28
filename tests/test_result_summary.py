"""Result cards describe measurements and proposed experiments with distinct provenance."""

from copy import deepcopy

from metallab.research_agent import summarize_result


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
