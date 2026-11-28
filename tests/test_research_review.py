from copy import deepcopy

from metallab.science.research_review import repeatability, review_literature
from metallab.science.result_summary import summarize_result


def test_repeatability_matches_inputs_settings_and_output_before_reusing_baselines():
    first = {
        "id": "current",
        "status": "completed",
        "metrics": {"decode_tps": 82.0},
        "manifest": {
            "engine": {"kind": "mlxl3", "runtime_digest": "runtime", "commit": "commit"},
            "model": {"fingerprint": "model"},
            "hardware": {"chip": "Apple M5", "arch": "arm64", "os_build": "25A"},
            "workload": {"id": "workload", "prompt": "Example", "seed": 7, "max_tokens": 2},
            "protocol": "paired-v1",
            "clock": "monotonic",
            "condition": "fresh process",
        },
        "effective_config": {"mtp_depth": 3},
        "quality": {"token_ids": [1, 2], "generated_tokens": 2, "stop_reason": "length"},
        "samples": [{"artifact_sha256": "raw-current"}],
    }

    def prior(identifier, value):
        row = deepcopy(first)
        row.update(id=identifier, samples=[{"artifact_sha256": f"raw-{identifier}"}])
        row["manifest"]["workload"]["id"] = "different-record-same-workload"
        row["metrics"]["decode_tps"] = value
        return row

    matched = [prior("second", 80.0), prior("third", 87.0)]
    wrong_prompt = prior("different-prompt", 999.0)
    wrong_prompt["manifest"]["workload"]["prompt"] = "Another prompt"
    wrong_hardware = prior("different-hardware", 999.0)
    wrong_hardware["manifest"]["hardware"]["os_build"] = "26B"
    wrong_runtime = prior("different-runtime", 999.0)
    wrong_runtime["manifest"]["engine"]["runtime_digest"] = "recompiled"
    wrong_output = prior("different-output", 999.0)
    wrong_output["quality"]["token_ids"] = [1, 3]
    multiple_samples = prior("profile", 999.0)
    multiple_samples["samples"].append({"artifact_sha256": "other"})
    duplicate = prior("duplicate", 999.0)
    duplicate["samples"] = first["samples"]
    result = repeatability(
        first,
        [*matched, wrong_prompt, wrong_hardware, wrong_runtime, wrong_output, multiple_samples, duplicate],
        "decode_tps",
    )
    assert (result["minimum"], result["median"], result["maximum"]) == (80.0, 82.0, 87.0)
    assert [row["run_id"] for row in result["runs"]] == ["current", "second", "third"]
    assert repeatability({**first, "status": "failed"}, matched, "decode_tps") is None

    def with_native_hash(row, token_hash):
        return {**row, "quality": {**row["quality"], "token_ids": None, "token_hash": token_hash}}

    current_native = with_native_hash(first, "a" * 16)
    same_native = with_native_hash(matched[0], "a" * 16)
    other_native = with_native_hash(matched[1], "b" * 16)
    result = repeatability(current_native, [same_native, other_native], "decode_tps")
    assert [row["run_id"] for row in result["runs"]] == ["current", "second"]
    assert repeatability(current_native, [other_native], "decode_tps") is None


def test_literature_relevance_and_display_are_anchored_to_the_selected_operation():
    target = {"id": "eval", "path": "native/src/qwen35.rs", "line_start": 112}
    alternate = {"id": "scalar", "path": "native/src/qwen35.rs", "line_start": 130}
    paths = {"selected_target_id": "eval", "paths": [{"target": target}, {"target": alternate}]}
    hypothesis = {
        "status": "review only",
        "rank_score": 12,
        "baseline_run_id": "baseline",
        "mechanism": "speculation",
        "target": target,
        "experiment": "Measure queued device work.",
        "research_design": {"operation": "dispatch or evaluation", "path_comparison": paths},
    }

    def source(identifier, title, hardware=(), publisher="arXiv"):
        return {
            "id": identifier,
            "title": title,
            "publisher": publisher,
            "mechanism": "speculation",
            "url": "https://example.org/" + identifier,
            "transfer": {"hardware_mentioned": list(hardware), "comparison_dimensions": ["throughput"]},
        }

    sources = [
        source("background", "Speculative decoding with draft models"),
        source("nvidia", "Speculative decoding and kernel launch costs", ["NVIDIA GPU"]),
        source("mlx", "Lazy evaluation in MLX", publisher="ml-explore/mlx"),
        source(
            "relaxed", "Relaxed speculative decoding and kernel launch costs", ["Apple Silicon / Metal"]
        ),
        {**source("unrelated", "Lazy evaluation on Apple Silicon"), "mechanism": "prefill"},
    ]
    analysis = review_literature(
        {
            "hypotheses": [hypothesis],
            "inventory": [{"mechanism": "speculation", "trace": {"path_comparison": paths}}],
            "coverage": {"revision_study": {"files_read": 100, "test_files_read": 12}},
        },
        sources,
        "decode_tps",
    )
    reviewed = analysis["hypotheses"][0]
    assert reviewed["rank_score"] == 12
    assert reviewed["source_ids"] == ["mlx", "nvidia", "background", "relaxed"]
    assert [link["role"] for link in reviewed["literature_comparison"]] == [
        "Platform reference",
        "Transfer lead",
        "Background",
        "Different acceptance rule",
    ]
    summary = summarize_result(
        {
            "baseline": {"id": "baseline", "status": "completed"},
            "analysis": analysis,
            "public": {"calls": 5, "enabled": True, "sources": sources},
        }
    )
    assert summary["coverage"] == {
        "source_files": 88,
        "test_files": 12,
        "mechanisms_compared": 1,
        "paths_compared": 2,
        "public_queries": 5,
        "public_sources": 5,
        "public_enabled": True,
    }
    assert [item["kind"] for item in summary["references"][:3]] == ["code", "code", "public"]
    assert summary["references"][2]["url"] == "https://example.org/mlx"
