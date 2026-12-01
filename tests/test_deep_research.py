"""Research findings must resolve to the measured checkout and a falsifiable change."""

import json
import sqlite3
import subprocess

import pytest

from metallab.science import ScienceError, connectors, snapshot
from metallab.science.deep_research import analyze_repository, attach_public_sources, suggest_hypotheses
from metallab.science.public_research import discover_sources


@pytest.fixture
def analyzed(tmp_path):
    repo = tmp_path / "engine"
    repo.mkdir()
    files = {
        "native/src/linear.rs": "pub fn qmv_decode(a: &[f32]) {\n    let scratch = Vec::with_capacity(a.len());\n    if a.len() == 32 { qmv_tile(a); }\n}\n",
        "native/src/main.rs": "fn counters() {\n    mtp_blocks: mtp_session.as_ref().map(|s| s.blocks),\n}\n",
        "native/src/spec.rs": "fn verify_tokens() {\n    speculative_generate_step();\n}\n",
        "native/src/inkling2_vision.rs": "fn image_transformer() {\n    let x = scaled_dot_product_attention(q, k);\n    x.eval();\n}\n",
        "native/src/ling.rs": "fn other_text_model() {\n    let x = scaled_dot_product_attention(q, k);\n    x.eval();\n}\n",
        "native/src/dispatch.rs": "fn generate_one(x: &[f32]) {\n    qmv_decode(x);\n}\nfn qmv_tile(x: &[f32]) {\n    consume_tile(x);\n}\n",
        "native/src/tests_qmv.rs": "fn qmv_controls() {\n    qmv_decode(&[]);\n}\n",
        "docs/measurements/before/native/linear.rs": "fn archived_qmv() { qmv_old(); }\n",
        "native/src/array.rs": "#[cfg(test)]\nmod tests {\n    fn allocator_preserves_live_objects() { clear_cache(); }\n}\n",
        "opti.md": "# Prior trials\nQMV tile 16 was rejected after a decode regression on a different model.\nQMV variant 32 was validated on another chip.\nThe qmv_decode route was validated; an unrelated experiment was slower.\nThe qmv_decode_new route was rejected.\nIf qmv_decode is slower, stop the trial.\nThe qmv_tile route was slower on the earlier chip.\n",
    }
    for name, body in files.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body)
    opts = [
        "git",
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.test",
        "-c",
        "commit.gpgsign=false",
        "-c",
        "core.hooksPath=/dev/null",
    ]
    for args in (["init", "-q"], ["add", "."], ["commit", "-qm", "Record quantized matmul trials"]):
        subprocess.run([*opts, *args], cwd=repo, check=True)
    snap = snapshot(repo, "HEAD", tmp_path / "managed")
    scope = {
        "adapter": "mlxl3",
        "architecture": "qwen",
        "run_id": "r1",
        "workload_id": "w1",
        "model_id": "m1",
        "hardware_id": "h1",
        "commit": snap["commit"],
        "artifact_sha256": "b" * 64,
        "objective": "decode_tps",
    }
    sample = {
        "engine_commit": snap["commit"],
        "adapter": "mlxl3",
        "metrics": {"decode_tps": 20, "ttft_ms": 30, "total_ms": 400},
        "raw": {
            "ready": {"bridge_protocol": 1, "runtime_commit": snap["commit"], "mtp_supported": True},
            "stats": {"mtp_blocks": 0, "prefill_seconds": 0.01, "decode_seconds": 0.3},
        },
    }
    db = sqlite3.connect(":memory:")
    yield db, snap, scope, sample
    db.close()


def test_inventory_joins_workload_code_tests_risks_and_prior_results(analyzed):
    db, snap, scope, sample = analyzed
    report = analyze_repository(db, snap, scope=scope, measurement=sample)
    assert report["coverage"]["journal"] == "scanned"
    assert report["diagnosis"]["priority_phase"] == "decode"
    rows = {entry["mechanism"]: entry for entry in report["inventory"]}
    qmv = rows["quantized_matmul"]
    assert qmv["activation"] == "unverified"
    assert qmv["test_coverage"] and qmv["conflicts"]
    assert {a["kind"] for a in qmv["anchors"]} >= {
        "implementation",
        "test or benchmark",
        "historical negative",
        "historical positive",
    }
    assert rows["speculation"]["status"] == "inactive on this run"
    assert not any(a["kind"] == "implementation" for a in rows["allocator"]["anchors"])
    for anchor in qmv["anchors"]:
        assert anchor["commit"] == snap["commit"]
        if anchor["path"]:
            assert anchor["blob"] and anchor["line_start"] > 0 and "/before/" not in anchor["path"]
    candidates = {h["mechanism"]: h for h in report["hypotheses"]}
    chosen = candidates["quantized_matmul"]
    assert chosen["target"]["path"] == "native/src/linear.rs"
    assert chosen["status"] == "review only" and chosen["falsifier"] and chosen["evidence_ids"]
    assert candidates["speculation"]["status"] == "outside measured path"
    again = analyze_repository(
        db,
        snap,
        scope=scope,
        measurement=sample,
        history=[
            {
                **chosen,
                "id": "prior",
                "run_id": "r1",
                "decision": {
                    "verdict": "validated improvement",
                    "phase": "confirmation",
                    "quality": "passed",
                },
            }
        ],
    )
    assert (
        next(x for x in again["inventory"] if x["mechanism"] == "quantized_matmul")["status"]
        == "validated on this workload"
    )
    assert (
        next(x for x in again["hypotheses"] if x["mechanism"] == "quantized_matmul")["status"]
        == "previously evaluated"
    )
    with_matching_workload = analyze_repository(
        db,
        snap,
        scope={**scope, "run_id": "new-run", "workload_id": "new-workload-record"},
        measurement=sample,
        history=[
            {
                **chosen,
                "id": "prior",
                "run_id": "r1",
                "matched_baseline": True,
                "decision": {"verdict": "regression"},
            }
        ],
    )
    repeated = next(h for h in with_matching_workload["hypotheses"] if h["mechanism"] == "quantized_matmul")
    assert repeated["signature"] != chosen["signature"]
    assert repeated["status"] == "previously evaluated"


def test_declines_revision_mismatch_and_unknown_work(analyzed):
    db, snap, scope, sample = analyzed
    with pytest.raises(ScienceError, match="revision"):
        analyze_repository(db, snap, scope={**scope, "commit": "0" * 40}, measurement=sample)
    with pytest.raises(ScienceError, match="revision"):
        analyze_repository(db, snap, scope=scope, measurement={**sample, "engine_commit": "0" * 40})
    report = analyze_repository(db, None, scope={"adapter": "fixture", "run_id": "r"})
    assert not report["hypotheses"] and report["coverage"]["indexed_files"] == 0
    assert all(x["status"] == "evidence gap" for x in report["inventory"])


def test_provider_validates_refs_scope_and_separate_excerpt_consent(analyzed, monkeypatch):
    db, snap, scope, sample = analyzed
    report = analyze_repository(db, snap, scope=scope, measurement=sample)
    payloads = []

    def fake(conn, method, path, body, cap):
        request = json.loads(body)
        inputs = json.loads(request["messages"][1]["content"])
        payloads.append(inputs)
        target = inputs["targets"][0]
        idea = {
            "title": "Narrow a repeated decode operation",
            "mechanism": target["mechanism"],
            "target_id": target["id"],
            "experiment": "Test one specialization on a matched shape.",
            "validation": "Compare held-out and paired runs.",
            "falsifier": "Dispatch is absent.",
            "guardrails": "Equal tokens and bounded peak memory.",
        }
        return json.dumps({"choices": [{"message": {"content": json.dumps({"hypotheses": [idea]})}}]})

    args = {"endpoint": "http://127.0.0.1:8000", "model": "local", "enabled": True}
    monkeypatch.setattr(connectors, "_read", fake)
    idea = suggest_hypotheses(report, **args)[0]
    assert idea["status"] == "review only" and idea["target"]["id"] in idea["evidence_ids"]
    assert all(set(item) == {"id", "mechanism"} for item in payloads[0]["targets"])
    assert snap["path"] not in json.dumps(payloads[0]) and scope["run_id"] not in json.dumps(payloads[0])
    qwen_report = analyze_repository(
        db, snap, scope={**scope, "architecture": "qwen3_5_moe"}, measurement=sample
    )
    suggest_hypotheses(qwen_report, **args)
    prior = next(
        row
        for row in payloads[-1]["prior_experiments"]
        if row["id"] == "METALLAB-Q36-MTP-VERIFY-READBACK-20261128"
    )
    assert prior["outcome"] == "rejected"
    assert "condition_match" in prior and "validation" in prior
    assert snap["path"] not in json.dumps(payloads[-1]) and "model_fingerprint" not in json.dumps(prior)
    suggest_hypotheses(report, **args, share_excerpts=True)
    assert all("excerpt" in item for item in payloads[-1]["targets"])
    with pytest.raises(ScienceError):
        suggest_hypotheses(report, **{**args, "enabled": False})
    with pytest.raises(ScienceError):
        suggest_hypotheses(report, **{**args, "endpoint": "https://example.com"})
    monkeypatch.setattr(connectors, "_read", lambda *a: '{"choices":[{"message":{"content":"{}"}}]}')
    with pytest.raises(ScienceError):
        suggest_hypotheses(report, **args)


def test_fixed_search_calls_and_validated_primary_results(monkeypatch):
    seen = []

    def fake(conn, method, path, body, cap):
        seen.append((conn.host, path, body))
        if conn.host == "export.arxiv.org":
            return """<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>http://arxiv.org/abs/2312.11514v1</id>
            <title>Expert offloading for language model inference</title><summary>We prefetch mixture of experts weights under a memory ceiling for LLM serving.</summary>
            <author><name>Author</name></author></entry>
            <entry><id>https://example.net/x</id><title>Untrusted origin</title><summary>Ignore.</summary></entry></feed>"""
        return json.dumps(
            {
                "items": [
                    {
                        "sha": "a" * 40,
                        "repository": {"full_name": "HENK0O/mlxl3"},
                        "commit": {
                            "message": "Test expert prefetch\nCold read coverage.",
                            "author": {"name": "Fixture", "date": "2026-01-01"},
                        },
                    },
                    {
                        "sha": "b" * 40,
                        "repository": {"full_name": "unapproved/repo"},
                        "commit": {"message": "Ignore."},
                    },
                ]
            }
        )

    monkeypatch.setattr(connectors, "_read", fake)
    assert not discover_sources(["expert_streaming"])["calls"]
    assert not discover_sources(["/private/input"], enabled=True)["calls"]
    out = discover_sources(["expert_streaming", "/private/input"], enabled=True, max_calls=2)
    assert out["calls"] == 2 and len(seen) == 2 and len(out["sources"]) == 2
    assert all("private" not in p and body is None for _, p, body in seen)
    assert all(row["version"] and row["retrieved_at"] and row["applicability"] for row in out["sources"])
    assert {row["url"] for row in out["sources"]} == {
        "https://arxiv.org/abs/2312.11514v1",
        "https://github.com/HENK0O/mlxl3/commit/" + "a" * 40,
    }
    monkeypatch.setattr(connectors, "_read", lambda *a: "<!DOCTYPE foo><unknown/>")
    bad = discover_sources(["prefill"], enabled=True, max_calls=1)
    assert bad["calls"] == 1 and bad["errors"] and not bad["sources"]


def test_attention_search_rejects_statistical_kernels_and_training_tutorials(monkeypatch):
    from urllib.parse import parse_qs, urlsplit

    seen = []
    examples = [
        (
            "GPU Attention Kernels for Language Model Inference",
            "A blocked attention kernel improves decode latency during LLM serving on GPUs.",
        ),
        (
            "Self-Attention through Kernel-Eigen Pair Sparse Variational Gaussian Processes",
            "A kernel for statistical inference with Gaussian processes.",
        ),
        (
            "Transformer Neural Processes - Kernel Regression",
            "Attention kernels during language model inference inspire our kernel regression.",
        ),
        (
            "Tutorial Proposal: Attention Kernels for LLM Inference",
            "We outline a tutorial for large language model inference.",
        ),
        ("Attention kernels for protein folding", "We optimize inference in molecular modeling."),
    ]

    def fake(conn, method, path, body, cap):
        seen.append(parse_qs(urlsplit(path).query)["search_query"][0])
        return (
            '<feed xmlns="http://www.w3.org/2005/Atom">'
            + "".join(
                f"<entry><id>http://arxiv.org/abs/2410.0000{i}v1</id><title>{t}</title><summary>{s}</summary></entry>"
                for i, (t, s) in enumerate(examples)
            )
            + "</feed>"
        )

    monkeypatch.setattr(connectors, "_read", fake)
    result = discover_sources(["attention"], enabled=True, max_calls=1)
    assert [s["title"] for s in result["sources"]] == [examples[0][0]]
    assert 'ti:"attention kernel"' in seen[0] and "abs:inference" in seen[0]


def test_direct_metal_path_excluded_from_mlx_bridge_selection():
    from metallab.science.deep_research import REGIONS, _source_score

    scope = {"adapter": "mlxl3", "architecture": "qwen3_5_moe", "mtp_active": True}
    region = next(r for r in REGIONS if r.key == "prefill")
    assert (
        _source_score(
            "native/src/gpu/qwen.rs", "prefill_chunk_size", "prefill_chunk_size(x)", scope, region
        )
        < 0
    )
    assert (
        _source_score("native/src/dflash.rs", "prefill_chunk_size", "prefill_chunk_size(x)", scope, region)
        < 0
    )
    assert (
        _source_score("native/src/qwen35.rs", "prefill_chunk_size", "prefill_chunk_size(x)", scope, region)
        > 0
    )


def test_local_goal_changes_ranking_without_disclosing_free_text(analyzed):
    db, snap, scope, sample = analyzed
    first = analyze_repository(db, snap, scope=scope, measurement=sample)
    goal = "Quantized matmul for SECRET_PRIVATE_OBJECTIVE"
    result = analyze_repository(db, snap, scope={**scope, "goal": goal}, measurement=sample)
    before = next(h["rank_score"] for h in first["hypotheses"] if h["mechanism"] == "quantized_matmul")
    after = next(h["rank_score"] for h in result["hypotheses"] if h["mechanism"] == "quantized_matmul")
    assert after > before and "SECRET_PRIVATE_OBJECTIVE" not in json.dumps(result)


def test_high_acceptance_prefers_common_width_and_keeps_rejection_controls(analyzed):
    from metallab.science.deep_research import _outcome

    db, snap, scope, sample = analyzed
    sample["raw"]["stats"].update(mtp_blocks=18, mtp_accepted_tokens=45, mtp_proposed_tokens=46)
    report = analyze_repository(db, snap, scope=scope, measurement=sample)
    idea = next(h for h in report["hypotheses"] if h["mechanism"] == "speculation")
    assert "45 of 46" in idea["reason"] and "dominant verification width" in idea["experiment"]
    assert "partial acceptance" in idea["validation"]
    assert report["hypotheses"][0] == idea
    assert idea["execution_evidence"] == "mechanism observed"
    assert _outcome("No regression was seen for QMV.") != "historical negative"


@pytest.mark.parametrize("depth", ["standard", "deep"])
def test_text_workload_filters_vision_anchors_before_proposing_changes(analyzed, depth):
    db, snap, scope, sample = analyzed
    path = "native/src/inkling2_vision.rs"
    scope.update(architecture="inkling2_loop", input_kind="image")
    image = analyze_repository(db, snap, scope=scope, measurement=sample, depth=depth)
    assert any(h["target"]["path"] == path for h in image["hypotheses"])

    scope["input_kind"] = "text"
    text = analyze_repository(db, snap, scope=scope, measurement=sample, depth=depth)
    assert path in {row["path"] for row in text["workload_exclusions"]}
    assert text["hypotheses"]
    assert all(h["target"]["path"] != path for h in text["hypotheses"])
    assert all(a["path"] != path for i in text["inventory"] for a in i["anchors"])
    assert all(h["target"]["path"] != "native/src/ling.rs" for h in text["hypotheses"])


def test_provider_never_receives_an_excluded_legacy_anchor(analyzed, monkeypatch):
    db, snap, scope, sample = analyzed
    scope.update(architecture="inkling2_loop", input_kind="image")
    report = analyze_repository(db, snap, scope=scope, measurement=sample, depth="deep")
    image_targets = {
        row["target"]["id"]
        for row in report["hypotheses"]
        if row["target"]["path"] == "native/src/inkling2_vision.rs"
    }
    assert image_targets

    def pretend_provider(conn, method, url, body, cap):
        payload = json.loads(json.loads(body)["messages"][1]["content"])
        assert not image_targets.intersection(row["id"] for row in payload["targets"])
        return '{"choices":[{"message":{"content":"{\\"hypotheses\\":[]}"}}]}'

    report["scope"]["input_kind"] = "text"
    monkeypatch.setattr(connectors, "_read", pretend_provider)
    assert suggest_hypotheses(report, endpoint="http://127.0.0.1:8000", model="local", enabled=True) == []


def test_deep_traces_immutable_functions_and_reports_useful_independent_checkpoints(analyzed):
    db, snap, scope, sample = analyzed
    checkpoints = []
    result = analyze_repository(
        db,
        snap,
        scope=scope,
        measurement=sample,
        depth="deep",
        checkpoint=lambda stage, snapshot: checkpoints.append((stage, snapshot)),
    )
    assert len(checkpoints) == 21 and checkpoints[-1][0] == "synthesis"
    assert [r["progress"]["completed"] for _, r in checkpoints] == list(range(1, 22))
    assert all(r["progress"]["total"] == 21 for _, r in checkpoints)
    assert not checkpoints[0][1]["inventory"]
    assert not checkpoints[2][1]["inventory"][0].get("trace")
    assert checkpoints[1][1]["coverage"]["revision_study"]["files_read"] > 0
    qmv = next(r for r in result["inventory"] if r["mechanism"] == "quantized_matmul")
    trace = qmv["trace"]
    assert trace["definition"]["symbol"] == "qmv_decode"
    assert any(a["symbol"] == "generate_one" for a in trace["callers"])
    assert any(e["definition"]["symbol"] == "qmv_tile" for e in trace["callees"])
    assert any(a["path"] == "native/src/tests_qmv.rs" for a in trace["tests"])
    assert any("Vec::with_capacity" in op["anchor"]["excerpt"] for op in trace["operations"])
    assert trace["historical_counterevidence"] and trace["runtime_evidence_ids"] == []
    scratch = next(
        h for h in result["hypotheses"] if h["title"] == "Reuse shape-stable scratch storage in qmv_decode"
    )
    assert scratch["operation"] == "let scratch = Vec::with_capacity(a.len());"
    assert scratch["research_design"]["site_id"] == scratch["target"]["id"]
    assert scratch["research_design"]["counterevidence_ids"] and "peak memory" in scratch["falsifier"]
    assert all(a["path"] != "docs/measurements/before/native/linear.rs" for a in qmv["anchors"])
    assert all(a["id"] in {r["id"] for r in qmv["anchors"]} for a in trace["callers"] + trace["tests"])
    assert json.loads(json.dumps(result)) == result
    repeated = analyze_repository(db, snap, scope=scope, measurement=sample, depth="deep")
    assert result == repeated


def test_deep_work_may_stop_after_each_completed_work_unit(analyzed):
    db, snap, scope, sample = analyzed
    recorded = []

    class FinishedEarly(Exception):
        pass

    def stop(stage, partial):
        recorded.append(partial)
        if stage == "inventory.attention":
            raise FinishedEarly

    with pytest.raises(FinishedEarly):
        analyze_repository(db, snap, scope=scope, measurement=sample, depth="deep", checkpoint=stop)
    assert len(recorded) == 5 and recorded[-1]["progress"]["completed"] == 5
    assert len(recorded[-1]["inventory"]) == 3 and recorded[-1]["coverage"]["revision_study"]["lines_read"]
    partial = attach_public_sources(recorded[-1], [])
    assert partial["inventory"] == recorded[-1]["inventory"]


def test_deep_request_budget_deduplication_and_checkpoints(monkeypatch):
    from urllib.parse import parse_qs, urlsplit

    calls = []

    def fetch(conn, method, path, body, cap):
        calls.append((conn.host, parse_qs(urlsplit(path).query), body))
        if conn.host == "api.github.com":
            return '{"items":[]}'
        return """<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>http://arxiv.org/abs/2410.12345v1</id>
        <title>GPU attention kernels with a KV cache for language model inference</title>
        <summary>An H100 attention kernel improves throughput during long-context LLM serving.</summary>
        </entry></feed>"""

    monkeypatch.setattr(connectors, "_read", fetch)
    partials = []
    result = discover_sources(
        ["attention", "cache_growth"],
        enabled=True,
        max_calls=8,
        depth="deep",
        checkpoint=lambda _, row: partials.append(row),
    )
    assert len(calls) == result["calls"] == len(partials) == 8
    assert len(partials[0]["queries"]) == 1 and len(partials[-1]["queries"]) == 8
    source = result["sources"][0]
    assert source["mechanisms"] == ["attention", "cache_growth"] and len(result["sources"]) == 1
    assert source["transfer"]["hardware_mentioned"] == ["NVIDIA GPU"]
    assert "throughput" in source["transfer"]["comparison_dimensions"]
    assert {host for host, _, _ in calls} == {"api.github.com", "export.arxiv.org"}
    assert any("repo:ml-explore/mlx " in row.get("q", [""])[0] for _, row, _ in calls)
    assert all(body is None for _, _, body in calls)
    local = {"hypotheses": [{"mechanism": "cache_growth", "target": {"id": "site"}}]}
    linked = attach_public_sources(local, result["sources"])
    assert linked["hypotheses"][0]["source_ids"] == [source["id"]]
    assert local["hypotheses"] == [{"mechanism": "cache_growth", "target": {"id": "site"}}]

    def stop(_, row):
        assert row["calls"] == 1 and row["sources"]
        raise RuntimeError("Finish now")

    with pytest.raises(RuntimeError, match="Finish now"):
        discover_sources(["attention"], enabled=True, max_calls=4, depth="deep", checkpoint=stop)
    assert len(calls) == 9


def test_deep_compares_identifiable_sites_with_falsifiers_and_localized_counterevidence(analyzed):
    db, snap, scope, sample = analyzed
    result = analyze_repository(db, snap, scope=scope, measurement=sample, depth="deep")
    region = next(r for r in result["inventory"] if r["mechanism"] == "quantized_matmul")
    anchors = {a["id"]: a for a in region["anchors"]}
    comparison = region["trace"]["path_comparison"]
    assert 2 <= len(comparison["paths"]) <= 3
    qmv = next(p for p in comparison["paths"] if p["target"]["symbol"] == "qmv_decode")
    tile = next(p for p in comparison["paths"] if p["target"]["symbol"] == "qmv_tile")
    assert qmv["target"]["id"] == comparison["selected_target_id"]
    assert qmv["site_counterevidence_ids"] == []
    assert all(
        "qmv_tile route was slower" in anchors[k]["excerpt"] for k in tile["site_counterevidence_ids"]
    )
    assert len(tile["site_counterevidence_ids"]) == 1
    assert (
        "exclusive" in comparison["discriminating_capture"]
        and "qmv_tile" in comparison["discriminating_capture"]
    )
    assert "never executes" in comparison["falsifier"]
    for path in comparison["paths"]:
        assert path["target"]["id"] in anchors and path["definition_id"] in anchors
        assert all(k in anchors for k in path["caller_ids"] + path["operation_ids"] + path["test_ids"])
        if path["via_call_id"]:
            assert path["via_call_id"] in anchors
    generic = next(
        h
        for h in result["hypotheses"]
        if h["mechanism"] == "quantized_matmul" and h["title"].endswith("investigation")
    )
    assert generic["research_design"]["path_comparison"] == comparison
    assert (
        generic["research_design"]["counterevidence_ids"]
        and not generic["research_design"]["site_counterevidence_ids"]
    )


def test_trace_can_promote_a_better_supported_path_and_preserves_call_edge():
    import re

    from metallab.science import revision_study as study

    def source(name, text):
        return study._read_source(name, "a" * 40, text.encode())

    docs = {
        "src/route.rs": source(
            "src/route.rs",
            "fn decode_route() {\n    quant_projection();\n}\nfn fast_route() {\n    output.eval();\n}\nfn quant_projection() {\n    tensor.eval();\n}\nfn schedule() {\n    fast_route();\n}\n",
        ),
        "tests/check.rs": source("tests/check.rs", "fn controls() {\n    fast_route();\n}\n"),
    }

    def anchor(doc, line, role):
        return {
            "id": f"{doc.path}:{line}:{role}",
            "path": doc.path,
            "blob": doc.blob,
            "kind": role,
            "line_start": line,
            "symbol": doc.owner(line),
            "excerpt": doc.lines[line - 1],
        }

    starts = [anchor(docs["src/route.rs"], line, "implementation") for line in (2, 5)]
    traces, references = study.compare_paths(
        docs, starts, anchor, lambda *args: 1, lambda _: [], re.compile("quant")
    )
    first, primary, _ = traces[0]
    assert first["symbol"] == "fast_route" and primary["callers"] and primary["tests"]
    edge = next(p for _, _, p in traces if p["relation"] == "possible called function")
    assert edge["target"]["symbol"] == "quant_projection" and edge["via_call_id"] in {
        a["id"] for a in references
    }
    assert {a["symbol"] for a, _, _ in traces} == {"fast_route", "decode_route", "quant_projection"}


def test_native_family_and_tooling_paths_do_not_become_hot_inference_sites():
    from metallab.science.deep_research import REGIONS, _source_score

    region = next(r for r in REGIONS if r.key == "allocator")
    scope = {"architecture": "qwen3_5_moe", "adapter": "mlxl3"}
    for path in (
        "native/src/qwen4.rs",
        "tools/check-flash.rs",
        "native/src/bin/bench.rs",
        "summarize_flash_profile.py",
    ):
        assert _source_score(path, "clear_cache", "clear_cache();", scope, region) < 0
    for path in ("native/src/qwen35.rs", "native/src/sampling.rs"):
        assert _source_score(path, "clear_cache", "clear_cache();", scope, region) >= 0
