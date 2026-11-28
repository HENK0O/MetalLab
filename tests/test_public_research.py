import json
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest

from metallab.science import connectors, public_research

ATOM_FEED = '<feed xmlns="http://www.w3.org/2005/Atom">'


def paper(version, title, abstract):
    return (
        f"{ATOM_FEED}<entry><id>https://arxiv.org/abs/{version}</id><title>{title}</title>"
        f"<summary>{abstract}</summary></entry></feed>"
    )


def commit(repo, sha, rationale):
    return {"repository": {"full_name": repo}, "sha": sha, "commit": {"message": rationale}}


@pytest.fixture
def requests(monkeypatch):
    monkeypatch.setattr(public_research, "ARXIV_SPACING", 0)
    monkeypatch.setattr(public_research, "_arxiv_next_request", 0)
    return []


def test_adaptive_round_fills_gaps_and_reconciles_new_arxiv_versions(monkeypatch, requests):
    def fetch(conn, method, path, body, cap):
        request = parse_qs(urlsplit(path).query)
        requests.append((conn.host, request))
        assert method == "GET" and body is None and cap <= 96 * 1024
        if conn.host == "export.arxiv.org":
            query = request["search_query"][0]
            assert "/local/private-weights" not in query
            if 'ti:"chunked prefill"' in query:
                return paper(
                    "2601.11111v1",
                    "Chunked prefill during language model inference",
                    "Prefill throughput improved when evaluating LLM serving across prompt lengths.",
                )
            if 'ti:"scaled dot-product attention"' in query:
                return paper(
                    "2601.11111v2",
                    "Scaled dot-product attention in language model inference",
                    "We evaluate attention kernels and throughput on Apple M4 for LLM serving.",
                )
            return '<feed xmlns="http://www.w3.org/2005/Atom"></feed>'
        assert conn.host == "api.github.com"
        repo, topic = request["q"][0].removeprefix("repo:").split(" ", 1)
        if topic == "prefill chunk" and repo == "HENK0O/mlxl3":
            return json.dumps({"items": [commit(repo, "e" * 40, "Update readme screenshots")]})
        if topic == "prefill":
            return json.dumps({"items": [commit(repo, "a" * 40, "Prefill chunk throughput on Metal GPU")]})
        return json.dumps({"items": [commit(repo, "b" * 40, "Optimize SDPA on Apple M3")]})

    monkeypatch.setattr(connectors, "_read", fetch)
    checkpoints = []
    result = public_research.discover_sources(
        ["prefill", "attention", "/local/private-weights"],
        enabled=True,
        max_calls=6,
        depth="deep",
        objective="prefill_tps",
        checkpoint=lambda _, state: checkpoints.append(state),
    )
    assert len(requests) == len(checkpoints) == result["calls"] == 6
    assert [query["strategy"] for query in result["queries"][4:]] == [
        "MLX upstream commits",
        "alternate terminology",
    ]
    assert all(checkpoints[index]["progress"]["completed"] == index + 1 for index in range(6))
    assert all(checkpoint["progress"]["total"] == 6 for checkpoint in checkpoints)
    papers = [source for source in result["sources"] if source["kind"] == "primary paper"]
    assert len(papers) == 1
    updated = papers[0]
    assert updated["version"] == "2601.11111v2" and updated["url"].endswith("2601.11111v2")
    assert updated["mechanisms"] == ["prefill", "attention"]
    assert updated["versions"] == ["2601.11111v1", "2601.11111v2"]
    assert "Apple Silicon or Metal mentioned" in updated["ranking"]["signals"]
    assert result["queries"][0]["matched_versions"][updated["id"]] == ["2601.11111v1"]
    assert "e" * 40 not in {source["version"] for source in result["sources"]}
    assert "a" * 40 in {source["version"] for source in result["sources"]}


def test_same_upstream_commit_joins_publishers_in_one_record(monkeypatch, requests):
    def fetch(conn, method, path, body, cap):
        requests.append(conn.host)
        if conn.host == "export.arxiv.org":
            return paper(
                "2601.11111v1",
                "Chunked prefill for LLM serving",
                "We evaluate prefill latency during inference.",
            )
        query = parse_qs(urlsplit(path).query)["q"][0]
        repo = query.split(" ")[0].removeprefix("repo:")
        return json.dumps(
            {"items": [commit(repo, "c" * 40, "Tune prefill chunk throughput on Apple Silicon")]}
        )

    monkeypatch.setattr(connectors, "_read", fetch)
    result = public_research.discover_sources(["prefill"], enabled=True, max_calls=4, depth="deep")
    upstream = [source for source in result["sources"] if source["kind"] == "upstream change"]
    assert len(requests) == 4 and len(upstream) == 1
    assert upstream[0]["repositories"] == ["HENK0O/mlxl3", "ml-explore/mlx"]
    assert result["sources"][0]["id"] == upstream[0]["id"]


@pytest.mark.parametrize("operation", [None, "dispatch or evaluation"])
def test_deep_budget_follows_papers_when_commit_searches_are_empty(monkeypatch, requests, operation):
    elapsed = 10.0

    def delay(seconds):
        nonlocal elapsed
        elapsed += seconds

    monkeypatch.setattr(public_research, "time", SimpleNamespace(monotonic=lambda: elapsed, sleep=delay))
    monkeypatch.setattr(public_research, "ARXIV_SPACING", 3.0)

    def fetch(conn, method, path, body, cap):
        params = parse_qs(urlsplit(path).query)
        requests.append((conn.host, params))
        if conn.host == "raw.githubusercontent.com":
            return "Lazy Evaluation\nWhen to Evaluate\nThe compute graph is evaluated by array.item."
        if conn.host == "api.github.com":
            return '{"items":[]}'
        query = params["search_query"][0]
        if 'ti:"draft verification"' in query or 'ti:"speculative decoding"' in query:
            alternate = 'ti:"draft verification"' in query
            return paper(
                "2601.11112v1" if alternate else "2601.11111v1",
                "Faster draft verification for LLM inference"
                if alternate
                else "Speculative decoding for LLM serving",
                "We measure acceptance and decode throughput during language model inference.",
            )
        alternate = 'ti:"scaled dot-product attention"' in query
        valid = paper(
            "2601.11114v1" if alternate else "2601.11113v1",
            "GPU attention kernels for LLM serving",
            "We measure throughput with scaled dot-product attention in language model inference.",
        )
        wrong_workload = paper(
            "2601.99999v1",
            "GPU attention kernels for multimodal video generation",
            "The same attention kernel supports LLM inference and video autoregressive decoding.",
        )
        return valid.removesuffix("</feed>") + wrong_workload.removeprefix(ATOM_FEED)

    monkeypatch.setattr(connectors, "_read", fetch)
    updates = []
    result = public_research.discover_sources(
        ["speculation", "attention", "cache_growth", "prefill", "state_update", "allocator"],
        enabled=True,
        max_calls=8,
        depth="deep",
        operation=operation,
        checkpoint=lambda _, state: updates.append(state["progress"]),
    )
    assert result["calls"] == len(requests) == len(updates) == 8
    assert updates[-1]["completed"] == updates[-1]["total"] == 8
    assert sum(host == "export.arxiv.org" for host, _ in requests) == 4
    assert {
        query["mechanism"] for query in result["queries"] if query["strategy"] == "alternate terminology"
    } == {"speculation", "attention"}
    assert not {"prefill", "state_update", "allocator"}.intersection(
        row["mechanism"] for row in result["queries"]
    )
    assert "2601.99999v1" not in [source["version"] for source in result["sources"]]
    git_queries = [query for query in result["queries"] if query["publisher"] == "HENK0O/mlxl3"]
    assert len(git_queries) == 2 and not any(query["matched_source_ids"] for query in git_queries)
    docs = [source for source in result["sources"] if source["kind"] == "official documentation"]
    assert [source["mechanism"] for source in docs] == (["speculation"] if operation else [])


def test_empty_repositories_can_finish_before_the_call_ceiling(monkeypatch, requests):
    def fetch(conn, method, path, body, cap):
        requests.append(conn.host)
        if conn.host == "api.github.com":
            return '{"items":[]}'
        return '<feed xmlns="http://www.w3.org/2005/Atom"></feed>'

    monkeypatch.setattr(connectors, "_read", fetch)
    result = public_research.discover_sources(
        ["speculation", "attention", "cache_growth"],
        enabled=True,
        max_calls=12,
        depth="deep",
    )
    assert result["calls"] == result["progress"]["total"] == len(requests) == 8
    assert requests.count("api.github.com") == 4


def test_official_documentation_is_allowlisted_and_can_stop_before_dispatch(monkeypatch, requests):
    def fetch(conn, method, path, body, cap):
        requests.append((conn.host, path))
        if conn.host == "raw.githubusercontent.com":
            return "Lazy Evaluation\nWhen to Evaluate\nThe compute graph is evaluated by array.item."
        if conn.host == "api.github.com":
            return '{"items":[]}'
        return '<feed xmlns="http://www.w3.org/2005/Atom"></feed>'

    monkeypatch.setattr(connectors, "_read", fetch)

    def stop():
        if len(requests) == 2:
            raise ValueError("Finish requested")

    with pytest.raises(ValueError, match="Finish requested"):
        public_research.discover_sources(
            ["synchronization"], enabled=True, max_calls=3, depth="deep", before_request=stop
        )
    assert len(requests) == 2
    requests.clear()

    result = public_research.discover_sources(
        ["synchronization", "https://unapproved.invalid/private"],
        enabled=True,
        max_calls=3,
        depth="deep",
    )
    revision = "64ea011cb65f14d9ce2737e60db9a4ae91ed7441"
    assert requests[-1] == (
        "raw.githubusercontent.com",
        f"/ml-explore/mlx/{revision}/docs/src/usage/lazy_evaluation.rst",
    )
    source = result["sources"][0]
    assert source["kind"] == "official documentation" and source["mechanisms"] == ["synchronization"]
    assert source["version"] == revision and source["content_digest"]
    assert source["url"].endswith("/lazy_evaluation.rst#L64")


def test_arxiv_pacing_honors_its_rate_limit_before_stop_check(monkeypatch):
    elapsed = 10.0
    slept = []

    def delay(seconds):
        nonlocal elapsed
        slept.append(seconds)
        elapsed += seconds

    monkeypatch.setattr(public_research, "time", SimpleNamespace(monotonic=lambda: elapsed, sleep=delay))
    monkeypatch.setattr(public_research, "_arxiv_next_request", 0)
    monkeypatch.setattr(public_research, "ARXIV_SPACING", 3.0)
    with public_research._request_slot(public_research.ARXIV_HOST, None):
        pass
    with public_research._request_slot("api.github.com", None):
        pass

    def stop():
        assert slept == [3.0]
        raise RuntimeError("stop")

    with (
        pytest.raises(RuntimeError, match="stop"),
        public_research._request_slot(public_research.ARXIV_HOST, stop),
    ):
        pytest.fail("stop must run before dispatch")
