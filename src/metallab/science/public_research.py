"""Search authors' arXiv records and primary upstream commits using public topics only."""

from __future__ import annotations

import http.client
import json
import re
import xml.etree.ElementTree as ET
from copy import deepcopy
from datetime import UTC, datetime
from urllib.parse import urlencode

from . import connectors
from .planner import fingerprint
from .snapshots import ScienceError

# Query terms are application-owned. Local filenames, workload text, code and
# model identifiers can never become a query, including via a proposed topic.
TOPICS = {
    "expert_streaming": ("mixture of experts offloading", "expert streaming"),
    "quantized_matmul": ("quantized matrix multiplication inference", "quantized matmul"),
    "attention": ("attention kernel inference", "attention kernel"),
    "cache_growth": ("KV cache inference memory", "KV cache"),
    "speculation": ("speculative decoding verification", "speculative decoding"),
    "allocator": ("memory allocation language model inference", "allocator cache"),
    "prefill": ("chunked prefill inference", "prefill chunk"),
    "synchronization": ("asynchronous decoding inference", "synchronize decode"),
    "state_update": ("recurrent state decoding inference", "recurrent state"),
}
# The title/abstract search and acceptance checks target inference systems. A
# statistical "kernel" or general generative modeling paper is insufficient.
PHRASES = {
    "expert_streaming": ("expert offloading", "mixture of experts", "expert caching"),
    "quantized_matmul": (
        "quantized matrix multiplication",
        "weight-only quantization",
        "quantized inference",
    ),
    "attention": ("attention kernel", "attention engine", "flashattention", "attention inference"),
    "cache_growth": ("KV cache", "key-value cache", "pagedattention"),
    "speculation": ("speculative decoding", "speculative sampling", "multi-token prediction"),
    "allocator": ("memory allocation", "memory management", "memory footprint"),
    "prefill": ("chunked prefill", "prefill latency", "prompt processing"),
    "synchronization": ("asynchronous decoding", "GPU synchronization", "kernel fusion"),
    "state_update": ("recurrent inference", "state space model", "recurrent state"),
}
TOPIC_MATCH = {
    "expert_streaming": r"(?:expert|moe).{0,90}(?:offload|cache|transfer|prefetch|stream)|(?:offload|prefetch).{0,90}expert",
    "quantized_matmul": r"quantiz.{0,90}(?:weight|matrix|kernel|bit)|(?:lut.gemm|weight.only quantiz)",
    "attention": r"attention.{0,65}(?:kernel|inference engine|engine|gpu|memory access|serving)|flash(?:attention|infer|decoding)|pagedattention",
    "cache_growth": r"(?:key.value|kv)[- ]?cach|pagedattention",
    "speculation": r"speculative (?:sampling|decod|verif)|multi.token prediction",
    "allocator": r"memory (?:allocat|management|fragmentation|footprint)|cached allocations",
    "prefill": r"prefill|prompt processing",
    "synchronization": r"synchroni[sz]|kernel fusion|asynchronous decod",
    "state_update": r"recurrent state|state.space model|state update",
}
DEPLOYMENT = re.compile(
    r"\b(?:inference|serving|decoding|generation latency|token generation|tokens per second)\b",
    re.IGNORECASE,
)
LANGUAGE = re.compile(
    r"\b(?:LLMs?|(?:large |generative )?language models?|autoregressive (?:model|decod|generation))",
    re.IGNORECASE,
)
UNRELATED = re.compile(
    r"tutorial|survey|position paper|proposal for|tutorial proposal|gaussian process|transformer neural process|kernel regression",
    re.IGNORECASE,
)


def _query(topic):
    methods = " OR ".join(f'ti:"{p}" OR abs:"{p}"' for p in PHRASES[topic])
    return f'({methods}) AND (ti:"language model" OR abs:"language models" OR abs:LLM) AND (abs:inference OR abs:decoding OR abs:serving)'


def _relevant(title, abstract, topic):
    body = title + " " + abstract
    return (
        not UNRELATED.search(title)
        and bool(LANGUAGE.search(body))
        and bool(DEPLOYMENT.search(body))
        and bool(re.search(TOPIC_MATCH[topic], body, re.IGNORECASE))
    )


REPOSITORIES = {"mlx-lm": "ml-explore/mlx-lm", "mlxl3": "HENK0O/mlxl3"}
ATOM = "{http://www.w3.org/2005/Atom}"
MAX_SOURCES = 3


def _plain(value, size):
    return " ".join(value.split())[:size] if isinstance(value, str) else ""


def _paper_rows(body, mechanism):
    if "<!DOCTYPE" in body.upper() or "<!ENTITY" in body.upper():
        raise ScienceError("Unsupported public feed encoding.")
    feed = ET.fromstring(body)
    if feed.tag != ATOM + "feed":
        raise ScienceError("The public source returned an unexpected feed.")
    rows = []
    for entry in feed.findall(ATOM + "entry")[:8]:
        match = re.fullmatch(
            r"https?://arxiv\.org/abs/(\d{4}\.\d{4,5}v[1-9]\d*)",
            (entry.findtext(ATOM + "id") or "").strip(),
        )
        title = _plain(entry.findtext(ATOM + "title"), 220)
        abstract = _plain(entry.findtext(ATOM + "summary"), 850)
        if (
            not match
            or not title
            or not abstract
            or not _relevant(title, _plain(entry.findtext(ATOM + "summary"), 4500), mechanism)
        ):
            continue
        version = match[1]
        url = "https://arxiv.org/abs/" + version
        rows.append(
            {
                "id": fingerprint(["arxiv", version])[:32],
                "kind": "primary paper",
                "mechanism": mechanism,
                "title": title,
                "url": url,
                "version": version,
                "section": "Author abstract",
                "authors": [
                    _plain(a.findtext(ATOM + "name"), 90) for a in entry.findall(ATOM + "author")[:8]
                ],
                "publisher": "arXiv",
                "published": _plain(entry.findtext(ATOM + "published"), 35),
                "summary": abstract,
                "license": "Consult the versioned paper's license.",
                "applicability": "The paper concerns language-model inference. Confirm its device, workload concurrency, precision and quality contract; transfer to Apple Silicon remains unverified.",
            }
        )
    return rows[:MAX_SOURCES]


def _commit_rows(body, mechanism, repo):
    parsed = json.loads(body)
    if not isinstance(parsed, dict) or not isinstance(parsed.get("items"), list):
        raise ScienceError("The upstream search returned an unexpected record.")
    rows = []
    for item in parsed["items"][:MAX_SOURCES]:
        if (
            not isinstance(item, dict)
            or str((item.get("repository") or {}).get("full_name", "")).lower() != repo.lower()
        ):
            continue
        sha = item.get("sha")
        if not isinstance(sha, str) or not re.fullmatch("[a-f0-9]{40}", sha):
            continue
        data = item.get("commit", {})
        if not isinstance(data, dict):
            continue
        message = str(data.get("message", "")).splitlines()
        if not message:
            continue
        author = data.get("author") or {}
        url = f"https://github.com/{repo}/commit/{sha}"
        rows.append(
            {
                "id": fingerprint(["git", repo, sha])[:32],
                "kind": "upstream change",
                "mechanism": mechanism,
                "url": url,
                "title": _plain(message[0], 220),
                "version": sha,
                "publisher": repo,
                "section": "Commit subject and rationale",
                "authors": [_plain(author.get("name"), 90)],
                "published": _plain(author.get("date"), 35),
                "summary": _plain(" ".join(message[1:]) or message[0], 850),
                "license": "See the upstream repository at this commit.",
                "applicability": "Check ancestry, symbols, feature gates and supported devices against the local base before adapting this change.",
            }
        )
    return rows


def _search_plan(topics, adapter, depth):
    repo = REPOSITORIES.get(adapter, "ml-explore/mlx")

    def paper(topic, ordering):
        path = "/api/query?" + urlencode(
            {
                "search_query": _query(topic),
                "start": 0,
                "max_results": 8,
                "sortBy": ordering,
                "sortOrder": "descending",
            }
        )
        return topic, "arXiv", "export.arxiv.org", path, TOPICS[topic][0], ordering

    def commits(topic, project):
        terms = TOPICS[topic][1]
        path = "/search/commits?" + urlencode({"q": f"repo:{project} {terms}", "per_page": MAX_SOURCES})
        return topic, project, "api.github.com", path, terms, "upstream commits"

    if depth == "standard":
        return [source for t in topics for source in (paper(t, "relevance"), commits(t, repo))]
    # Balance papers, implementation rationale and underlying tensor-library changes
    # before consulting a second relevance ordering for any topic.
    plan: list[tuple] = []
    for i in range(0, len(topics), 2):
        pair = topics[i : i + 2]
        plan.extend(paper(t, "relevance") for t in pair)
        plan.extend(commits(t, repo) for t in pair)
        if repo != "ml-explore/mlx":
            plan.extend(commits(t, "ml-explore/mlx") for t in pair)
    plan.extend(paper(t, "submittedDate") for t in topics)
    return plan


def _transfer(row):
    text = row["title"] + " " + row["summary"]
    hardware = [
        device
        for device, pattern in (
            (
                "Apple Silicon / Metal",
                r"Apple silicon|Apple M[1-9]|macOS|Metal Performance Shaders|Metal GPU",
            ),
            ("NVIDIA GPU", r"NVIDIA|CUDA|H100|A100|H200|B200"),
            ("AMD GPU", r"AMD|ROCm|MI300"),
            ("CPU", r"\bCPU\b"),
        )
        if re.search(pattern, text, re.IGNORECASE)
    ]
    dimensions = [
        name
        for name, pattern in (
            ("batch size or concurrency", r"batch|concurren|multi.request"),
            ("context length", r"context length|long.context|sequence length"),
            ("precision", r"quantiz|precision|FP16|BF16|INT[48]|4.bit"),
            ("memory", r"memory|bandwidth|allocation"),
            ("token latency", r"latency|per.token|time to first token"),
            ("throughput", r"throughput|tokens per second|tokens/s"),
            ("acceptance", r"acceptance|accept(?:ed|ance) rate"),
        )
        if re.search(pattern, text, re.IGNORECASE)
    ]
    return {
        "hardware_mentioned": hardware,
        "comparison_dimensions": dimensions,
        "scope": "Extracted from the cited abstract or commit message. Device mentions and evaluation terms require verification in the full source.",
    }


def discover_sources(
    mechanisms, *, enabled=False, max_calls=2, adapter="mlxl3", depth="standard", checkpoint=None
):
    """One network exchange per reserved call. Cumulative callbacks run after each query."""
    if depth not in {"standard", "deep"}:
        raise ScienceError("Choose standard or deep research.")
    limit = 12 if depth == "deep" else 6
    if type(max_calls) is not int or not 0 <= max_calls <= limit:
        raise ScienceError(f"Reserve between zero and {limit} public research requests.")
    if isinstance(mechanisms, str) or not isinstance(mechanisms, (list, tuple)):
        raise ScienceError("Choose a list of public research topics.")
    topics = list(dict.fromkeys(m for m in mechanisms[:12] if isinstance(m, str) and m in TOPICS))
    report: dict = {"enabled": enabled is True, "calls": 0, "queries": [], "errors": [], "sources": []}
    if enabled is not True or not topics or not max_calls:
        return report
    plan = _search_plan(topics, adapter, depth)[:max_calls]
    seen: dict[str, dict] = {}
    for mechanism, publisher, host, path, query, strategy in plan:
        report["calls"] += 1
        item: dict = {
            "publisher": publisher,
            "mechanism": mechanism,
            "terms": query,
            "strategy": strategy,
            "matched_source_ids": [],
        }
        report["queries"].append(item)
        try:
            body = connectors._read(
                http.client.HTTPSConnection(host, timeout=4), "GET", path, None, 96 * 1024
            )
            rows = (
                _paper_rows(body, mechanism)
                if publisher == "arXiv"
                else _commit_rows(body, mechanism, publisher)
            )
            for row in rows:
                item["matched_source_ids"].append(row["id"])
                if row["id"] in seen:
                    if mechanism not in seen[row["id"]]["mechanisms"]:
                        seen[row["id"]]["mechanisms"].append(mechanism)
                    continue
                row.update(
                    retrieved_at=datetime.now(UTC).isoformat(),
                    authority="External research; local validation pending.",
                    mechanisms=[mechanism],
                )
                if depth == "deep":
                    row["transfer"] = _transfer(row)
                seen[row["id"]] = row
                report["sources"].append(row)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, ET.ParseError):
            report["errors"].append(
                {
                    "publisher": publisher,
                    "mechanism": mechanism,
                    "reason": "The primary source could not be retrieved or validated within the request limit.",
                }
            )
        report["progress"] = {
            "stage": "public_query",
            "completed": report["calls"],
            "total": len(plan),
            "detail": f"{publisher}, {mechanism}: retrieved {len(item['matched_source_ids'])} matching references.",
        }
        if checkpoint is not None:
            checkpoint("public_query", deepcopy(report))
    return report
