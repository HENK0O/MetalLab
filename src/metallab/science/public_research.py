"""Search authors' arXiv records and primary upstream commits using public topics only."""

from __future__ import annotations

import hashlib
import http.client
import json
import re
import threading
import time
import xml.etree.ElementTree as ET
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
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
ALTERNATE_PHRASES = {
    "expert_streaming": ("expert prefetching", "expert cache", "heterogeneous MoE inference"),
    "quantized_matmul": ("low-bit matrix multiplication", "lookup-table GEMM", "weight-only GEMM"),
    "attention": ("scaled dot-product attention", "flash decoding", "block sparse attention"),
    "cache_growth": ("KV cache compression", "prefix caching", "key-value cache quantization"),
    "speculation": ("draft verification", "speculative inference", "multi-token prediction"),
    "allocator": ("memory pool", "unified memory", "memory fragmentation"),
    "prefill": ("prefill scheduling", "prompt ingestion", "prefill parallelism"),
    "synchronization": ("asynchronous inference", "GPU launch overhead", "device synchronization"),
    "state_update": ("selective state update", "recurrent decoding", "linear attention inference"),
}
MLX_SEARCH_TERMS = {
    "expert_streaming": "gather_mm",
    "quantized_matmul": "qmm",
    "attention": "sdpa",
    "cache_growth": "KV cache",
    "speculation": "speculative decoding",
    "allocator": "allocator",
    "prefill": "prefill",
    "synchronization": "async_eval",
    "state_update": "state update",
}
TOPIC_MATCH = {
    "expert_streaming": r"(?:expert|moe).{0,90}(?:offload|cache|transfer|prefetch|stream)|(?:offload|prefetch).{0,90}expert",
    "quantized_matmul": r"quantiz.{0,90}(?:weight|matrix|kernel|bit)|(?:lut.gemm|weight.only quantiz)",
    "attention": r"attention.{0,65}(?:kernel|inference engine|engine|gpu|memory access|serving)|flash[ -]?(?:attention|infer|decoding)|pagedattention|\bsdpa\b|scaled dot.product attention",
    "cache_growth": r"(?:key.value|kv)[- _]?cach|pagedattention|prefix caching",
    "speculation": r"speculative (?:sampling|decod|verif|infer)|multi.token prediction|draft verification",
    "allocator": r"memory (?:allocat|management|fragmentation|footprint|pool)|cached allocations|unified memory",
    "prefill": r"prefill|prompt (?:processing|ingestion)",
    "synchronization": r"synchroni[sz]|kernel fusion|asynchronous (?:decod|infer)|(?:kernel|gpu) launch overhead|async_eval",
    "state_update": r"recurrent (?:state|decod)|state.space model|state update|linear attention inference",
}
IMPLEMENTATION_MATCH = {
    "expert_streaming": r"\b(?:gather_q?mm|expert[_-]?(?:cache|prefetch|offload|stream))\b",
    "quantized_matmul": r"\b(?:qmm|qmv|gather_qmm|quantized[ _-]matmul|affine[ _-]quantization)\b",
    "attention": r"\b(?:sdpa|sdpa_vector|scaled_dot_product_attention)\b",
    "cache_growth": r"\b(?:kv_cache|quantizedkvcache|rotatingkvcache|prefix_cache)\b",
    "speculation": r"\b(?:mtp|dflash2?|spec_decode)\b",
    "allocator": r"\b(?:allocator|clear_cache|cache_limit|wired_limit)\b",
    "prefill": r"\b(?:chunked_prefill|prefill_step_size)\b",
    "synchronization": r"\b(?:async_eval|stream[ _-]wait|command[ _-]buffer)\b",
    "state_update": r"\b(?:gated_delta|recurrent_state|selective_scan)\b",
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
NON_TEXT_TITLE = re.compile(
    r"\b(?:multi[- ]?modal|vision[- ]language|visual[- ]tokens?|speech|(?:video|image|audio)[- ](?:generation|models?|recognition|understanding|captioning|tokens?|decoding))\b",
    re.IGNORECASE,
)
MAINTENANCE = re.compile(r"^(?:merge\b|bump\b|chore\(deps|update dependencies)", re.IGNORECASE)


def _query(phrases):
    methods = " OR ".join(f'ti:"{p}" OR abs:"{p}"' for p in phrases)
    return f'({methods}) AND (ti:"language model" OR abs:"language models" OR abs:LLM) AND (abs:inference OR abs:decoding OR abs:serving)'


def _relevant(title, abstract, topic):
    body = title + " " + abstract
    return (
        not UNRELATED.search(title)
        and not NON_TEXT_TITLE.search(title)
        and bool(LANGUAGE.search(body))
        and bool(DEPLOYMENT.search(body))
        and bool(re.search(TOPIC_MATCH[topic], body, re.IGNORECASE))
    )


REPOSITORIES = {"mlx-lm": "ml-explore/mlx-lm", "mlxl3": "HENK0O/mlxl3"}
MLX_REPO = "ml-explore/mlx"
MLX_DOC_REVISION = "64ea011cb65f14d9ce2737e60db9a4ae91ed7441"
MLX_DOC_PATH = "docs/src/usage/lazy_evaluation.rst"
ARXIV_HOST = "export.arxiv.org"
ARXIV_SPACING = 3.0  # https://info.arxiv.org/help/api/tou.html
_arxiv_lock = threading.Lock()
_arxiv_next_request = 0.0
ATOM = "{http://www.w3.org/2005/Atom}"
MAX_SOURCES = 3
MAX_EMPTY_COMMIT_QUERIES = 2
EVALUATION_OPERATIONS = ("dispatch or evaluation", "host wait or scalar read")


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
            r"https?://arxiv\.org/abs/(\d{4}\.\d{4,5})v([1-9][0-9]{0,2})",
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
        version = f"{match[1]}v{match[2]}"
        url = "https://arxiv.org/abs/" + version
        rows.append(
            {
                "id": fingerprint(["arxiv", match[1]])[:32],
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
    for item in parsed["items"][:8]:
        if not isinstance(item, dict):
            continue
        repository = item.get("repository")
        if not isinstance(repository, dict) or str(repository.get("full_name", "")).lower() != repo.lower():
            continue
        sha = item.get("sha")
        if not isinstance(sha, str) or not re.fullmatch("[a-f0-9]{40}", sha):
            continue
        data = item.get("commit", {})
        if not isinstance(data, dict):
            continue
        raw_message = data.get("message")
        message = raw_message.splitlines() if isinstance(raw_message, str) else []
        if (
            not message
            or not _plain(message[0], 220)
            or MAINTENANCE.search(message[0])
            or not re.search(
                f"{TOPIC_MATCH[mechanism]}|{IMPLEMENTATION_MATCH[mechanism]}",
                _plain(raw_message, 4500),
                re.IGNORECASE,
            )
        ):
            continue
        author = data.get("author")
        if not isinstance(author, dict):
            author = {}
        url = f"https://github.com/{repo}/commit/{sha}"
        rows.append(
            {
                "id": fingerprint(["git", sha])[:32],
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
    return rows[:MAX_SOURCES]


def _documentation_rows(body, mechanism):
    text = _plain(body, 16 * 1024)
    if not all(
        term in text for term in ("Lazy Evaluation", "When to Evaluate", "array.item", "compute graph")
    ):
        raise ScienceError("The official MLX reference did not describe lazy evaluation as expected.")
    return [
        {
            "id": fingerprint([MLX_REPO, MLX_DOC_REVISION, MLX_DOC_PATH])[:32],
            "kind": "official documentation",
            "mechanism": mechanism,
            "title": "MLX Lazy Evaluation",
            "url": f"https://github.com/{MLX_REPO}/blob/{MLX_DOC_REVISION}/{MLX_DOC_PATH}#L64",
            "version": MLX_DOC_REVISION,
            "publisher": MLX_REPO,
            "section": "When to Evaluate",
            "authors": ["MLX maintainers"],
            "summary": "MLX builds graphs lazily. Forced evaluation has a fixed cost, while very large graphs carry their own overhead. Reading a scalar on the host can trigger evaluation.",
            "license": "See the upstream repository at this release.",
            "applicability": "Use this MLX API behavior to locate evaluation boundaries. Measure host dependencies, graph growth and output parity on the registered runtime.",
            "content_digest": hashlib.sha256(body.encode()).hexdigest(),
        }
    ]


@dataclass(frozen=True)
class SearchRequest:
    mechanism: str
    publisher: str
    host: str
    path: str
    terms: str
    strategy: str
    kind: str


def _paper_request(topic, *, alternate=False):
    phrases = (ALTERNATE_PHRASES if alternate else PHRASES)[topic]
    path = "/api/query?" + urlencode(
        {"search_query": _query(phrases), "start": 0, "max_results": 8, "sortBy": "relevance"}
    )
    return SearchRequest(
        topic,
        "arXiv",
        ARXIV_HOST,
        path,
        ", ".join(phrases) if alternate else TOPICS[topic][0],
        "alternate terminology" if alternate else "relevance",
        "primary paper",
    )


def _commit_request(topic, repo):
    terms = MLX_SEARCH_TERMS[topic] if repo == MLX_REPO else TOPICS[topic][1]
    path = "/search/commits?" + urlencode({"q": f"repo:{repo} {terms}", "per_page": 8})
    strategy = "MLX upstream commits" if repo == MLX_REPO else "upstream commits"
    return SearchRequest(topic, repo, "api.github.com", path, terms, strategy, "upstream change")


def _search_plan(topics, adapter, depth, budget, operation):
    repo = REPOSITORIES.get(adapter, MLX_REPO)
    seeds = [source for topic in topics for source in (_paper_request(topic), _commit_request(topic, repo))]
    if depth == "standard":
        return seeds, []
    seed_count = 2 if budget <= 4 else 4
    follow_ups = seeds[seed_count:] + [_paper_request(topic, alternate=True) for topic in topics[:2]]
    if repo != MLX_REPO:
        follow_ups.extend(_commit_request(topic, MLX_REPO) for topic in topics)
    documentation_topic = (
        topics[0]
        if operation in EVALUATION_OPERATIONS
        else "synchronization"
        if "synchronization" in topics
        else None
    )
    if documentation_topic:
        follow_ups.append(
            SearchRequest(
                documentation_topic,
                MLX_REPO,
                "raw.githubusercontent.com",
                f"/{MLX_REPO}/{MLX_DOC_REVISION}/{MLX_DOC_PATH}",
                "MLX evaluation boundaries",
                "official documentation",
                "official documentation",
            )
        )
    return seeds[:seed_count], follow_ups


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
    source_section = (
        "cited source section"
        if row["kind"] == "official documentation"
        else "cited abstract or commit message"
    )
    return {
        "hardware_mentioned": hardware,
        "comparison_dimensions": dimensions,
        "scope": f"Extracted from the {source_section}. Check hardware and evaluation conditions before drawing conclusions.",
    }


OBJECTIVE_DIMENSIONS = {
    "decode_tps": {"throughput", "token latency", "acceptance"},
    "prefill_tps": {"throughput", "context length", "batch size or concurrency"},
    "peak_memory_bytes": {"memory", "precision"},
    "ttft_ms": {"token latency", "context length"},
}


def _rank(row, adapter, objective):
    transfer = row["transfer"]
    dimensions = transfer["comparison_dimensions"]
    hardware = transfer["hardware_mentioned"]
    repositories = row.get("repositories", [])
    signals = []
    score = 0
    if row["kind"] == "official documentation":
        score += 4
        signals.append("Official MLX behavior")
    if REPOSITORIES.get(adapter) in repositories:
        score += 4
        signals.append("Selected engine upstream")
    elif MLX_REPO in repositories:
        score += 3
        signals.append("MLX dependency upstream")
    if "Apple Silicon / Metal" in hardware:
        score += 3
        signals.append("Apple Silicon or Metal mentioned")
    aligned = OBJECTIVE_DIMENSIONS.get(objective, set()).intersection(dimensions)
    if aligned:
        score += min(3, len(aligned) * 2)
        signals.append("Comparison terms for the selected metric: " + ", ".join(sorted(aligned)))
    if dimensions:
        score += 1
        signals.append("Mentions comparison conditions")
    return {"score": score, "signals": signals}


def _record_source(seen, row, depth, adapter, objective):
    ident = row["id"]
    previous = seen.get(ident)
    same_paper = row["kind"] == "primary paper"
    retained = previous
    if previous is None or (
        same_paper and int(row["version"].rsplit("v", 1)[1]) > int(previous["version"].rsplit("v", 1)[1])
    ):
        retained = row
        retained.update(
            retrieved_at=datetime.now(UTC).isoformat(),
            authority="External research; local validation pending.",
        )
    associations = previous["mechanisms"] if previous else []
    retained["mechanisms"] = list(dict.fromkeys([*associations, row["mechanism"]]))
    if same_paper:
        revisions = previous["versions"] if previous else []
        retained["versions"] = list(dict.fromkeys([*revisions, row["version"]]))
    elif row["kind"] == "upstream change":
        publishers = previous["repositories"] if previous else []
        retained["repositories"] = list(dict.fromkeys([*publishers, row["publisher"]]))
    if depth == "deep":
        retained["transfer"] = _transfer(retained)
        retained["ranking"] = _rank(retained, adapter, objective)
    seen[ident] = retained


def _available_requests(pool, paper_slots, empty_commits):
    return [
        request
        for request in pool
        if (request.kind != "primary paper" or paper_slots > 0)
        and (
            request.kind != "upstream change" or empty_commits[request.publisher] < MAX_EMPTY_COMMIT_QUERIES
        )
    ]


def _next_request(pool, seen, attempts, failures, empty_commits, topics):
    arxiv_ready = time.monotonic() >= _arxiv_next_request
    weak_upstream = any(count >= MAX_EMPTY_COMMIT_QUERIES for count in empty_commits.values())

    def value(request):
        related = [row for row in seen.values() if request.mechanism in row["mechanisms"]]
        related_kind = [row for row in related if row["kind"] == request.kind]
        compares_papers = (
            weak_upstream and request.strategy == "alternate terminology" and bool(related_kind)
        )
        if request.kind == "official documentation":
            score, reason = 4, "Check MLX evaluation semantics in official documentation."
        elif compares_papers:
            score, reason = (
                2,
                "Compare additional papers after upstream searches found no matching changes.",
            )
        elif not related_kind:
            score, reason = 2, "Fill missing paper or implementation evidence for this topic."
        elif request.publisher != "arXiv" and not any(
            request.publisher in row.get("repositories", []) for row in related_kind
        ):
            score, reason = 1, "Look for implementation context from a second upstream."
        else:
            score, reason = 0, "Look for additional primary evidence beyond the first results."
        can_send = request.host != ARXIV_HOST or arxiv_ready
        failures_on_route = failures[request.host] + empty_commits[request.publisher]
        return (
            score - min(2, failures_on_route),
            can_send,
            compares_papers,
            -attempts[request.mechanism],
            -topics.index(request.mechanism),
        ), reason

    chosen = max(pool, key=lambda request: value(request)[0])
    return chosen, value(chosen)[1]


@contextmanager
def _request_slot(host, before_request):
    global _arxiv_next_request
    if host != ARXIV_HOST:
        if before_request is not None:
            before_request()
        yield
        return
    with _arxiv_lock:
        delay = _arxiv_next_request - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        if before_request is not None:
            before_request()
        _arxiv_next_request = time.monotonic() + ARXIV_SPACING
        yield


def discover_sources(
    mechanisms,
    *,
    enabled=False,
    max_calls=2,
    adapter="mlxl3",
    depth="standard",
    objective=None,
    operation=None,
    checkpoint=None,
    before_request=None,
):
    """Search primary sources and use remaining calls where the seed results leave gaps."""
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
    if depth == "deep":
        topics = topics[:3]
    seeds, follow_ups = _search_plan(topics, adapter, depth, max_calls, operation)
    total = min(max_calls, len(seeds) + len(follow_ups))
    paper_slots = min(4, (max_calls + 1) // 2)
    seen: dict[str, dict] = {}
    attempts: Counter[str] = Counter()
    failures: Counter[str] = Counter()
    empty_commits: Counter[str] = Counter()
    while report["calls"] < total:
        if seeds:
            request, purpose = seeds.pop(0), "Search a priority topic for primary evidence."
        else:
            available = _available_requests(follow_ups, paper_slots, empty_commits)
            papers = [request for request in available if request.kind == "primary paper"]
            if min(len(papers), paper_slots) >= total - report["calls"] and not any(
                request.kind == "official documentation" for request in available
            ):
                available = papers
            request, purpose = _next_request(available, seen, attempts, failures, empty_commits, topics)
            follow_ups.remove(request)
        mechanism, publisher = request.mechanism, request.publisher
        item: dict = {
            "publisher": publisher,
            "mechanism": mechanism,
            "terms": request.terms,
            "strategy": request.strategy,
            "purpose": purpose,
            "matched_source_ids": [],
            "matched_versions": {},
        }
        with _request_slot(request.host, before_request):
            report["calls"] += 1
            attempts[mechanism] += 1
            report["queries"].append(item)
            try:
                body = connectors._read(
                    http.client.HTTPSConnection(request.host, timeout=4),
                    "GET",
                    request.path,
                    None,
                    connectors.MAX_FETCH,
                )
                if request.kind == "primary paper":
                    rows = _paper_rows(body, mechanism)
                elif request.kind == "official documentation":
                    rows = _documentation_rows(body, mechanism)
                else:
                    rows = _commit_rows(body, mechanism, publisher)
                for row in rows:
                    if row["id"] not in item["matched_versions"]:
                        item["matched_source_ids"].append(row["id"])
                        item["matched_versions"][row["id"]] = []
                    versions = item["matched_versions"][row["id"]]
                    if row["version"] not in versions:
                        versions.append(row["version"])
                    _record_source(seen, row, depth, adapter, objective)
            except (OSError, ValueError, KeyError, TypeError, AttributeError, ET.ParseError):
                failures[request.host] += 1
                report["errors"].append(
                    {
                        "publisher": publisher,
                        "mechanism": mechanism,
                        "reason": "The primary source could not be retrieved or validated within the request limit.",
                    }
                )
        if depth == "deep":
            if request.kind == "primary paper":
                paper_slots -= 1
            elif request.kind == "upstream change":
                empty_commits[publisher] = 0 if item["matched_source_ids"] else empty_commits[publisher] + 1
            remaining = _available_requests(seeds + follow_ups, paper_slots, empty_commits)
            available_papers = sum(request.kind == "primary paper" for request in remaining)
            reachable = len(remaining) - max(0, available_papers - paper_slots)
            total = min(total, report["calls"] + reachable)
        report["sources"] = (
            sorted(seen.values(), key=lambda row: -row["ranking"]["score"])
            if depth == "deep"
            else list(seen.values())
        )
        report["progress"] = {
            "stage": "public_query",
            "completed": report["calls"],
            "total": total,
            "detail": f"{publisher}, {mechanism}: retrieved {len(item['matched_source_ids'])} matching references.",
        }
        if checkpoint is not None:
            checkpoint("public_query", deepcopy(report))
    return report
