"""One revision-calibrated source experiment on the measured greedy MLX-LM path."""

from __future__ import annotations

import difflib
import hashlib
import json
import math
from pathlib import Path

from . import connectors
from .planner import fingerprint
from .snapshots import ScienceError, _out, _owned, git, validate_patch

TARGET = "mlx_lm/generate.py"
CALIBRATED_BLOB = "ff8aad64376b77b8aa9f0f52feaf4b8f456dbd1e"
GUARD = "            if n % 256 == 0:"
REPLACEMENTS = ("            if n > 0 and n % 256 == 0:", "            if n != 0 and n % 256 == 0:")


def _diff(source, old, replacement):
    lines = source.splitlines(keepends=True)
    changed = lines.copy()
    changed[old] = replacement + "\n"
    before, after = "a/" + TARGET, "b/" + TARGET
    return (
        "diff --git "
        + before
        + " "
        + after
        + "\n"
        + "".join(difflib.unified_diff(lines, changed, fromfile=before, tofile=after, n=2))
    )


def _provider_diff(provider, source, old, evidence_id):
    if provider.get("enabled") is not True or provider.get("share_excerpt") is not True:
        raise ScienceError("Enable local patch drafting and explicitly approve the bounded source excerpt.")
    endpoint = connectors._local_connection(provider.get("endpoint", ""), provider.get("model", ""))
    start = old - 2
    excerpt = "".join(source.splitlines(keepends=True)[start : old + 3])
    inputs = {
        "path": TARGET,
        "line_start": start + 1,
        "excerpt": excerpt,
        "evidence_id": evidence_id,
        "allowed_replacement_lines": list(REPLACEMENTS),
    }
    payload = {
        "model": provider["model"],
        "temperature": 0,
        "stream": False,
        "max_tokens": 384,
        "messages": [
            {
                "role": "system",
                "content": "Suggest a unified Git diff for this five-line source excerpt. Replace only the allocator guard with an allowed replacement line. Use two context lines on each side, include diff --git and file headers, and preserve indentation. Return exactly a JSON object with patch and evidence_id.",
            },
            {"role": "user", "content": json.dumps(inputs)},
        ],
    }
    raw = connectors._read(
        endpoint, "POST", "/v1/chat/completions", json.dumps(payload).encode(), connectors.MAX_PROVIDER
    )
    try:
        reply = json.loads(json.loads(raw)["choices"][0]["message"]["content"])
        if set(reply) != {"patch", "evidence_id"} or reply["evidence_id"] != evidence_id:
            raise ValueError
        patch = reply["patch"]
        if not isinstance(patch, str) or len(patch) > 2048:
            raise ValueError
        patch = patch.rstrip("\n") + "\n"
        # With a single calibrated mechanism there are only two permitted AST-
        # equivalent edits. The provider cannot enlarge the execution scope.
        if patch not in {_diff(source, old, line) for line in REPLACEMENTS}:
            raise ValueError
    except (TypeError, ValueError, KeyError, IndexError) as exc:
        raise ScienceError(
            "Provider diff did not match the exact evidence, approved lines and patch scope."
        ) from exc
    return patch


def source_proposal(snapshot, scope, *, evidence=(), provider=None):
    """Draft an export-only proposal after native timing demonstrates a resumed decode stream."""
    rate = scope.get("metrics", {}).get("decode_tps")
    if (
        not snapshot
        or scope.get("adapter") != "mlx-lm"
        or not scope.get("run_id")
        or not scope.get("workload_id")
        or type(rate) not in {float, int}
        or not math.isfinite(rate)
        or rate <= 0
    ):
        return None
    _, snapshot = _owned(Path(snapshot["repository"]).parent.parent.parent, snapshot)
    repo = snapshot["repository"]
    base = snapshot["commit"]
    blob = _out(repo, "rev-parse", "--verify", base + ":" + TARGET, check=False)
    if blob != CALIBRATED_BLOB:
        return None
    data = git(repo, "cat-file", "blob", blob).stdout
    if hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest() != blob:
        raise ScienceError("The registered decode source no longer matches its Git blob.")
    source = data.decode()
    lines = source.splitlines()
    guards = [
        i
        for i, line in enumerate(lines)
        if line == GUARD
        and i > 0
        and i + 1 < len(lines)
        and lines[i - 1].strip() == "yield y.item(), logprobs"
        and lines[i + 1].strip() == "mx.clear_cache()"
    ]
    if len(guards) != 1:
        return None
    old = guards[0]
    anchor_id = fingerprint([base, blob, TARGET, old + 1, old + 2])[:32]
    upstream = snapshot.get("upstream")
    if base == "44b42cc137763309b0662284ce12d7a95b8c5d99":
        upstream = "https://github.com/ml-explore/mlx-lm"
    anchor = {
        "id": anchor_id,
        "commit": base,
        "blob": blob,
        "path": TARGET,
        "symbol": "generate_step",
        "line_start": old + 1,
        "line_end": old + 2,
        "url": f"{upstream}/blob/{base}/{TARGET}#L{old + 1}-L{old + 2}" if upstream else None,
    }
    inputs = [
        anchor_id,
        scope["run_id"],
        *[
            item["id"]
            for item in evidence
            if item.get("id")
            and item.get("blob") == blob
            and (item.get("line_start") or 0) <= old + 1 <= (item.get("line_end") or 0)
        ],
    ]
    patch = (
        _provider_diff(provider, source, old, anchor_id)
        if provider is not None
        else _diff(source, old, REPLACEMENTS[0])
    )
    validate_patch(patch, [TARGET])
    mechanism = "Defer allocator-cache clearing after the first yielded token."
    return {
        "kind": "source",
        "patch": patch,
        "allowed_paths": [TARGET],
        "base": base,
        "anchor": anchor,
        "evidence_ids": list(dict.fromkeys(inputs)),
        "mechanism": mechanism,
        "signature": fingerprint(["skip-initial-clear-v1", blob, scope["run_id"], scope["workload_id"]]),
        "rationale": "The calibrated greedy decode stream resumes after the first token and clears cached allocations at n=0. Measure whether preserving those allocations benefits the following decode steps.",
        "guardrails": "Retaining cached allocations may increase memory pressure. Check allocator peak, cached bytes, host memory and TTFT on every case.",
        "validation": "Use fresh same-policy control and candidate blocks, verify exact greedy tokens and stops, and test short, held-out and sustained outputs crossing the 256-token guard.",
        "cost": "One scoped source build and smoke comparison per side before any performance confirmation.",
        "expected_direction": "Potentially higher decode throughput; effect and memory trade-off are unmeasured.",
        "provenance": "local provider scoped draft"
        if provider is not None
        else "offline calibrated source recipe",
        "execution": "review_only",
        "status": "awaiting_approval",
    }
