"""Finite recipe search scoped to the immutable experiment identity."""

from __future__ import annotations

import hashlib
import json
import math

PREFILL_STEPS = (128, 256, 512, 1024, 2048, 4096)


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def propose(adapter, scope, history=(), evidence=()):
    """Return scored, auditable candidates including suppressed suggestions.

    The caller freezes the scope and stores each attempted signature with its
    verdict. Scope can include metrics, effective_config, and capability data.
    """
    if adapter not in {"fixture", "mlx-lm", "mlxl3"}:
        return []
    config = scope.get("effective_config", {})
    default = config.get("prefill_step_size", 2048)
    approved = scope.get("allowed_prefill_steps", None if adapter == "mlxl3" else PREFILL_STEPS)
    if not approved:
        return []
    allowed = [v for v in PREFILL_STEPS if v in approved]
    identities = {
        k: scope[k]
        for k in (
            "commit",
            "tree",
            "engine_id",
            "model_id",
            "hardware_id",
            "hardware",
            "objective",
            "workload_id",
            "run_id",
            "validation_version",
            "policy",
        )
        if k in scope
    }
    scope_id = fingerprint([adapter, identities, config])
    previous = {item["signature"]: item for item in history if item.get("signature")}
    selected = [
        item
        for item in evidence
        if "prefill" in str(item.get("mechanisms", "")).lower()
        or "prefill" in str(item.get("symbol", "")).lower()
    ]
    inputs = [str(item["id"]) for item in selected[:5] if item.get("id")]
    metrics = scope.get("metrics") or {}
    high_memory = bool(
        metrics.get("peak_memory_bytes")
        and scope.get("max_peak_memory_bytes")
        and metrics["peak_memory_bytes"] > 0.8 * scope["max_peak_memory_bytes"]
    )
    ranked = []
    for value in allowed:
        delta = {"prefill_step_size": value}
        signature = fingerprint([scope_id, delta])
        prior = previous.get(signature)
        eligible = not prior and value != default
        reason = (
            "Already the effective baseline configuration."
            if value == default
            else f"Previously attempted in this scope ({prior.get('verdict', 'recorded outcome')})."
            if prior
            else None
        )
        # Favor one doubling/halving first and search around a beneficial
        # comparison. Exact duplicates stay suppressed after failed attempts.
        distance = abs(math.log2(value / default)) if default in PREFILL_STEPS else 1.0
        score = 10 - distance + (0.7 if high_memory and value < default else 0.0)
        rationale = "Nearest supported scheduling change to the current baseline."
        if high_memory and value < default:
            rationale = "Peak allocation is near the memory ceiling; test a smaller prefill step."
        for prior_item in previous.values():
            old = (prior_item.get("delta") or {}).get("prefill_step_size")
            if prior_item.get("scope_id") != scope_id or old not in PREFILL_STEPS:
                continue
            if (
                prior_item.get("verdict") in {"validated improvement", "promising"}
                and abs(math.log2(old / value)) == 1
            ):
                score += 1.5
                rationale = "An adjacent step was promising under the same workload and validation policy."
        ranked.append(
            {
                "kind": "configuration",
                "signature": signature,
                "scope_id": scope_id,
                "delta": delta,
                "parameter": "prefill_step_size",
                "mechanism": "Change prompt chunking and the number of prefill dispatches.",
                "rationale": rationale,
                "score": round(score, 3),
                "eligible": eligible,
                "reason": reason,
                "evidence_ids": inputs,
                "baseline_run_id": scope.get("run_id"),
                "prior_attempt": prior.get("id") if prior else None,
                "required_capabilities": ["prefill_step_size", "greedy token identity"],
                "expected_direction": "Test higher prefill throughput within the declared TTFT and memory limits.",
                "failure_mode": "Short prompts may fit in one step; smaller chunks can add dispatch overhead.",
                "validation": "Compare fresh interleaved blocks, exact greedy token IDs, stopping behavior and held-out prompts.",
                "cost": "Two-sided screening followed by fresh confirmation when warranted.",
            }
        )
    return sorted(
        ranked, key=lambda item: (not item["eligible"], -item["score"], item["delta"]["prefill_step_size"])
    )
