"""Preregistered paired, case-level comparison of fresh measurement blocks."""

from __future__ import annotations

import math
import random
import statistics
from collections import defaultdict
from typing import Any

from .snapshots import ScienceError

UNITS = {
    "decode_tps": "tokens/s",
    "prefill_tps": "tokens/s",
    "ttft_ms": "ms",
    "load_ms": "ms",
    "total_ms": "ms",
    "peak_memory_bytes": "bytes",
}
DEFAULT: dict[str, Any] = {
    "metric": "decode_tps",
    "direction": "higher",
    "minimum_effect_pct": 5.0,
    "max_ttft_increase_pct": 3.0,
    "max_memory_increase_pct": 2.0,
    "max_peak_memory_bytes": None,
    "min_pairs": 8,
    "required_cases": [],
    "held_out_cases": [],
    "seed": 1701,
}


def _number(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)


def paired_order(count, seed=1701):
    if type(count) is not int or not 1 <= count <= 128:
        raise ScienceError("Choose between 1 and 128 measurement pairs.")
    order = [("baseline", "candidate") if i % 2 == 0 else ("candidate", "baseline") for i in range(count)]
    random.Random(seed).shuffle(order)
    return order


def _percentile(sorted_values, quantile):
    index = (len(sorted_values) - 1) * quantile
    before = math.floor(index)
    after = math.ceil(index)
    return sorted_values[before] + (index - before) * (sorted_values[after] - sorted_values[before])


def _summary(values, direction, seed):
    if not values:
        return None
    base, changed = zip(*values)
    diffs = [c - b for b, c in values]
    relative = [direction * 100 * ((c - b) / b) for b, c in values]
    ci = None
    if len(values) >= 4:
        rng = random.Random(seed)
        draws = sorted(statistics.median(rng.choices(relative, k=len(values))) for _ in range(1000))
        ci = [_percentile(draws, 0.025), _percentile(draws, 0.975)]
    return {
        "n": len(values),
        "baseline": statistics.median(base),
        "candidate": statistics.median(changed),
        "absolute_change": statistics.median(diffs),
        "effect_pct": statistics.median(relative),
        "interval_pct": ci,
        "paired_effects_pct": relative,
    }


def _quality(side, *, allow_token_digests=False):
    evidence = side.get("quality", side)
    tokens = evidence.get("token_ids")
    reason = evidence.get("stop_reason") or evidence.get("finish_reason")
    count = evidence.get("generated_tokens", len(tokens) if isinstance(tokens, list) else None)
    if allow_token_digests and tokens is None and (token_digest := evidence.get("ordered_token_digest")):
        if type(count) is not int or count < 1 or not isinstance(reason, str) or not reason:
            return "missing", None
        if (
            evidence.get("fallback")
            or evidence.get("unexpected_fallback")
            or evidence.get("parity") is False
        ):
            return "failed", None
        return "ok", (token_digest, count, reason)
    if not isinstance(tokens, list) or not tokens or not isinstance(reason, str) or not reason:
        return "missing", None
    if any(type(token) is not int or token < 0 for token in tokens) or count != len(tokens):
        return "failed", None
    if evidence.get("fallback") or evidence.get("unexpected_fallback") or evidence.get("parity") is False:
        return "failed", None
    return "ok", (tokens, reason)


def _config(plan):
    result = dict(DEFAULT)
    if plan:
        if set(plan) - set(DEFAULT):
            raise ScienceError("The comparison plan contains unsupported gates or fields.")
        result.update(plan)
    if result["metric"] not in UNITS or result["direction"] not in {"higher", "lower"}:
        raise ScienceError("Select a supported metric and comparison direction.")
    for field in ("minimum_effect_pct", "max_ttft_increase_pct", "max_memory_increase_pct"):
        if not _number(result[field]) or result[field] < 0:
            raise ScienceError("Each comparison threshold must be finite and nonnegative.")
    peak = result["max_peak_memory_bytes"]
    if peak is not None and (not _number(peak) or peak <= 0):
        raise ScienceError("The hard memory limit must be positive.")
    if type(result["min_pairs"]) is not int or not 8 <= result["min_pairs"] <= 128:
        raise ScienceError("Confirmation requires between 8 and 128 fresh pairs per case.")
    if type(result["seed"]) is not int:
        raise ScienceError("An integer bootstrap seed is required.")
    for field in ("required_cases", "held_out_cases"):
        if not isinstance(result[field], list) or not all(isinstance(x, str) and x for x in result[field]):
            raise ScienceError("Case lists must contain workload case names.")
    return result


def _signature(side, pair):
    return side.get("identity") or pair.get("identity")


def compare(pairs, plan=None, phase="confirmation", *, allow_token_digests=False):
    plan = _config(plan)
    if phase not in {"screening", "confirmation"}:
        raise ScienceError("Choose screening or confirmation.")
    if len(pairs) > 2048:
        raise ScienceError("Maximum of 2048 measurement blocks per decision.")
    by_case = defaultdict(list)
    for p in pairs:
        by_case[str(p.get("case", "default"))].append(p)
    cases = []
    reasons = []
    failed = mismatch = incomplete = missing_quality = False
    any_regression = any_guard_failure = False
    all_improved = all_equivalent = True
    seen_ids = set()
    signatures: dict[str, object] = {}
    selection = set(plan["required_cases"]) | set(plan["held_out_cases"]) | set(by_case)
    if not selection:
        incomplete = True
        reasons.append("No paired measurements are available.")
    if phase == "confirmation" and not plan["held_out_cases"] and not any(p.get("held_out") for p in pairs):
        incomplete = True
        reasons.append("A fresh held-out workload is required for confirmation.")
    objective = plan["metric"]
    sign = 1 if plan["direction"] == "higher" else -1
    for name in sorted(selection):
        measures = defaultdict(list)
        invalid, valid = [], 0
        case_quality = "passed"
        for idx, p in enumerate(by_case[name]):
            if p.get("valid", True) is not True:
                invalid.append(
                    {"index": idx, "reason": str(p.get("reason", "Invalidated before scoring."))}
                )
                continue
            b, c = p.get("baseline") or {}, p.get("candidate") or {}
            bs, cs = _signature(b, p), _signature(c, p)
            if bs and cs and (bs != cs or (name in signatures and signatures[name] != bs)):
                mismatch = True
                invalid.append({"index": idx, "reason": "Workload or measurement identity changed."})
                continue
            if not bs or not cs:
                incomplete = True
                reasons.append(f"{name}: missing comparable measurement identity.")
            else:
                signatures[name] = bs
            valid += 1
            for s in (b, c):
                rid = s.get("run_id")
                if rid and rid in seen_ids:
                    mismatch = True
                    reasons.append(f"{name}: reused a measurement run ID.")
                if rid:
                    seen_ids.add(rid)
                if not (rid or s.get("artifact_sha256") or s.get("artifact")):
                    incomplete = True
                    reasons.append(f"{name}: missing raw measurement reference.")
            bq, bv = _quality(b, allow_token_digests=allow_token_digests)
            cq, cv = _quality(c, allow_token_digests=allow_token_digests)
            if "failed" in (bq, cq) or (bv is not None and cv is not None and bv != cv):
                failed = True
                case_quality = "failed"
                reasons.append(f"{name}: greedy token IDs, length, stopping behavior or fallback diverged.")
            elif "missing" in (bq, cq):
                incomplete = missing_quality = True
                if case_quality != "failed":
                    case_quality = "unavailable"
                reasons.append(f"{name}: greedy token IDs or stopping evidence unavailable.")
            for metric in dict.fromkeys((objective, "peak_memory_bytes", "ttft_ms")):
                x, y = b.get("metrics", b).get(metric), c.get("metrics", c).get(metric)
                if not _number(x) or not _number(y) or x <= 0 or y < 0:
                    incomplete = True
                    reasons.append(f"{name}: missing or invalid {metric} sample.")
                    continue
                measures[metric].append((x, y))
                if (
                    metric == "peak_memory_bytes"
                    and plan["max_peak_memory_bytes"] is not None
                    and max(x, y) > plan["max_peak_memory_bytes"]
                ):
                    any_guard_failure = True
                    reasons.append(f"{name}: exceeded the absolute peak memory limit.")
        count = plan["min_pairs"] if phase == "confirmation" else 2
        if valid < count:
            incomplete = True
            reasons.append(f"{name}: {valid} valid pairs, {count} required.")
        effect = _summary(measures[objective], sign, plan["seed"])
        guards = {}
        guard_pass = True
        for metric, threshold in (
            ("peak_memory_bytes", plan["max_memory_increase_pct"]),
            ("ttft_ms", plan["max_ttft_increase_pct"]),
        ):
            guard = _summary(measures[metric], 1, plan["seed"])
            guards[metric] = {"allowed_increase_pct": threshold, "samples": guard, "unit": UNITS[metric]}
            if guard:
                bounds = guard["interval_pct"]
                if guard["effect_pct"] > threshold and (
                    phase == "screening" or (bounds and bounds[0] > threshold)
                ):
                    any_guard_failure = True
                    reasons.append(f"{name}: {metric} increase exceeded its guardrail.")
                if phase == "confirmation" and (not bounds or bounds[1] > threshold):
                    guard_pass = False
                    reasons.append(f"{name}: {metric} guardrail has not cleared its uncertainty bound.")
        floor = plan["minimum_effect_pct"]
        bounds = effect["interval_pct"] if effect else None
        if effect and bounds and bounds[1] < -floor:
            any_regression = True
            reasons.append(f"{name}: the paired interval indicates a practical regression.")
        threshold_value = (
            bounds[0]
            if phase == "confirmation" and bounds
            else (effect["effect_pct"] if phase == "screening" and effect else None)
        )
        if threshold_value is None or threshold_value <= floor or not guard_pass:
            all_improved = False
        if not bounds or bounds[0] < -floor or bounds[1] > floor or not guard_pass:
            all_equivalent = False
        cases.append(
            {
                "case": name,
                "valid_pairs": valid,
                "invalid_pairs": invalid,
                "objective": effect,
                "unit": UNITS[objective],
                "guards": guards,
                "quality": case_quality,
                "held_out": name in plan["held_out_cases"] or any(p.get("held_out") for p in by_case[name]),
            }
        )
    if failed:
        verdict = "validation failed"
    elif mismatch:
        verdict = "incomparable"
    elif any_guard_failure:
        verdict = "trade-off"
    elif any_regression:
        verdict = "regression"
    elif incomplete:
        verdict = "incomplete"
    elif all_improved:
        verdict = "validated improvement" if phase == "confirmation" else "promising"
        reasons.append("The primary objective and guardrails passed for every required case.")
    elif all_equivalent:
        verdict = "equivalent within tested bounds" if phase == "confirmation" else "inconclusive"
    else:
        verdict = "inconclusive"
        reasons.append(
            "The paired evidence does not resolve the practical effect and guardrail thresholds."
        )
    return {
        "version": 1,
        "phase": phase,
        "plan": plan,
        "metric": objective,
        "direction": plan["direction"],
        "unit": UNITS[objective],
        "verdict": verdict,
        "reasons": list(dict.fromkeys(reasons)),
        "cases": cases,
        "quality": "failed" if failed else "unavailable" if missing_quality or not pairs else "passed",
        "uncertainty": "95% percentile interval, 1000 seeded paired bootstrap resamples of the median percent effect.",
    }
