"""Describe the highest-ranked eligible experiment alongside its measured baseline."""

from __future__ import annotations

import math
from urllib.parse import urlsplit

# Display copy for the deterministic experiments. Provider-authored and unrecognized
# proposals retain their own intervention and validation language.
TOPICS = {
    "expert_streaming": (
        "Test reading the same expert weights only once",
        "Combine repeated requests for the same missing model weights while keeping tokens in their original order.",
        "Count repeated reads and the time spent waiting for them on short and long generations.",
    ),
    "quantized_matmul": (
        "Test a faster way to multiply the most common matrix shape",
        "Try a different way of dividing the most frequent matrix multiplication across the GPU. Keep the existing path for all other shapes.",
        "Record which matrix shapes run most often, then time the selected shape and its neighbors.",
    ),
    "attention": (
        "Test reusing the attention mask for equal prompt shapes",
        "Keep the mask that tells attention which earlier tokens are visible and reuse it if the same shape occurs again.",
        "Count mask allocations and compare cold and repeated prompts of the same length, including a short final block.",
    ),
    "cache_growth": (
        "Test growing the token cache once at a measured boundary",
        "Reserve enough space for the next observed context boundary to avoid repeatedly copying earlier tokens’ cached values.",
        "Measure copies and peak memory just below, at and above that boundary.",
    ),
    "speculation": (
        "Test reusing state for accepted draft tokens",
        "When the verifier rejects part of a token group, keep the state for the accepted prefix.",
        "Compare groups with zero, partial and full acceptance. Check the next tokens after each rollback.",
    ),
    "verifier_staging": (
        "Test reusing the verifier’s input buffer",
        "Keep a temporary input buffer for the most common number of tokens the verifier checks at once.",
        "Count allocations and copied bytes for each group size. Repeat on prompts with high and low acceptance.",
    ),
    "allocator": (
        "Test clearing cached memory less often",
        "If clearing cached memory interrupts generation, defer one clear until the end of the token group.",
        "Measure time spent clearing memory and record both live and cached bytes between tokens.",
    ),
    "prefill": (
        "Test a prompt chunk size that avoids a short final step",
        "Process the prompt in chunks sized to avoid sending a small remainder to the device on its own.",
        "Count prompt-processing steps just below, at and above the chunk boundary. Measure time to first token.",
    ),
    "synchronization": (
        "Test doing independent work before waiting for the device",
        "Schedule the next independent task before the CPU waits for a device result.",
        "Trace the wait and the first instruction that needs its value. Compare the time between generated tokens.",
    ),
    "state_update": (
        "Test reusing a buffer between token steps",
        "Reuse temporary storage when consecutive steps have the same shape and the previous state is no longer using it.",
        "Count allocations and state copies. Check the next tokens after normal steps, padding and rollback.",
    ),
    "device_evaluation": (
        "Test requesting GPU results only when needed",
        "If the next step can run independently, let the GPU continue and request the result when the engine first needs it.",
        "Trace when the engine requests the result and when it first uses it. Compare the original and delayed calls.",
    ),
    "scratch_storage": (
        "Test reusing temporary memory across repeated calls",
        "Keep temporary storage within one request when consecutive calls need the same amount of space.",
        "Count allocations by size and check whether any two calls need the same buffer at the same time.",
    ),
    "buffer_copy": (
        "Test reading an existing buffer without copying it",
        "Let the next operation read the original buffer when its layout and lifetime allow it.",
        "Measure copied bytes and check whether downstream code changes the data or needs a different layout.",
    ),
}
SITE_TITLES = {
    "Test the placement of a device evaluation in ": "device_evaluation",
    "Reuse shape-stable scratch storage in ": "scratch_storage",
    "Avoid a repeated buffer materialization in ": "buffer_copy",
    "Isolate a host synchronization boundary in ": "synchronization",
}
METRICS = {
    "decode_tps": ("generation rate", "tokens per second"),
    "prefill_tps": ("prompt-processing rate", "tokens per second"),
    "ttft_ms": ("time to first token", "ms"),
}


def _number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _copy(row):
    title = row.get("title") or ""
    experiment = row["experiment"]
    key = None
    if row.get("provenance") == "Pinned function body, exact operation and scoped baseline":
        key = next((key for prefix, key in SITE_TITLES.items() if title.startswith(prefix)), None)
    elif row.get("provenance") == "offline source and measurement analysis":
        # Match the intervention itself for earlier reports and avoid inventing
        # behavior for an unfamiliar implementation of the same mechanism.
        from .deep_research import REGIONS

        key = next(
            (r.key for r in REGIONS if r.key == row.get("mechanism") and experiment == r.change), None
        )
        if row.get("mechanism") == "speculation" and experiment.startswith("Reuse verifier input staging "):
            key = "verifier_staging"
    if key in TOPICS:
        return TOPICS[key]
    return (
        title if title.lower().startswith("test ") else "Test the proposed change",
        experiment,
        row.get("validation") or "Measure how often the operation runs and how much time it takes.",
    )


def _measured_observation(entry, baseline_id, artifacts):
    for o in entry.get("observations") or []:
        if (
            o.get("status") != "observed"
            or o.get("run_id") != baseline_id
            or (artifacts and o.get("artifact_sha256") not in artifacts)
        ):
            continue
        value = o.get("value")
        if o.get("source_field") in {"stats.mtp_acceptance", "stats.dflash_acceptance"} and isinstance(
            value, dict
        ):
            accepted, proposed, blocks = [value.get(k) for k in ("accepted", "proposed", "blocks")]
            if (
                type(accepted) is int
                and type(proposed) is int
                and type(blocks) is int
                and 0 <= accepted <= proposed
                and proposed
                and blocks > 0
            ):
                return (
                    f"The verifier accepted {accepted:,} of {proposed:,} draft tokens across {blocks:,} groups.",
                    o.get("id"),
                )
        if o.get("source_field") == "stats.cached_prompt_tokens" and type(value) is int and value >= 0:
            return f"The engine reused {value:,} cached prompt tokens.", o.get("id")
    return None, None


def _coverage(report, analysis):
    corpus = (analysis.get("coverage") or {}).get("revision_study") or {}
    fields: dict[str, int | bool] = {}
    files, tests = corpus.get("files_read"), corpus.get("test_files_read")
    if type(files) is int and type(tests) is int and 0 <= tests <= files:
        fields.update(source_files=files - tests, test_files=tests)
    comparisons = [
        ((row.get("trace") or {}).get("path_comparison") or {}).get("paths") or []
        for row in analysis.get("inventory") or []
    ]
    compared = [paths for paths in comparisons if len(paths) > 1]
    if compared:
        fields.update(
            mechanisms_compared=len(compared),
            paths_compared=len(
                {path.get("definition_id") or path["target"]["id"] for paths in compared for path in paths}
            ),
        )
    public = report.get("public") or {}
    if type(public.get("enabled")) is bool:
        fields["public_enabled"] = public["enabled"]
    if type(public.get("calls")) is int:
        fields["public_queries"] = public["calls"]
    if "sources" in public:
        fields["public_sources"] = len(public["sources"])
    return fields


def _reference_url(value):
    if not isinstance(value, str) or any(c.isspace() for c in value):
        return None
    try:
        parsed = urlsplit(value)
    except ValueError:
        return None
    return value if parsed.scheme == "https" and parsed.hostname and not parsed.username else None


def _references(report, chosen, entry):
    design = chosen.get("research_design") or {}
    anchors = {anchor["id"]: anchor for anchor in entry.get("anchors", []) if anchor.get("id")}
    refs = []
    seen = set()

    def cite(kind, anchor, note):
        if not anchor or anchor.get("id") in seen:
            return
        seen.add(anchor.get("id"))
        location = anchor.get("path") or anchor.get("symbol") or "Committed source"
        if anchor.get("line_start"):
            location += f":{anchor['line_start']}"
        refs.append(
            {"kind": kind, "label": location, "url": _reference_url(anchor.get("url")), "note": note}
        )

    cite("code", chosen["target"], "Selected operation in the pinned revision.")
    comparison = design.get("path_comparison") or {}
    for path in comparison.get("paths", [])[:3]:
        target = path.get("target")
        if target and target.get("id") != comparison.get("selected_target_id"):
            cite("code", target, "Compare this plausible path in the same capture.")
            break
    for ref in design.get("test_ids", [])[:1]:
        cite("test", anchors.get(ref), "Test reference associated with this implementation.")
    for ref in design.get("site_counterevidence_ids", [])[:1]:
        cite(
            "counterevidence",
            anchors.get(ref),
            "A historical negative result names this operation. Check its workload and revision.",
        )
    public = {source["id"]: source for source in (report.get("public") or {}).get("sources", [])}
    for row in chosen.get("literature_comparison", [])[:3]:
        source = public.get(row.get("source_id"))
        if source and source.get("title"):
            refs.append(
                {
                    "kind": "public",
                    "label": source["title"],
                    "url": _reference_url(source.get("url")),
                    "note": row.get("note") or row.get("applicability"),
                }
            )
    return refs


def summarize_result(report):
    """Return the same summary for new artifacts and read-only legacy reports."""
    baseline = report.get("baseline") or {}
    analysis = report.get("analysis") or {}
    run_id = baseline.get("id")
    completed = bool(run_id and baseline.get("status") == "completed")
    diagnosis = analysis.get("diagnosis") or {}
    metrics = baseline.get("metrics") or {}
    objective = report.get("objective", "decode_tps")
    observed: list[str] = []
    refs: list[str] = []
    summary: dict = {
        "headline": "No experiment selected",
        "observed": observed,
        "proposed": None,
        "why": None,
        "how_to_test": None,
        "baseline_id": run_id,
        "evidence_ids": refs,
        "hypothesis_signature": None,
        "coverage": _coverage(report, analysis),
        "references": [],
    }
    synthetic = (report.get("engine") or {}).get("adapter") == "fixture"
    if run_id:
        label = ("simulated " if synthetic else "") + ("baseline" if completed else "incomplete run")
        for metric in dict.fromkeys([objective, "decode_tps", "ttft_ms"]):
            value = metrics.get(metric)
            if metric in METRICS and _number(value):
                name, unit = METRICS[metric]
                observed.append(f"The {label} {name} was {value:,.1f} {unit}.")
                break

    generated = diagnosis.get("generated_tokens") if isinstance(diagnosis, dict) else None
    if run_id and type(generated) is int and generated >= 0:
        observed.append(f"The {'simulated ' if synthetic else ''}run generated {generated:,} tokens.")
    repeated = report.get("repeatability") or {}
    if len(repeated.get("runs", [])) >= 3 and repeated.get("metric") in METRICS:
        name, unit = METRICS[repeated["metric"]]
        observed.append(
            f"Across {len(repeated['runs'])} matching baselines, {name} ranged from "
            f"{repeated['minimum']:,.1f} to {repeated['maximum']:,.1f} {unit}."
        )
    if not completed:
        summary["headline"] = "A completed baseline is needed to select an experiment"
        return summary
    candidates = [
        h
        for h in analysis.get("hypotheses") or []
        if isinstance(h, dict)
        and h.get("status") in {"review only", "proposed"}
        and h.get("baseline_run_id") == run_id
        and isinstance(h.get("experiment"), str)
        and h.get("experiment")
        and isinstance(h.get("target"), dict)
        and h["target"].get("id")
    ]
    if not candidates:
        return summary
    chosen = max(
        candidates, key=lambda row: row["rank_score"] if _number(row.get("rank_score")) else float("-inf")
    )
    target = chosen["target"]
    mechanism = chosen.get("mechanism")
    entry: dict = next(
        (item for item in analysis.get("inventory") or [] if item.get("mechanism") == mechanism), {}
    )
    fact, obs_id = _measured_observation(entry, run_id, baseline.get("artifacts") or [])
    if fact:
        observed.append(fact)
        if obs_id:
            refs.append(obs_id)
    refs.append(target["id"])
    title, proposal, test = _copy(chosen)
    path = target.get("path")
    symbol = target.get("symbol")
    place = f"{path}:{target['line_start']}" if path and target.get("line_start") else path or symbol
    source = (
        f"The selected revision contains this operation at {place}."
        if place
        else "The analysis located the operation in the selected revision."
    )
    if fact and mechanism == "speculation":
        why = (
            "The verifier ran during this baseline, so the same workload can exercise the proposed change. "
            + source
        )
    elif fact and mechanism == "cache_growth":
        why = "The baseline recorded how many prompt tokens came from the cache. " + source
    elif (
        isinstance(diagnosis, dict)
        and chosen.get("phase") in {"decode", "prefill"}
        and diagnosis.get("priority_phase") == chosen["phase"]
        and diagnosis.get("phase_ms")
    ):
        phase = "generating tokens" if chosen["phase"] == "decode" else "processing the prompt"
        why = f"The baseline timing pointed to {phase} as a priority. " + source
    else:
        why = source + " Its cost in the baseline still needs measuring."
    metric_label = METRICS.get(objective, ("generation rate", ""))[0]
    summary.update(
        headline=title,
        proposed=proposal,
        why=why,
        how_to_test=f"{test} Run both versions on the same prompts. Compare {metric_label} and peak memory, and check that the output tokens match.",
        hypothesis_signature=chosen.get("signature"),
        references=_references(report, chosen, entry),
    )
    return summary
