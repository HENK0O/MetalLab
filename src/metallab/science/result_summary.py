"""Describe the highest-ranked eligible experiment alongside its measured baseline."""

from __future__ import annotations

import math
from urllib.parse import urlsplit

from .workload_scope import (
    excluded_source_paths,
    execution_evidence,
    report_input_kind,
    speculative_observations,
)

PROPOSAL_SELECTION_VERSION = 2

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
BASELINE_METRICS = {
    "decode_tps": ("Decode throughput", "tok/s", 1),
    "prefill_tps": ("Prefill throughput", "tok/s", 1),
    "ttft_ms": ("Time to first token", "ms", 1),
    "peak_memory_bytes": ("Peak allocator memory", "MiB", 1024**2),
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


def _scoped_observations(entry, baseline_id, artifacts):
    return [
        row
        for row in entry.get("observations") or []
        if row.get("run_id") == baseline_id and (not artifacts or row.get("artifact_sha256") in artifacts)
    ]


def _measured_observation(observations):
    for o in sorted(
        observations,
        key=lambda row: str(row.get("source_field")).endswith("_acceptance"),
        reverse=True,
    ):
        if o.get("status") != "observed":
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
        if (
            o.get("source_field") in {"stats.mtp_blocks", "stats.dflash_blocks"}
            and type(value) is int
            and value > 0
        ):
            name = "MTP" if o["source_field"] == "stats.mtp_blocks" else "DFlash"
            return f"The engine counted {value:,} executed {name} blocks.", o.get("id")
        if o.get("source_field") == "stats.cached_prompt_tokens" and type(value) is int and value >= 0:
            return f"The engine reused {value:,} cached prompt tokens.", o.get("id")
    return None, None


def _capture_plan(chosen, location, operation, evidence, synthetic):
    if synthetic:
        return {
            "title": "Measure the proposed operation",
            "finding": "This report uses a simulated baseline.",
            "instruction": "Run a native baseline with the matching engine and model before timing the proposed operation.",
            "operation": None,
        }
    target = f"the proposed operation at {location}" if location else "the proposed operation"
    if chosen.get("mechanism") == "allocator":
        return {
            "title": "Confirm cache clearing during generation",
            "finding": "This request did not record whether its generation path cleared cached memory or the cost of a clear.",
            "instruction": (
                f"Replay the saved request with the same model, engine revision and settings. Count calls to {target} "
                "from the first output token to completion. Skip the change for this request if there are zero calls. "
                "If the site runs, record the caller, call count, total wall time and live and cached bytes before "
                "and after each clear. Compare the total with time spent generating tokens."
            ),
            "operation": operation,
        }
    phase = {
        "prefill": "during prompt processing",
        "decode": "between the first output token and completion",
    }.get(chosen.get("phase"), "during the request")
    return {
        "title": "Confirm the proposed operation runs",
        "finding": (
            "The baseline recorded executed blocks in this part of the engine. The selected operation still needs its own invocation count."
            if evidence == "mechanism observed"
            else "The baseline did not establish that the selected operation ran for this request."
        ),
        "instruction": (
            f"Replay the saved request with the same model, engine revision and settings. Add a call counter or an Instruments signpost at {target}. "
            f"Record its caller and invocation count {phase}. If it runs, measure its exclusive time against the measured phase. "
            "Skip the change for this request if there are zero calls."
        ),
        "operation": operation,
    }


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
    registered = (report.get("analysis") or {}).get("optimization_registry") or {}
    related = [
        t for t in reversed(registered.get("entries", [])) if t["id"] in chosen.get("registry_ids", [])
    ]
    related.sort(key=lambda trial: trial["scope_comparison"]["status"] != "recorded conditions match")
    for trial in related[:2]:
        refs.append(
            {
                "kind": "counterevidence" if trial["outcome"] == "rejected" else "test",
                "label": f"Prior benchmark · {trial['title']} ({trial['outcome']})",
                "url": None,
                "note": f"{trial['summary']} Conditions: {trial['scope_comparison']['status']}.",
            }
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


CONDITION_LABELS = {
    "base_commit": "Engine revision",
    "chip": "Chip",
    "memory_gib": "Unified memory (GiB)",
    "model_fingerprint": "Checkpoint fingerprint",
    "mlx_version": "MLX version",
    "prompt_tokens": "Prompt tokens",
    "max_tokens": "Output token cap",
    "context_length": "Context limit",
    "primary_metric": "Objective",
    "mtp_depth": "MTP depth",
    "reuse_prompt_cache": "Prompt cache reuse",
    "dflash2": "DFlash2",
    "dspark": "DSpark",
}
CONDITION_PRIORITY = (
    "Checkpoint fingerprint",
    "Objective",
    "Prompt tokens",
    "Model loading",
    "Power",
    "Engine revision",
)
BENCHMARK_DETAILS_VERSION = 2


def _condition_value(value):
    if isinstance(value, list):
        return ", ".join(_condition_value(item) for item in value)
    if type(value) is bool:
        return "On" if value else "Off"
    return str(value) if value is not None else "Not recorded"


def _benchmark_details(trial, report):
    comparison = trial["scope_comparison"]
    evidence = trial.get("evidence") or {}
    measurements = evidence.get("trials") or []
    conditions = [
        {
            "label": CONDITION_LABELS.get(key, key.replace("_", " ").capitalize()),
            "current": _condition_value(values.get("observed")),
            "recorded": _condition_value(values.get("tested")),
        }
        for key, values in comparison.get("differences", {}).items()
    ]
    baseline = report.get("baseline") or {}
    if baseline.get("status") == "completed" and (report.get("engine") or {}).get("adapter") != "fixture":
        process = sorted({row["process"] for row in measurements if row.get("process")})
        power = sorted({row["power"] for row in measurements if row.get("power")})
        power_source = (baseline.get("hardware") or {}).get("power_source") or []
        observed_power = power_source[0].partition("'")[2].partition("'")[0] if power_source else None
        if process:
            conditions.append(
                {"label": "Model loading", "current": "Fresh process", "recorded": ", ".join(process)}
            )
        if power:
            conditions.append(
                {
                    "label": "Power",
                    "current": observed_power or "Not recorded",
                    "recorded": ", ".join(power),
                }
            )
    priors = {label: rank for rank, label in enumerate(CONDITION_PRIORITY)}
    conditions.sort(
        key=lambda row: (row["current"] == "Not recorded", priors.get(row["label"], len(priors)))
    )
    metric_key = (trial.get("workload") or {}).get("primary_metric")
    metric = BASELINE_METRICS.get(metric_key) if isinstance(metric_key, str) else None
    return {
        "conditions": conditions,
        "unverified_conditions": [
            CONDITION_LABELS.get(key, key.replace("_", " ").capitalize())
            for key in comparison.get("unverified", [])
        ],
        "metric": metric[0] if metric else None,
        "unit": metric[1] if metric else None,
        "measurements": measurements,
        "protocol": evidence.get("resident_protocol") or evidence.get("runtime"),
        "artifact_sha256": evidence.get("artifact_sha256") or {},
    }


def _prior_benchmarks(report, analysis):
    workspace = [
        {
            "id": trial["id"],
            "title": trial["title"],
            "outcome": trial["outcome"],
            "condition": f"Workspace {trial['phase']} · {trial['condition']}",
            "summary": " ".join(
                f"{case['case'].capitalize()} {METRICS.get(trial['objective'], ('metric',))[0]}: "
                f"{case['effect_pct']:+.2f}% median paired effect over {case['pairs']} pairs."
                for case in trial["cases"]
            ),
            "validation": f"Output quality: {trial['quality']}. Compare the recorded workload and revision.",
            "kind": "workspace",
        }
        for trial in analysis.get("workspace_benchmarks", [])
    ]
    registry = (analysis.get("optimization_registry") or {}).get("entries", [])
    return workspace + [
        {
            **{key: trial[key] for key in ("id", "title", "outcome", "summary", "validation")},
            "condition": f"{trial['scope']['model']} · {trial['scope_comparison']['status']}",
            "kind": "registry",
            **_benchmark_details(trial, report),
        }
        for trial in reversed(registry)
    ]


def _baseline_metrics(metrics, objective):
    rows = []
    for key in dict.fromkeys((objective, *BASELINE_METRICS)):
        value = metrics.get(key)
        if key in BASELINE_METRICS and _number(value):
            label, unit, scale = BASELINE_METRICS[key]
            rows.append({"label": label, "value": value / scale, "unit": unit})
    return rows


def _source_location(target):
    path = target.get("path")
    if (
        isinstance(path, str)
        and "\\" not in path
        and ":" not in path
        and not any(part in {"..", ""} for part in path.split("/"))
    ):
        return f"{path}:{target['line_start']}" if type(target.get("line_start")) is int else path
    return None


def _experiment_brief(report, chosen, capture, plan, metrics, references):
    model, engine = report.get("model") or {}, report.get("engine") or {}
    baseline = report["baseline"]
    workload = report.get("workload") or {}
    hardware = baseline.get("hardware") or {}
    objective = BASELINE_METRICS.get(report.get("objective", "decode_tps"))
    target = chosen["target"]
    details = {
        "Model": model.get("name"),
        "Architecture": model.get("architecture"),
        "Quantization": model.get("quantization"),
        "Checkpoint fingerprint": model.get("fingerprint"),
        "Engine": engine.get("adapter"),
        "Engine revision": engine.get("commit"),
        "Hardware": hardware.get("chip"),
        "Objective": objective[0] if objective else report.get("objective"),
        "Baseline profile": baseline.get("profile"),
        "Baseline run": baseline.get("id"),
        "Workload digest": workload.get("digest"),
        "Generation budget": workload.get("max_tokens"),
        "Source location": _source_location(target),
        "Operation": target.get("symbol"),
    }
    lines = [
        f"# {chosen.get('title') or 'MetalLab experiment'}",
        "",
        "This is a proposed experiment. Report the paired comparison and output parity before accepting a gain.",
    ]
    if report.get("status") == "partial":
        lines.append("This brief comes from a partial investigation.")
    if engine.get("adapter") == "fixture":
        lines.append("The source measurements are simulated.")
    lines.extend(("", "## Scope"))
    lines.extend(f"- **{label}** {value}" for label, value in details.items() if value)
    if metrics:
        lines.extend(("", "## Baseline measurements"))
        lines.extend(f"- **{row['label']}** {row['value']:,.2f} {row['unit']}" for row in metrics)
    lines.extend(
        (
            "",
            "## Experiment",
            chosen["experiment"],
            "",
            f"## {capture['title']}",
            capture["finding"],
            "",
            capture["instruction"],
            "",
            "## Validation",
            plan,
        )
    )
    cited = [ref for ref in references if ref["url"]]
    if cited:
        lines.extend(("", "## References"))
        lines.extend(f"- [{row['label']}]({row['url']})" for row in cited)
    return "\n".join(lines)


def archived_hypothesis(report):
    signature = (report.get("result_summary") or {}).get("hypothesis_signature")
    if not signature:
        return None
    return next(
        (
            row
            for row in (report.get("analysis") or {}).get("hypotheses") or []
            if isinstance(row, dict)
            and row.get("signature") == signature
            and row.get("status") in {"review only", "proposed"}
        ),
        None,
    )


def report_selection(report):
    """Keep immutable results and recompute the presentation of older reports."""
    saved = report.get("result_summary") or {}
    if saved.get("proposal_selection_version") == PROPOSAL_SELECTION_VERSION:
        return saved
    previous = archived_hypothesis(report)
    return summarize_result(report, preferred_signature=(previous or {}).get("signature"))


def summarize_result(report, *, preferred_signature=None):
    """Return the same summary for new artifacts and read-only legacy reports."""
    baseline = report.get("baseline") or {}
    analysis = report.get("analysis") or {}
    run_id = baseline.get("id")
    completed = bool(run_id and baseline.get("status") == "completed")
    diagnosis = analysis.get("diagnosis") or {}
    metrics = baseline.get("metrics") or {}
    objective = report.get("objective", "decode_tps")
    baseline_metrics = _baseline_metrics(metrics, objective) if completed else []
    synthetic = (report.get("engine") or {}).get("adapter") == "fixture"
    input_kind = report_input_kind(report)
    excluded = excluded_source_paths((report.get("engine") or {}).get("adapter"), input_kind)
    previous = archived_hypothesis(report) or {}
    old_target_excluded = (previous.get("target") or {}).get("path") in excluded
    observed: list[str] = []
    refs: list[str] = []
    summary: dict = {
        "headline": "No experiment selected",
        "observed": observed,
        "proposed": None,
        "why": None,
        "how_to_test": None,
        "baseline_id": run_id,
        "baseline_label": "Simulated baseline" if synthetic else "Measured baseline",
        "baseline_metrics": baseline_metrics,
        "experiment_brief": None,
        "evidence_ids": refs,
        "hypothesis_signature": None,
        "coverage": _coverage(report, analysis),
        "references": [],
        "prior_benchmarks": _prior_benchmarks(report, analysis),
        "benchmark_details_version": BENCHMARK_DETAILS_VERSION,
        "proposal_selection_version": PROPOSAL_SELECTION_VERSION,
        "archived_proposal_excluded": old_target_excluded,
        "workload_notice": (
            "This request used text. Its original image-encoder target was removed. Run a fresh investigation to verify a new proposal."
            if old_target_excluded
            else "Text-only request. Image encoders were excluded from prefill and decode analysis."
            if excluded
            else None
        ),
        "proposal_evidence": None,
        "capture_plan": None,
    }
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
        and h["target"].get("path") not in excluded
    ]
    inventory = {row.get("mechanism"): row for row in analysis.get("inventory") or []}
    artifacts = baseline.get("artifacts") or []

    def support(row):
        target, mechanism = row["target"], row.get("mechanism")
        observations = _scoped_observations(inventory.get(mechanism, {}), run_id, artifacts)
        return execution_evidence(target, mechanism, observations)

    candidates = [row for row in candidates if support(row) != "outside measured path"]
    if not candidates:
        return summary
    chosen = max(
        candidates,
        key=lambda row: (
            bool(preferred_signature and row.get("signature") == preferred_signature),
            support(row) == "mechanism observed",
            row["rank_score"] if _number(row.get("rank_score")) else float("-inf"),
        ),
    )
    target = chosen["target"]
    mechanism = chosen.get("mechanism")
    entry = inventory.get(mechanism, {})
    observations = _scoped_observations(entry, run_id, artifacts)
    if mechanism == "speculation":
        observations = speculative_observations(target, observations)
    fact, obs_id = _measured_observation(observations)
    if fact:
        observed.append(fact)
        if obs_id:
            refs.append(obs_id)
    refs.append(target["id"])
    title, proposal, test = _copy(chosen)
    symbol = target.get("symbol")
    place = _source_location(target) or symbol
    source = (
        f"The selected revision contains this operation at {place}."
        if place
        else "The analysis located the operation in the selected revision."
    )
    if fact and mechanism == "speculation":
        why = (
            "The verifier ran during this baseline. Confirm the selected operation executes on the same request. "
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
    plan = f"Confirm the operation runs on the saved request before comparing a change. {test} If the site contributes measurable time, run both versions on the same prompts. Compare {metric_label} and peak memory, and check that the output tokens match."
    if guidance := chosen.get("prior_benchmark_guidance"):
        plan = f"{plan} {guidance}"
    references = _references(report, chosen, entry)
    evidence = support(chosen)
    capture = _capture_plan(chosen, place, symbol, evidence, synthetic)
    summary.update(
        headline=title,
        proposed=proposal,
        why=why,
        how_to_test=plan,
        hypothesis_signature=chosen.get("signature"),
        references=references,
        experiment_brief=_experiment_brief(report, chosen, capture, plan, baseline_metrics, references),
        capture_plan=capture,
        proposal_evidence={
            "measurement": "Generation measured"
            if _number(metrics.get("decode_tps"))
            else "Baseline measured",
            "attribution": "Mechanism observed · operation to verify"
            if evidence == "mechanism observed"
            else "Operation and cost to verify",
            "profile_available": bool(
                not synthetic and (baseline.get("hardware") or {}).get("cpu_sampler") is True
            ),
        },
    )
    return summary
