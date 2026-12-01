"""Run a bounded optimization investigation and persist its report."""

import html
import json
from typing import Any
from urllib.parse import urlsplit

from .investigations import research_progress
from .science.optimization_registry import workspace_experiments
from .science.research_review import repeatability, review_literature
from .science.result_summary import summarize_result
from .store import Problem, digest, now

PUBLIC_CALLS = 8
PROVIDER_CANDIDATES = 3
UNITS = {
    "decode_tps": "tokens/s",
    "prefill_tps": "tokens/s",
    "peak_memory_bytes": "bytes",
    "ttft_ms": "ms",
    "load_ms": "ms",
    "total_ms": "ms",
}


def _text(value):
    return (
        html.escape(" ".join(str(value).split()), quote=False).replace("|", "&#124;").replace("`", "&#96;")
    )


def _value(value):
    if isinstance(value, (list, dict)):
        return _text(json.dumps(value, ensure_ascii=False, sort_keys=True))
    return _text(value)


def _url(value):
    if not isinstance(value, str) or any(c.isspace() or c in "<>" for c in value):
        return None
    try:
        reference = urlsplit(value)
    except ValueError:
        return None
    return value if reference.scheme == "https" and reference.hostname and not reference.username else None


def _anchor(item):
    location = _text(item.get("path") or item.get("symbol") or item.get("id") or "Reference")
    lo = item.get("line_start") or item.get("start_line")
    hi = item.get("line_end") or item.get("end_line")
    if lo:
        location += f":{lo}" + (f"–{hi}" if hi and hi != lo else "")
    target = _url(item.get("url"))
    label = f"`{location}`"
    return f"{label} · <{target}>" if target else label


def markdown(report):
    analysis, baseline = report["analysis"], report["baseline"]
    headings = [
        "# MetalLab optimization investigation",
        "",
        f"Created: {_text(report['created_at'])}",
        f"Model: **{_text(report['model']['name'])}**",
        f"Target metric: {_text(report['objective'])}",
        f"Goal: {_text(report['goal'])}",
        f"Report status: **{_text(report.get('status', 'complete'))}**",
        "",
    ]
    result = report.get("result_summary") or summarize_result(report)
    headings += ["## Research result", "", f"**{_text(result['headline'])}**", ""]
    if result["observed"]:
        headings += ["### Observed", "", *["- " + _text(fact) for fact in result["observed"]], ""]
    if result["proposed"]:
        headings += [
            "### Proposed",
            "",
            _text(result["proposed"]),
            "",
            "### Why it surfaced",
            "",
            _text(result["why"]),
            "",
            "### How to test it",
            "",
            _text(result["how_to_test"]),
            "",
        ]
    if capture := result.get("capture_plan"):
        headings += [
            "### " + _text(capture["title"]),
            "",
            _text(capture["finding"]),
            "",
            _text(capture["instruction"]),
            "",
        ]
    if leads := analysis.get("research_leads"):
        headings += [
            "## External research candidates",
            "",
            "These proposed experiments were reviewed against primary sources and the recorded MLXL3 revision. Performance transfers require a local comparison.",
        ]
        for lead in leads:
            headings += [
                "",
                f"### {_text(lead['title'])}",
                "",
                f"- **Priority** · {_text(lead['priority'])} · {_text(lead['objective'])}",
                f"- **MLXL3** · {_text(lead['local_evidence'])} Audit revision `{_text(lead['audit_commit'])}`.",
                f"- **Change to test** · {_text(lead['experiment'])}",
                f"- **Pass criteria** · {_text(lead['validation'])}",
                f"- **Scope** · {_text(lead['scope'])}",
            ]
            for source in lead["sources"]:
                if link := _url(source.get("url")):
                    headings.append(f"- {_text(source['note'])} [{_text(source['title'])}](<{link}>)")
        headings.append("")
    headings += [
        "## Engine and workload",
        "",
        f"- Adapter: {_text(report['engine']['adapter'])}",
        f"- Runtime: {_text(report['engine'].get('runtime_origin') or 'Unavailable')}",
        f"- Connected source: {_text(report['engine'].get('commit') or 'Unresolved')}",
        f"- Baseline state: **{_text(baseline['status'])}**",
        f"- Baseline ID: `{_text(baseline['id'] or 'Unavailable')}`",
        f"- Model fingerprint: `{_text(report['model'].get('fingerprint') or 'Unavailable')}`",
        f"- Workload fingerprint: `{_text(report['workload']['digest'] or 'Unavailable')}`",
        f"- Planned token budget: {_text(report['workload']['max_tokens'])} generated tokens",
        f"- Profile: {_text(baseline['profile'])}",
        f"- Machine: {_text(baseline['hardware'].get('chip') or baseline['hardware'].get('arch') or 'Unavailable')}",
        "",
    ]
    if stopped_at := report.get("stopped_at"):
        headings.extend(
            [
                f"Last checkpoint: {_text(stopped_at['label'])}",
                f"Stages completed: {stopped_at['completed']} of {stopped_at['total']}.",
                "",
            ]
        )
    for reference in baseline.get("artifacts", []):
        headings.append(f"- Raw measurement digest: `{_text(reference)}`")
    if baseline.get("reason"):
        headings.append(f"- Outcome: {_text(baseline['reason'])}")
    headings += ["", "### Baseline measurements", "", "| Metric | Value |", "| --- | --- |"]
    for key, unit in UNITS.items():
        value = baseline["metrics"].get(key)
        display = f"{value:,.3f} {unit}" if isinstance(value, (int, float)) else "Unavailable"
        headings.append(f"| {key.replace('_', ' ')} | {display} |")
    if repeated := report.get("repeatability"):
        unit = UNITS[repeated["metric"]]
        headings.extend(
            [
                "",
                "### Repeatability across matching baselines",
                "",
                _text(repeated["scope"]),
                "",
                (
                    f"{len(repeated['runs'])} measurements for {repeated['metric'].replace('_', ' ')}. "
                    f"Range {repeated['minimum']:,.3f}–{repeated['maximum']:,.3f} {unit}. "
                    f"Median {repeated['median']:,.3f} {unit}."
                ),
                _text(repeated["interpretation"]),
                "",
                "| Baseline ID | Raw measurement | Value |",
                "| --- | --- | --- |",
            ]
        )
        for entry in repeated["runs"]:
            headings.append(
                f"| `{_text(entry['run_id'])}` | `{_text(entry['artifact_sha256'])}` | {entry['value']:,.3f} {unit} |"
            )
    headings += ["", "### Effective settings", ""]
    for key, value in sorted(baseline["effective_config"].items()):
        headings.append(f"- **{_text(key)}**: {_value(value)}")
    if not baseline["effective_config"]:
        headings.append("The runtime did not return effective settings for this attempt.")
    if baseline.get("configured_settings"):
        headings += ["", "### Imported profile settings", ""]
        for key, value in sorted(baseline["configured_settings"].items()):
            headings.append(f"- **{_text(key)}**: {_value(value)}")
    headings += ["", "## What the agent reviewed", ""]
    coverage = analysis.get("coverage") or {}
    if isinstance(coverage, dict):
        headings.extend(f"- **{_text(key)}**: {_value(value)}" for key, value in coverage.items())
    diagnosis = analysis.get("diagnosis")
    if diagnosis:
        headings.extend(["", "### Diagnosis", ""])
        if isinstance(diagnosis, dict):
            for key in ("priority_phase", "reason", "phase_ms", "attribution"):
                if diagnosis.get(key):
                    headings.append(f"- **{key.replace('_', ' ').capitalize()}**: {_value(diagnosis[key])}")
        else:
            values = diagnosis if isinstance(diagnosis, list) else [diagnosis]
            for entry in values:
                headings.append(f"- {_value(entry)}")
    if registry := analysis.get("optimization_registry"):
        headings += ["", "## Benchmarked optimization candidates", ""]
        headings.append(
            f"Read from `{_text(registry['source'])}` using schema version {_text(registry['schema_version'])}."
        )
        for trial in registry["entries"]:
            comparison = trial["scope_comparison"]
            headings += [
                "",
                f"### {_text(trial['title'])}",
                "",
                f"- Trial `{_text(trial['id'])}` · **{_text(trial['outcome'])}**",
                f"- Tested on {_text(trial['scope']['model'])} · {_text(trial['scope']['chip'])} · `{_text(trial['evidence']['base_commit'])}`",
                f"- {_text(trial['intervention'])}",
                f"- {_text(trial['summary'])}",
                f"- {_text(trial['workload']['activation'])}",
                f"- {_text(trial['evidence']['quality'])}",
                f"- Compared with this investigation, {_text(comparison['status'])}.",
            ]
            for key, pair in comparison["differences"].items():
                headings.append(
                    f"  - Current {_text(key)} is {_value(pair['observed'])}. The trial used {_value(pair['tested'])}."
                )
            if comparison["unverified"]:
                headings.append(
                    "  - Missing observations for " + _text(", ".join(comparison["unverified"])) + "."
                )
            headings.append(f"- **Before reuse** · {_text(trial['validation'])}")
        if not registry["entries"]:
            headings.append("No registered trial matches this engine adapter and model architecture.")
    if workspace_benchmarks := analysis.get("workspace_benchmarks"):
        headings += ["", "## Saved workspace benchmarks", ""]
        for trial in workspace_benchmarks:
            headings.append(
                f"- `{_text(trial['id'])}` · {_text(trial['title'])} · {_text(trial['outcome'])}"
                f" · {_text(trial['phase'])} · {_text(trial['condition'])} · quality {_text(trial['quality'])}"
            )
            for case in trial["cases"]:
                headings.append(
                    f"  - {_text(case['case'])} · {_text(trial['objective'])} · "
                    f"{case['effect_pct']:+.2f}% median paired effect over {case['pairs']} pairs."
                )
    headings += ["", "## Existing optimizations", ""]
    inventory = analysis.get("inventory") or []
    for row in inventory:
        headings += [
            f"### {_text(row.get('title') or row.get('mechanism'))}",
            "",
            f"- **Status**: {_text(row.get('status') or 'Unverified')}",
        ]
        for name, caption in (
            ("implementation", "Implementation"),
            ("activation", "Activation"),
            ("history", "Prior attempts"),
            ("reason", "Reason"),
        ):
            if row.get(name):
                headings.append(f"- **{caption}**: {_value(row[name])}")
        for observed in row.get("observations", []):
            explanation = observed.get("reason") or observed.get("status")
            field = observed.get("source_field")
            value = observed.get("value")
            suffix = f" · `{_text(field)}` = {_value(value)}" if field else ""
            headings.append(f"- Runtime: {_text(explanation)}{suffix}")
        for anchor in row.get("anchors", []):
            description = _anchor(anchor) if isinstance(anchor, dict) else _text(anchor)
            if isinstance(anchor, dict):
                qualifiers = [anchor.get(key) for key in ("kind", "outcome") if anchor.get(key)]
                if qualifiers:
                    description += " · " + ", ".join(_text(qualifier) for qualifier in qualifiers)
            headings.append("- Source: " + description)
        if trace := row.get("trace"):
            if trace.get("reason"):
                headings.append(f"- Trace: {_text(trace['reason'])}")
            for call in trace.get("callees", []):
                headings.append(f"- Possible call: {_anchor(call['call'])} → {_anchor(call['definition'])}")
            for operation in trace.get("operations", []):
                headings.append(
                    f"- {_text(operation['operation']).capitalize()} at {_anchor(operation['anchor'])}. "
                    f"{_text(operation['measurement'])}"
                )
            if (comparison := trace.get("path_comparison")) and len(comparison.get("paths", [])) > 1:
                headings.append("- **Compared paths**")
                for path in comparison["paths"]:
                    reasons = " · ".join(_text(reason) for reason in path.get("reasons", []))
                    headings.append(f"  - {_anchor(path['target'])} · {_text(path['relation'])}. {reasons}")
                headings.append(
                    f"- **Discriminating capture**: {_text(comparison['discriminating_capture'])}"
                )
                headings.append(f"- **Path falsifier**: {_text(comparison['falsifier'])}")
        headings.append("")
    if not inventory:
        headings.extend(["No implementation or activation claims could be grounded in this run.", ""])
    headings += ["## Ranked follow-up experiments", ""]
    for index, row in enumerate(analysis.get("hypotheses") or [], start=1):
        headings += [f"### {index}. {_text(row.get('title') or row.get('mechanism'))}", ""]
        for name, caption in (
            ("status", "Status"),
            ("provenance", "Origin"),
            ("target", "Target"),
            ("reason", "Reason"),
            ("rationale", "Rationale"),
            ("experiment", "Experiment"),
            ("validation", "Validation"),
            ("falsifier", "Falsifier"),
            ("guardrails", "Guardrails"),
            ("evidence_ids", "Evidence"),
            ("source_ids", "Public source IDs"),
            ("registry_ids", "Related benchmark trials"),
        ):
            if row.get(name):
                headings.append(f"- **{caption}**: {_value(row[name])}")
        if design := row.get("research_design"):
            headings.append(f"- **Profiling gate**: {_text(design['execution_gate'])}")
        for comparison in row.get("literature_comparison", []):
            headings.append(
                f"- **{_text(comparison.get('role') or 'Literature')}**: {_text(comparison['title'])}. "
                f"{_text(comparison.get('note') or comparison.get('applicability') or '')}"
            )
        headings.append("")
    if not analysis.get("hypotheses"):
        headings.extend(["No sufficiently grounded follow-up experiment was found.", ""])
    headings.extend(["## Public sources", "", f"Requests used: {report['public']['calls']}.", ""])
    queries = report["public"].get("queries", [])
    for query in queries:
        label = f"{_text(query['publisher'])} · {_text(query['terms'])}"
        if query.get("strategy"):
            label += f" · {_text(query['strategy'])}"
        headings.append(f"- Search: {label}")
        if query.get("purpose"):
            headings.append(f"  - {_text(query['purpose'])}")
    if queries:
        headings.append("")
    for item in report["public"]["sources"]:
        target = _url(item.get("url"))
        title = _text(item.get("title") or item.get("publisher") or "Source")
        headings.append(f"- **{title}**" + (f" · <{target}>" if target else ""))
        for key in ("id", "summary", "applicability", "retrieved_at", "version"):
            if item.get(key):
                headings.append(f"  - {_text(key)}: {_value(item[key])}")
    if not report["public"]["sources"]:
        headings.append("No public sources were retrieved.")
    headings.extend(["", "## Limits and missing evidence", ""])
    for limit in report["limitations"]:
        headings.append("- " + _text(limit))
    headings.append("")
    return "\n".join(headings)


class FinishRequested(Exception):
    """End investigation at a work boundary and render the collected findings."""


def execute(lab, item, run, engine, model, workload, check):
    from pathlib import Path

    from .adapters.identity import installed_mlxl3_paths
    from .science.deep_research import analyze_repository, suggest_hypotheses
    from .science.public_research import discover_sources
    from .science.snapshots import ScienceError

    store = lab.s
    rid = item["id"]
    options = item["research"]
    snapshot = engine.get("snapshot")
    samples = run.get("samples") or []
    sample = samples[0] if samples else {}
    runtime_profile = run.get("runtime_profile") or {}
    limits = list(runtime_profile.get("limitations", []))
    if not snapshot:
        limits.append(
            "Connect a checkout matching this runtime to verify implementation and historical evidence."
        )
    if run.get("status") != "completed":
        limits.append(
            "The baseline did not complete. Hardware claims require a successful reference measurement."
        )
    measurement = None

    with store.connection() as db:
        if sample.get("artifact_id"):
            record = store.get(db, sample["artifact_id"], "artifacts")
            measurement = json.loads(store.artifact_bytes(record))
        runtime_evidence = store.items(db, "evidence", run_id=run["id"]) if run else []
        recent_runs = []
        if run:
            recent_runs = store.items(db, "runs", model_id=model["id"], engine_id=engine["id"])[:30]
        history = workspace_experiments(store, db, model, engine, run)
        saved = (
            store.get(db, item["research_checkpoint_id"], "research_checkpoints")
            if item.get("research_checkpoint_id")
            else {}
        )

    hardware = run.get("manifest", {}).get("hardware") or {}
    effective = run.get("effective_config") or {}
    selected_settings = runtime_profile.get("settings") or {}
    scope = {
        "adapter": engine["kind"],
        "commit": engine.get("commit"),
        "run_id": run.get("id"),
        "workload_id": workload.get("id"),
        "input_kind": "text" if isinstance(workload.get("prompt"), str) else None,
        "model_id": model.get("id"),
        "hardware_id": digest([hardware.get(key) for key in ("chip", "arch", "os_build")]),
        "metrics": run.get("metrics") or {},
        "effective_config": effective,
        "configured_settings": selected_settings,
        "objective": options["objective"],
        "goal": options.get("goal"),
        "artifact_sha256": sample.get("artifact_sha256"),
        "architecture": model.get("architecture"),
        "model_fingerprint": model.get("fingerprint"),
        "chip": hardware.get("chip"),
        "memory_gib": hardware["memory_bytes"] / 1024**3 if hardware.get("memory_bytes") else None,
        "prompt_tokens": sample.get("prompt_tokens"),
    }

    local: dict[str, Any] = saved.get("analysis") or {}
    public: dict[str, Any] = saved.get("public") or {
        "enabled": bool(options.get("public_research")),
        "sources": [],
        "queries": [],
        "calls": 0,
        "errors": [],
    }
    provider_used = saved.get("provider_used", False)

    def boundary(phase=None, label=None, work=None, *, save=False):
        with store.transaction() as db:
            current = store.get(db, rid, "investigations")
            if current["status"] == "cancelled":
                raise Problem("cancelled", "The investigation was cancelled.")
            if save:
                data = {"analysis": local, "public": public, "provider_used": provider_used}
                if identifier := current.get("research_checkpoint_id"):
                    store.update(db, identifier, **data)
                else:
                    checkpoint = store.add(db, "research_checkpoints", data, {"investigation": rid})
                    store.update(db, rid, research_checkpoint_id=checkpoint["id"])
            if phase and (save or not current.get("finish_requested_at")):
                progress = research_progress(options, phase, label, work)
                store.update(db, rid, research_stage=phase, research_progress=progress)
                if current.get("research_stage") != phase or (
                    work
                    and (
                        phase == "public_research"
                        or work["completed"] % 4 == 0
                        or work["completed"] == work["total"]
                    )
                ):
                    store.event(db, rid, phase, label)
        if current.get("finish_requested_at"):
            raise FinishRequested
        check(True)

    def found_local(_stage, partial):
        nonlocal local
        progress = partial["progress"]
        local = {key: value for key, value in partial.items() if key != "progress"}
        boundary("source_review", progress["detail"], progress, save=True)

    def found_public(_stage, partial):
        nonlocal public
        progress = partial["progress"]
        public = {key: value for key, value in partial.items() if key != "progress"}
        boundary("public_research", progress["detail"], progress, save=True)

    try:
        boundary("source_review", "Reviewing the baseline and committed engine source.")
        with store.connection() as db:
            local = analyze_repository(
                db,
                snapshot,
                scope=scope,
                measurement=measurement,
                runtime_evidence=runtime_evidence,
                history=history,
                depth="deep",
                checkpoint=found_local,
            )
        if options.get("public_research"):
            boundary("public_research", "Planning searches for relevant primary sources.")
            candidates = [
                row
                for row in local.get("hypotheses", [])
                if row.get("mechanism") and row.get("status") in {"review only", "proposed"}
            ]
            prioritized = [row["mechanism"] for row in candidates]
            if not prioritized:
                prioritized = [row["mechanism"] for row in local.get("inventory", []) if row.get("anchors")]
            lead_mechanism = prioritized[0] if prioritized else None
            operation = next(
                (
                    row["research_design"]["operation"]
                    for row in candidates
                    if row["mechanism"] == lead_mechanism
                    and (row.get("research_design") or {}).get("operation")
                ),
                None,
            )
            public = discover_sources(
                prioritized,
                enabled=True,
                max_calls=PUBLIC_CALLS,
                adapter=engine["kind"],
                depth="deep",
                checkpoint=found_public,
                objective=options["objective"],
                before_request=boundary,
                operation=operation,
            )
        if options.get("provider_endpoint"):
            boundary("local_provider", "Asking the local model to propose evidence-linked experiments.")
            try:
                suggestions = suggest_hypotheses(
                    review_literature(local, public["sources"], options["objective"]),
                    endpoint=options["provider_endpoint"],
                    model=options["provider_model"],
                    enabled=True,
                    share_excerpts=options.get("share_excerpts", False),
                    max_candidates=PROVIDER_CANDIDATES,
                )
                provider_used = True
                if suggestions:
                    local["hypotheses"].extend(suggestions)
                else:
                    limits.append("The local provider returned no new grounded hypothesis.")
            except (ScienceError, ValueError, OSError) as exc:
                limits.append(f"The local provider was unavailable: {exc}")
            boundary(save=True)
        boundary("writing_report", "Writing the Markdown report and structured evidence.")
    except FinishRequested:
        pass
    except (Problem, ScienceError, OSError) as exc:
        with store.connection() as db:
            current = store.get(db, rid, "investigations")
        if not current.get("finish_requested_at") or current["status"] == "cancelled":
            raise
        limits.append(f"The interrupted work could not finish its current step: {exc}")
    local = review_literature(local, public["sources"], options["objective"])
    limits.extend(local.get("limitations") or [])
    for failure in public.get("errors", []):
        if isinstance(failure, dict):
            limits.append(f"{failure['publisher']} ({failure['mechanism']}): {failure['reason']}")
        else:
            limits.append(str(failure))
    limits.append(
        "Candidate changes are proposals. A paired experiment with output validation is required to establish a gain."
    )
    profile_name = (
        runtime_profile.get("label")
        or runtime_profile.get("source")
        or ("MLXL3 Desktop" if runtime_profile else "Controlled baseline" if run else "Unavailable")
    )
    runtime = engine.get("runtime")
    runtime_origin = (
        "MLXL3 Desktop bundled executable"
        if runtime and Path(runtime) in installed_mlxl3_paths()
        else "Registered engine executable"
        if runtime
        else None
    )
    report = {
        "version": 1,
        "created_at": now(),
        "goal": options.get("goal") or "Investigate this model's inference bottlenecks.",
        "objective": options["objective"],
        "engine": {
            "adapter": engine["kind"],
            "commit": engine.get("commit"),
            "tree": engine.get("tree"),
            "source_connected": bool(snapshot),
            "runtime_origin": runtime_origin,
        },
        "model": {key: model.get(key) for key in ("name", "fingerprint", "architecture", "quantization")},
        "workload": {
            "digest": digest([workload["prompt"], workload["seed"], workload["max_tokens"]])
            if workload
            else None,
            "max_tokens": workload.get("max_tokens", options["max_tokens"]),
            "input_kind": scope["input_kind"],
        },
        "baseline": {
            "id": run.get("id"),
            "status": run.get("status", "not started"),
            "reason": run.get("reason"),
            "metrics": scope["metrics"],
            "effective_config": effective,
            "configured_settings": selected_settings,
            "hardware": hardware,
            "profile": profile_name,
            "artifacts": [s["artifact_sha256"] for s in samples if s.get("artifact_sha256")],
        },
        "analysis": local,
        "repeatability": repeatability(run, recent_runs, options["objective"]),
        "public": public,
        "provider_used": provider_used,
        "limitations": list(dict.fromkeys(limits)),
    }
    with store.transaction() as db:
        current = store.get(db, rid, "investigations")
        if current["status"] == "cancelled":
            raise Problem("cancelled", "The investigation was cancelled.")
        partial = bool(current.get("finish_requested_at"))
        report_status = "partial" if partial else "complete"
        label = "Stopped by user. Partial report ready." if partial else "Optimization report ready."
        report["status"] = report_status
        progress = current.get("research_progress") or research_progress(
            options, "preparing", "Preparation"
        )
        if partial:
            report["stopped_at"] = progress
            report["limitations"].append(
                "The user stopped the investigation. This report covers the work completed by that checkpoint."
            )
        else:
            progress = research_progress(options, "report_ready", label)
        report["result_summary"] = summarize_result(report)
        text = store.artifact(db, markdown(report).encode(), "optimization-report.md", rid)
        document = store.artifact(db, report, "optimization-report.json", rid)
        store.update(
            db,
            rid,
            status="stopped" if partial else "completed",
            reason=label,
            research_stage="report_ready",
            research_progress=progress,
            report_status=report_status,
            report_id=text["id"],
            research_data_id=document["id"],
            research_summary={
                "result_summary": report["result_summary"],
                "inventory_count": len(local.get("inventory") or []),
                "hypothesis_count": len(local.get("hypotheses") or []),
                "source_count": len(public["sources"]),
                "commit": engine.get("commit"),
                "profile": profile_name,
                "baseline_status": report["baseline"]["status"],
                "baseline_reason": run.get("reason"),
                "provider_used": provider_used,
                "top_hypotheses": [
                    {key: row.get(key) for key in ("title", "mechanism", "status")}
                    for row in (local.get("hypotheses") or [])[:3]
                ],
                "limitations": report["limitations"][:8],
            },
        )
        store.event(db, rid, "report_ready", label)
    return report_status
