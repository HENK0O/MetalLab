"""Run a bounded optimization investigation and persist its report."""

import html
import json
from typing import Any
from urllib.parse import urlsplit

from .store import Problem, digest, now

PUBLIC_CALLS = 3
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
        "",
        "## Engine and workload",
        "",
        f"- Adapter: {_text(report['engine']['adapter'])}",
        f"- Connected source: {_text(report['engine'].get('commit') or 'Unresolved')}",
        f"- Baseline state: **{_text(baseline['status'])}**",
        f"- Baseline ID: `{_text(baseline['id'])}`",
        f"- Model fingerprint: `{_text(report['model'].get('fingerprint') or 'Unavailable')}`",
        f"- Workload fingerprint: `{_text(report['workload']['digest'])}`",
        f"- Token budget: {_text(report['workload']['max_tokens'])} generated tokens",
        f"- Profile: {_text(baseline['profile'])}",
        f"- Machine: {_text(baseline['hardware'].get('chip') or baseline['hardware'].get('arch') or 'Unavailable')}",
        "",
    ]
    for reference in baseline.get("artifacts", []):
        headings.append(f"- Raw measurement digest: `{_text(reference)}`")
    if baseline.get("reason"):
        headings.append(f"- Outcome: {_text(baseline['reason'])}")
    headings += ["", "### Baseline measurements", "", "| Metric | Value |", "| --- | --- |"]
    for key, unit in UNITS.items():
        value = baseline["metrics"].get(key)
        display = f"{value:,.3f} {unit}" if isinstance(value, (int, float)) else "Unavailable"
        headings.append(f"| {key.replace('_', ' ')} | {display} |")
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
        ):
            if row.get(name):
                headings.append(f"- **{caption}**: {_value(row[name])}")
        headings.append("")
    if not analysis.get("hypotheses"):
        headings.extend(["No sufficiently grounded follow-up experiment was found.", ""])
    headings.extend(["## Public sources", "", f"Requests used: {report['public']['calls']}.", ""])
    queries = report["public"].get("queries", [])
    for query in queries:
        headings.append(f"- Search: {_text(query['publisher'])} · {_text(query['terms'])}")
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


def _stage(lab, item_id, phase, message):
    with lab.s.transaction() as db:
        lab.s.update(db, item_id, research_stage=phase)
        lab.s.event(db, item_id, phase, message)


def execute(lab, item, run, engine, model, workload, check):
    from .science.deep_research import analyze_repository, suggest_hypotheses
    from .science.public_research import discover_sources
    from .science.snapshots import ScienceError

    store = lab.s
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
    if run["status"] != "completed":
        limits.append(
            "The baseline ended early. Repository findings are available and hardware claims are limited."
        )
    measurement = None

    _stage(
        lab,
        item["id"],
        "source_review",
        "Reading committed source, runtime markers and previous experiments.",
    )
    with store.connection() as db:
        if sample.get("artifact_id"):
            record = store.get(db, sample["artifact_id"], "artifacts")
            measurement = json.loads(store.artifact_bytes(record))
        runtime_evidence = store.items(db, "evidence", run_id=run["id"])
        history = []
        for old in store.items(db, "runs", model_id=model["id"], engine_id=engine["id"])[:30]:
            history.extend(store.items(db, "experiments", run_id=old["id"])[:10])

    hardware = run.get("manifest", {}).get("hardware") or {}
    effective = run.get("effective_config") or {}
    selected_settings = runtime_profile.get("settings") or {}
    scope = {
        "adapter": engine["kind"],
        "commit": engine.get("commit"),
        "run_id": run["id"],
        "workload_id": workload["id"],
        "model_id": model["id"],
        "hardware_id": digest([hardware.get(key) for key in ("chip", "arch", "os_build")]),
        "metrics": run.get("metrics") or {},
        "effective_config": effective,
        "configured_settings": selected_settings,
        "objective": options["objective"],
        "goal": options.get("goal"),
        "artifact_sha256": sample.get("artifact_sha256"),
        "architecture": model.get("architecture"),
        "prompt_tokens": sample.get("prompt_tokens"),
    }

    def analyze(sources=()):
        with store.connection() as db:
            return analyze_repository(
                db,
                snapshot,
                scope=scope,
                measurement=measurement,
                runtime_evidence=runtime_evidence,
                history=history,
                public_sources=sources,
            )

    local = analyze()
    public: dict[str, Any] = {"sources": [], "queries": [], "calls": 0, "errors": []}
    if options.get("public_research"):
        check(True)
        _stage(lab, item["id"], "public_research", "Consulting a bounded set of primary sources.")
        prioritized = [row["mechanism"] for row in local.get("hypotheses", []) if row.get("mechanism")]
        if not prioritized:
            prioritized = [row["mechanism"] for row in local.get("inventory", []) if row.get("mechanism")]
        public = discover_sources(prioritized, enabled=True, max_calls=PUBLIC_CALLS, adapter=engine["kind"])
        local = analyze(public["sources"])
    provider_used = False
    if options.get("provider_endpoint"):
        check(True)
        _stage(
            lab,
            item["id"],
            "local_provider",
            "Asking the approved local provider for evidence-linked hypotheses.",
        )
        try:
            suggestions = suggest_hypotheses(
                local,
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
        or ("MLXL3 Desktop" if runtime_profile else "Controlled baseline")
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
        },
        "model": {key: model.get(key) for key in ("name", "fingerprint", "architecture", "quantization")},
        "workload": {
            "digest": digest([workload["prompt"], workload["seed"], workload["max_tokens"]]),
            "max_tokens": workload["max_tokens"],
        },
        "baseline": {
            "id": run["id"],
            "status": run["status"],
            "reason": run.get("reason"),
            "metrics": scope["metrics"],
            "effective_config": effective,
            "configured_settings": selected_settings,
            "hardware": hardware,
            "profile": profile_name,
            "artifacts": [s["artifact_sha256"] for s in samples if s.get("artifact_sha256")],
        },
        "analysis": local,
        "public": public,
        "provider_used": provider_used,
        "limitations": list(dict.fromkeys(limits)),
    }
    check(True)
    _stage(lab, item["id"], "writing_report", "Saving the Markdown report and structured evidence.")
    with store.transaction() as db:
        current = store.get(db, item["id"], "investigations")
        if current["status"] == "cancelled":
            raise Problem("cancelled", "The investigation was cancelled.")
        text = store.artifact(db, markdown(report).encode(), "optimization-report.md", item["id"])
        document = store.artifact(db, report, "optimization-report.json", item["id"])
        store.update(
            db,
            item["id"],
            report_id=text["id"],
            research_data_id=document["id"],
            research_summary={
                "inventory_count": len(local.get("inventory") or []),
                "hypothesis_count": len(local.get("hypotheses") or []),
                "source_count": len(public["sources"]),
                "commit": engine.get("commit"),
                "profile": profile_name,
                "baseline_status": run["status"],
                "baseline_reason": run.get("reason"),
                "provider_used": provider_used,
                "top_hypotheses": [
                    {key: row.get(key) for key in ("title", "mechanism", "status")}
                    for row in (local.get("hypotheses") or [])[:3]
                ],
                "limitations": report["limitations"][:8],
            },
        )
        store.event(db, item["id"], "report_ready", "The optimization report is ready.")
