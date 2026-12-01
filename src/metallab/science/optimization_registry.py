"""Prior A/B evidence for review against a selected engine, model and workload."""

import json
import math
import re
from difflib import SequenceMatcher
from importlib.resources import files

from .research_review import baseline_identity

RESOURCE = "optimization_registry.json"


def workspace_experiments(store, db, model, engine, current_run):
    """Join saved experiments to the measured checkpoint, even after changing revisions."""
    if not model.get("id"):
        return []
    model_ids = {model["id"]}
    if fingerprint := model.get("fingerprint"):
        model_ids.update(
            row["id"]
            for row in store.items(db, "models", fingerprint=fingerprint)
            if row.get("kind") == engine["kind"]
        )
    engines = {row["id"]: row for row in store.items(db, "engines") if row.get("kind") == engine["kind"]}
    runs = {
        row["id"]: row
        for row in store.items(db, "runs")
        if row.get("model_id") in model_ids and row.get("engine_id") in engines
    }
    identity = baseline_identity(current_run)
    matching_ids = (
        {rid for rid, run in runs.items() if baseline_identity(run) == identity} if identity else set()
    )
    history = []
    for row in store.items(db, "experiments"):
        if (run := runs.get(row.get("run_id"))) is not None:
            previous_engine = engines[run["engine_id"]]
            history.append(
                {
                    **row,
                    "commit": previous_engine.get("commit"),
                    "matched_baseline": run["id"] in matching_ids,
                }
            )
    return history


def prior_workspace_benchmarks(history, run_id):
    """Summarize measured decisions. Queue entries and smoke runs cannot supply a benchmark result."""
    results = []
    for row in history:
        decision = row.get("decision") or {}
        if row.get("status") != "completed" or decision.get("phase") not in {"confirmation", "screening"}:
            continue
        cases = []
        for case in decision.get("cases", []):
            objective = case.get("objective") or {}
            effect = objective.get("effect_pct")
            pairs = objective.get("n")
            if (
                isinstance(effect, int | float)
                and not isinstance(effect, bool)
                and math.isfinite(effect)
                and type(pairs) is int
                and pairs > 0
            ):
                cases.append({"case": case["case"], "effect_pct": effect, "pairs": pairs})
        if cases:
            results.append(
                {
                    "id": row["id"],
                    "title": row.get("name") or "Workspace experiment",
                    "outcome": decision["verdict"],
                    "quality": decision.get("quality"),
                    "phase": decision["phase"],
                    "objective": decision.get("metric"),
                    "mechanism": (row.get("hypothesis") or {}).get("mechanism"),
                    "condition": "same baseline"
                    if row.get("run_id") == run_id
                    else "matching baseline conditions"
                    if row.get("matched_baseline")
                    else "different baseline",
                    "cases": cases,
                }
            )
        if len(results) == 12:
            break
    return results


def consult_registry(scope, measurement):
    registry = json.loads(files("metallab.science").joinpath(RESOURCE).read_text(encoding="utf-8"))
    if registry["schema_version"] != 1:
        raise ValueError("Unsupported optimization registry version.")
    raw = measurement.get("raw") or {}
    effective = measurement.get("effective_config") or {}
    mode = raw.get("generation_mode") or {}
    ready = raw.get("ready") or {}
    observed = {
        "base_commit": scope.get("commit"),
        "chip": scope.get("chip"),
        "memory_gib": scope.get("memory_gib"),
        "model_fingerprint": scope.get("model_fingerprint"),
        "mtp_depth": mode.get("mtp_depth"),
        "mlx_version": ready.get("mlx_version"),
        "primary_metric": scope.get("objective"),
        "prompt_tokens": measurement.get("prompt_tokens"),
        "max_tokens": effective.get("max_tokens"),
        "context_length": ready.get("context_limit"),
        "temperature": effective.get("temperature"),
        "reuse_prompt_cache": effective.get("reuse_prompt_cache"),
        "lookup": effective.get("lookup"),
        "dflash2": effective.get("dflash2"),
        "dspark": effective.get("dspark"),
        "memory_saver": effective.get("memory_saver"),
    }
    matches = []
    for trial in registry["entries"]:
        family = trial["scope"]
        if any(scope.get(key) != family[key] for key in ("adapter", "architecture")):
            continue
        measured = {**family, **trial["workload"], "base_commit": trial["evidence"]["base_commit"]}
        differences, unverified = {}, []
        for key, value in observed.items():
            if key not in measured:
                continue
            if value is None:
                unverified.append(key)
            elif value not in (measured[key] if isinstance(measured[key], list) else [measured[key]]):
                differences[key] = {"observed": value, "tested": measured[key]}
        comparison = {
            "status": "different conditions"
            if differences
            else "incomplete evidence"
            if unverified
            else "recorded conditions match",
            "differences": differences,
            "unverified": unverified,
        }
        matches.append({**trial, "scope_comparison": comparison})
    return {
        "schema_version": registry["schema_version"],
        "source": "metallab.science/" + RESOURCE,
        "entries": matches,
    }


def link_registry_trials(hypothesis, trials):
    """A shared function can host several interventions. Only link the prior trial as context."""
    target = hypothesis.get("target") or {}
    symbol = (target.get("symbol") or "").rsplit("::", 1)
    owner = target.get("owner") or (symbol[0] if len(symbol) == 2 else None)
    related = [
        trial
        for trial in trials
        if trial["target"]["path"] == target.get("path")
        and trial["target"]["symbol"] == symbol[-1]
        and (not owner or trial["target"].get("owner", owner) == owner)
    ]
    if not related:
        return
    hypothesis["registry_ids"] = [trial["id"] for trial in related]
    context = " ".join(f"{trial['title']} ({trial['outcome']})." for trial in related)
    guidance = []
    if any(trial["outcome"] == "validated" for trial in related):
        guidance.append(
            "Check activation and reproduce any earlier gain on a matched workload before reusing it."
        )
    if any(trial["outcome"] in {"rejected", "inconclusive"} for trial in related):
        guidance.append(
            "Identify which measured condition or intervention materially changes before a retest."
        )
    hypothesis["prior_benchmark_guidance"] = " ".join(guidance)
    hypothesis["novelty"] = (
        f"Prior experiments at this source site: {context} " + hypothesis["prior_benchmark_guidance"]
    )
    if hypothesis.get("status") not in {"review only", "proposed"}:
        return
    proposed = re.findall(r"[\w]+", (hypothesis.get("experiment") or "").casefold())
    for trial in related:
        if trial["scope_comparison"]["differences"]:
            continue
        # Generic unqualified methods can belong to several different kernels.
        if trial["target"].get("owner") and not owner and symbol[-1] == "forward":
            continue
        prior = re.findall(r"[\w]+", trial["intervention"].casefold())
        if proposed == prior and trial["scope_comparison"]["status"] == "recorded conditions match":
            status = "previously evaluated"
            note = f"{trial['id']} already tested this intervention under the recorded conditions."
        elif (
            trial["outcome"] == "rejected"
            and min(len(proposed), len(prior)) >= 12
            and SequenceMatcher(None, prior, proposed, autojunk=False).ratio() >= 0.88
        ):
            status = "needs prior-result review"
            note = (
                f"This proposal closely resembles rejected trial {trial['id']}. "
                "Verify the measured scope and establish a materially different condition or intervention before retesting."
            )
        else:
            continue
        hypothesis.update(status=status, novelty=note)
        if "rank_score" in hypothesis:
            hypothesis["rank_score"] -= 20
        return
