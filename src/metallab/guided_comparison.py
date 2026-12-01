"""Reproduce a report's workload on two registered native engine revisions."""

import re
from pathlib import Path

from pydantic import Field

from .adapters.runner import read_system
from .comparison_import import CASES, _scope, public
from .contracts import Input
from .science import compare
from .science.compare import DEFAULT
from .store import Problem, digest

SOURCE = "guided_native_comparison"
ACTIVE = {"queued", "preparing", "running", "validating"}
PAIR_COUNT = DEFAULT["min_pairs"]
INLINE_CAPTURE_LIMIT = 16 * 1024**2


class GuidedInput(Input):
    candidate_engine_id: str = Field(pattern=r"^[0-9a-f]{32}$")


def _option(engine):
    return {
        "id": engine["id"],
        "name": engine.get("name") or "MLXL3",
        "commit": engine["commit"],
        "runtime_digest": engine["runtime_digest"],
    }


def _pinned(engine):
    runtime = engine.get("runtime")
    files = engine.get("runtime_files") or {}
    return (
        engine.get("kind") == "mlxl3"
        and not engine.get("fixture")
        and engine.get("snapshot")
        and engine.get("dependency_digest")
        and engine.get("adapter_version") == 1
        and (engine.get("runtime_info") or {}).get("bridge_protocol") == 1
        and runtime in files
        and Path(runtime).is_absolute()
        and Path(runtime).is_file()
    )


def _dependencies(engine):
    return {
        Path(path).name: item["sha256"]
        for path, item in engine["runtime_files"].items()
        if Path(path).suffix in {".dylib", ".metallib"}
    }


def _compatible(reference, candidate, runtime_profile):
    return (
        reference["commit"] != candidate.get("commit")
        and reference["runtime_digest"] != candidate.get("runtime_digest")
        and _pinned(candidate)
        and candidate["dependency_digest"] == reference["dependency_digest"]
        and _dependencies(candidate) == _dependencies(reference)
        and (
            runtime_profile
            or bool(candidate["runtime_info"].get("allocator_cache_limit_supported"))
            == bool(reference["runtime_info"].get("allocator_cache_limit_supported"))
        )
    )


def _context(store, db, rid):
    scope, reason = _scope(store, db, store.get(db, rid, "investigations"))
    if scope is None:
        return None, None, [], reason
    run = store.get(db, scope["context"]["baseline_id"], "runs")
    reference = store.get(db, run["engine_id"], "engines")
    if not _pinned(reference):
        return None, None, [], "Use a report measured with a registered MLXL3 source build."

    candidates = []
    seen = set()
    for engine in store.items(db, "engines"):
        identity = (engine.get("commit"), engine.get("runtime_digest"))
        if identity not in seen and _compatible(reference, engine, run.get("runtime_profile")):
            candidates.append(_option(engine))
            seen.add(identity)
    if not candidates:
        reason = "Register a different MLXL3 revision built with the same dependencies to compare it."
    return scope, _option(reference), candidates, reason


def _attempts(store, db, rid):
    return store.items(db, "experiments", investigation_id=rid, source=SOURCE)


def status(store, db, rid):
    scope, reference, candidates, reason = _context(store, db, rid)
    attempts = _attempts(store, db, rid)
    latest = attempts[0] if attempts else None
    result = next((item for item in attempts if item["status"] == "completed"), None)
    job = None
    if latest:
        record = store.get(db, latest["job_id"], "jobs")
        job = {
            "id": record["id"],
            "state": record["status"],
            "progress": latest["progress"],
            "candidate": latest["candidate"],
            "cancel_requested": bool(record.get("cancel_requested")),
            "error": record.get("reason") if record["status"] not in ACTIVE | {"completed"} else None,
            "raw_artifact_id": latest.get("raw_artifact_id"),
        }
    return {
        "available": scope is not None and bool(candidates),
        "reason": reason,
        "reference": reference,
        "candidates": candidates,
        "comparison": public(result) if result else None,
        "job": job,
    }


def start(lab, db, rid, candidate_engine_id):
    store = lab.s
    scope, reference, candidates, reason = _context(store, db, rid)
    if scope is None or not candidates:
        raise Problem("guided_comparison_unavailable", reason, 409)
    candidate = next((item for item in candidates if item["id"] == candidate_engine_id), None)
    if candidate is None:
        raise Problem("incompatible_candidate", "Choose a compatible registered MLXL3 revision.", 409)
    for attempt in _attempts(store, db, rid):
        if attempt["status"] in ACTIVE:
            if attempt["candidate"] == candidate:
                return attempt
            raise Problem("comparison_active", "Wait for the current comparison or cancel it first.", 409)

    context = scope["context"]
    objective = context["objective"]
    experiment = store.add(
        db,
        "experiments",
        {
            "name": f"{candidate['name']} ({candidate['commit'][:8]})",
            "investigation_id": rid,
            "run_id": context["baseline_id"],
            "fixture": False,
            "status": "queued",
            "source": SOURCE,
            "context": context,
            "reference": reference,
            "candidate": candidate,
            "plan": {
                "metric": objective,
                "objective": objective,
                "direction": "lower" if objective in {"ttft_ms", "peak_memory_bytes"} else "higher",
                "min_pairs": PAIR_COUNT,
                "required_cases": list(CASES),
                "held_out_cases": ["held-out"],
                "per_job_seconds": 3600,
            },
            "progress": {"completed": 0, "total": len(CASES) * PAIR_COUNT, "message": "Queued."},
        },
        {"baseline": context["baseline_id"], "investigation": rid, "candidate": candidate_engine_id},
    )
    job = lab.job(db, SOURCE, experiment["id"])
    return store.update(db, experiment["id"], job_id=job["id"])


def _power_source():
    for _ in range(2):
        response = read_system("/usr/bin/pmset", "-g", "batt") or ""
        state = next((line for line in response.splitlines() if line.startswith("Now drawing from ")), "")
        source = state.partition("'")[2].partition("'")[0]
        if source in {"AC Power", "Battery Power"}:
            return source
    raise Problem("power_unavailable", "MetalLab could not verify the Mac's power source. Try again.", 409)


def _check_power(expected):
    observed = _power_source()
    if observed != expected:
        raise Problem(
            "power_changed",
            f"Power source changed from {expected} to {observed}. Retry with the same power source throughout.",
            409,
        )


def _quality(quality):
    normalized = dict(quality)
    if quality.get("stop_reason") not in {"length", "stop"}:
        normalized.pop("stop_reason", None)
    token_hash = quality.get("token_hash") or ""
    if quality.get("token_ids") is None and re.fullmatch(r"[a-f0-9]{16}", token_hash):
        normalized["ordered_token_digest"] = token_hash
    return normalized


def _effective_settings(config):
    profile = config.get("runtime_profile") or {}
    if "verified_tuning" not in profile:
        return config
    return {
        **config,
        "runtime_profile": {key: value for key, value in profile.items() if key != "verified_tuning"},
    }


def _save_captures(store, db, target, pairs, conditions, power_verified, decision):
    samples = store.items(db, "samples", owner_id=target["id"])
    if not samples:
        return
    raw_samples = []
    inline_bytes = 0
    for sample in reversed(samples):
        artifact = store.get(db, sample["artifact_id"], "artifacts")
        raw = store.artifact_bytes(artifact)
        inline = inline_bytes + len(raw) <= INLINE_CAPTURE_LIMIT
        inline_bytes += len(raw) if inline else 0
        raw_samples.append(
            {
                "run_id": sample["id"],
                "case": sample["case"],
                "side": sample["side"],
                "artifact_id": artifact["id"],
                "sha256": artifact["sha256"],
                "power_verified": sample["id"] in power_verified,
                **({"raw_capture": raw.decode("utf-8")} if inline else {}),
            }
        )
    capture = store.artifact(
        db,
        {
            "version": 1,
            "source": SOURCE,
            "context": target["context"],
            "reference": target["reference"],
            "candidate": target["candidate"],
            "conditions": conditions,
            "pairs": pairs,
            "samples": raw_samples,
            "decision": decision,
        },
        "native-ab-captures.json",
        target["id"],
    )
    store.update(
        db,
        target["id"],
        artifact_ids=[capture["id"]],
        raw_artifact_id=capture["id"],
        sample_provenance={"hashes_verified": len(raw_samples), "hashes_reported": len(raw_samples)},
    )


def execute(store, target, run, hardware, check, measure):
    rid = target["id"]
    with store.connection() as db:
        scope, _ = _scope(store, db, store.get(db, target["investigation_id"], "investigations"))
        reference = store.get(db, run["engine_id"], "engines")
        candidate = store.get(db, target["candidate"]["id"], "engines")
        if (
            scope is None
            or scope["context"] != target["context"]
            or not _pinned(reference)
            or _option(reference) != target["reference"]
            or not _compatible(reference, candidate, run.get("runtime_profile"))
            or _option(candidate) != target["candidate"]
        ):
            raise Problem("comparison_scope", "The report or registered runtime changed. Start again.")

    if (
        not hardware["native_arm64"]
        or digest([hardware.get(key) for key in ("chip", "arch", "os_build", "memory_bytes")])
        != target["context"]["hardware_digest"]
    ):
        raise Problem("comparison_host", "Run the comparison on the report's Mac and macOS build.")
    power = _power_source()
    conditions = {
        "power": power,
        "model_state": "fresh process",
        "protocol": "One warm-up per arm and prompt, then alternating AB and BA within each prompt.",
    }
    pairs: list[dict] = []
    power_verified: set[str] = set()
    decision = None
    baseline_settings = _effective_settings(run.get("effective_config") or {})

    def progress(message):
        with store.transaction() as db:
            store.update(
                db,
                rid,
                progress={**target["progress"], "completed": len(pairs), "message": message},
                pairs=pairs,
            )

    def capture(case, side, warmup=False):
        check(True)
        _check_power(power)
        mode = "Warm-up" if warmup else f"Pair {len(pairs) + 1} of {target['progress']['total']}"
        prompt = "held-out prompt" if case == "held-out" else "primary prompt"
        progress(f"{mode} · {prompt} · {side} engine")
        sample = measure(
            case, {}, "warmup-" + side if warmup else side, candidate if side == "candidate" else None
        )
        _check_power(power)
        power_verified.add(sample["run_id"])
        if _effective_settings(sample["effective_config"]) != baseline_settings:
            raise Problem(
                "comparison_settings", "The variant could not reproduce the report's effective settings."
            )
        return {
            "run_id": sample["run_id"],
            "artifact_sha256": sample["artifact_sha256"],
            "artifact_id": sample["artifact_id"],
            "metrics": sample["metrics"],
            "quality": _quality(sample["quality"]),
            "prompt_tokens": sample["prompt_tokens"],
        }

    try:
        for case in CASES:
            for side in ("baseline", "candidate"):
                capture(case, side, warmup=True)
            for index in range(PAIR_COUNT):
                order = ("baseline", "candidate") if index % 2 == 0 else ("candidate", "baseline")
                sides = {side: capture(case, side) for side in order}
                if sides["baseline"]["prompt_tokens"] != sides["candidate"]["prompt_tokens"]:
                    raise Problem(
                        "comparison_prompt", "The variants rendered a different number of prompt tokens."
                    )
                pairs.append(
                    {
                        "case": case,
                        "held_out": case == "held-out",
                        "order": order,
                        "identity": digest([target["context"], case, conditions]),
                        **sides,
                    }
                )
                progress(f"Saved pair {len(pairs)} of {target['progress']['total']}.")
        check(True)
        progress("Checking output parity, uncertainty and guardrails.")
        with store.transaction() as db:
            store.update(db, target["job_id"], status="validating")
        plan = {key: value for key, value in target["plan"].items() if key in DEFAULT}
        decision = compare(pairs, plan, allow_token_digests=True)
    finally:
        with store.transaction() as db:
            _save_captures(store, db, target, pairs, conditions, power_verified, decision)

    with store.transaction() as db:
        store.update(
            db,
            rid,
            plan={**decision["plan"], "objective": decision["metric"]},
            decision=decision,
            comparison_conditions=conditions,
            token_evidence="MLXL3 ordered-token hashes",
            progress={**target["progress"], "completed": len(pairs), "message": "Comparison complete."},
        )
        store.event(db, rid, "validating", decision["verdict"])
