"""Reproduce a report's workload on two registered native engine revisions."""

import json
import math
import re
from functools import lru_cache
from pathlib import Path
from subprocess import TimeoutExpired
from typing import Annotated, Literal

from pydantic import Field, field_validator, model_validator

from .adapters.identity import stamp
from .adapters.runner import read_system
from .comparison_import import CASES, _scope, public
from .contracts import Input
from .science import compare
from .science.compare import DEFAULT
from .science.compare import _quality as comparison_quality
from .science.snapshots import ScienceError, _owned, git
from .store import Problem, digest

SOURCE = "guided_native_comparison"
ACTIVE = {"queued", "preparing", "running", "validating"}
PAIR_COUNT = DEFAULT["min_pairs"]
INLINE_CAPTURE_LIMIT = 16 * 1024**2
CHANGE_PREVIEW_LIMIT = 16
TREE_METADATA_LIMIT = 32 * 1024**2


class MtpDepth(Input):
    key: Literal["mtp_depth"]
    value: int = Field(ge=1, le=3)


class MtpOff(Input):
    key: Literal["mtp"]
    value: Literal[False]

    @field_validator("value", mode="before")
    @classmethod
    def require_disabled(cls, value):
        if value is not False:
            raise ValueError("MTP must be explicitly disabled.")
        return value


class GuidedInput(Input):
    candidate_engine_id: Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")] | None = None
    mode: Literal["check", "confirmation"] = "confirmation"
    setting: Annotated[MtpDepth | MtpOff, Field(discriminator="key")] | None = None

    @model_validator(mode="after")
    def candidate_or_setting(self):
        if (self.candidate_engine_id is None) == (self.setting is None):
            raise ValueError("Choose one candidate build or one advanced setting.")
        return self


def _option(engine):
    return {
        "id": engine["id"],
        "name": engine.get("name") or "MLXL3",
        "commit": engine.get("commit"),
        "runtime_digest": engine.get("runtime_digest"),
    }


def _pin_issues(engine):
    if engine.get("archived_at"):
        return ["This build is archived."]
    issues = []
    if engine.get("kind") != "mlxl3" or engine.get("fixture"):
        issues.append("A registered native MLXL3 runtime is required.")
    if not engine.get("snapshot") or not engine.get("commit"):
        issues.append("Register the matching Git revision for this build.")
    if not engine.get("dependency_digest"):
        issues.append("The registered build has no dependency lock digest.")
    if engine.get("adapter_version") != 1:
        issues.append("The registered adapter version must be 1.")
    if (engine.get("runtime_info") or {}).get("bridge_protocol") != 1:
        issues.append("The native MLXL3 bridge must use protocol 1.")
    runtime = engine.get("runtime")
    files = engine.get("runtime_files") or {}
    if not engine.get("runtime_digest") or runtime not in files or not Path(runtime).is_absolute():
        issues.append("The executable is missing from this build’s registered runtime identity.")
    elif not Path(runtime).is_file():
        issues.append("The registered executable is missing from disk.")
    else:
        modified = []
        for location, identity in files.items():
            path = Path(location)
            try:
                intact = path.is_file() and (not identity.get("stamp") or stamp(path) == identity["stamp"])
            except OSError:
                intact = False
            if not intact:
                modified.append(path.name)
        if modified:
            issues.append("Runtime files changed or disappeared: " + ", ".join(sorted(modified)[:6]) + ".")
    return issues


def _dependencies(engine):
    return {
        Path(path).name: item.get("sha256")
        for path, item in (engine.get("runtime_files") or {}).items()
        if Path(path).suffix in {".dylib", ".metallib"}
    }


def _compatibility_issues(reference, candidate, runtime_profile):
    issues = _pin_issues(candidate)
    if reference["commit"] == candidate.get("commit"):
        issues.append("This build uses the reference revision.")
    if reference["runtime_digest"] == candidate.get("runtime_digest"):
        issues.append("This build has the same executable and library fingerprints as the reference.")
    if (
        candidate.get("dependency_digest")
        and candidate["dependency_digest"] != reference["dependency_digest"]
    ):
        issues.append("The Git dependency lock differs from the reference.")
    expected, actual = _dependencies(reference), _dependencies(candidate)
    different = [
        name for name in sorted(expected.keys() | actual.keys()) if expected.get(name) != actual.get(name)
    ]
    if different:
        issues.append("Library fingerprints differ: " + ", ".join(different[:6]) + ".")
    if not runtime_profile and bool(
        (candidate.get("runtime_info") or {}).get("allocator_cache_limit_supported")
    ) != bool(reference["runtime_info"].get("allocator_cache_limit_supported")):
        issues.append("The controlled baseline requires the same allocator cache support.")
    return issues


def _context(store, db, rid):
    scope, reason = _scope(store, db, store.get(db, rid, "investigations"))
    if scope is None:
        return None, None, None, reason
    run = store.get(db, scope["context"]["baseline_id"], "runs")
    reference = store.get(db, run["engine_id"], "engines")
    issues = _pin_issues(reference)
    if issues:
        return None, None, None, "Reference build: " + " ".join(issues)
    return scope, run, reference, None


def _tree_files(repository, commit):
    data = git(repository, "ls-tree", "-r", "-z", commit, timeout=5).stdout
    if len(data) > TREE_METADATA_LIMIT:
        raise ScienceError("The source diff exceeds the tree metadata limit.")
    paths = {}
    for row in data.split(b"\0"):
        if row:
            identity, path = row.split(b"\t", 1)
            paths[path] = identity
    return paths


@lru_cache(maxsize=32)
def _changed_paths(ref_repo, ref_commit, candidate_repo, candidate_commit, proposal_path):
    before = _tree_files(ref_repo, ref_commit)
    after = _tree_files(candidate_repo, candidate_commit)
    changed = {path for path in before.keys() | after.keys() if before.get(path) != after.get(path)}
    target = proposal_path.encode("utf-8") if proposal_path else None
    priorities = sorted(changed, key=lambda path: (path != target, path))
    return {
        "paths": [path.decode("utf-8", "strict") for path in priorities[:CHANGE_PREVIEW_LIMIT]],
        "total": len(changed),
        "proposal_path": proposal_path,
        "touches_proposal": target in changed if target else None,
    }


def _source_changes(store, reference, candidate, proposal_path):
    try:
        _, before = _owned(store.root / "sources", reference["snapshot"])
        _, after = _owned(store.root / "sources", candidate["snapshot"])
        if before["commit"] != reference["commit"] or after["commit"] != candidate["commit"]:
            return None
        return _changed_paths(
            before["repository"], before["commit"], after["repository"], after["commit"], proposal_path
        )
    except (OSError, ValueError, KeyError, TimeoutExpired):
        return None


def _proposal_link(scope, changes=None, *, setting=False):
    touched = changes.get("touches_proposal") if changes else None
    state = {True: "target_changed", False: "target_unchanged", None: "unknown"}[touched]
    return {
        "state": "settings_only" if setting else state,
        "path": scope.get("proposal_path"),
    }


def _builds(store, db, scope, run, reference):
    builds = []
    for engine in store.items(db, "engines"):
        if (
            engine.get("kind") != "mlxl3"
            or engine["id"] == reference["id"]
            or engine.get("fixture")
            or engine.get("archived_at")
        ):
            continue
        issues = _compatibility_issues(reference, engine, run.get("runtime_profile"))
        changes = _source_changes(store, reference, engine, scope.get("proposal_path"))
        builds.append(
            {
                **_option(engine),
                "compatible": not issues,
                "reasons": issues
                or ["Matches native bridge, dependency lock, library and allocator requirements."],
                "proposal_link": _proposal_link(scope, changes),
                **({"changes": changes} if changes is not None else {}),
            }
        )
    return builds


def _positive(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def _estimate(store, db, run):
    arms = len(CASES) * 2
    seconds = None
    source = None
    if run:
        previous = store.items(db, "jobs", target_id=run["id"], status="completed")
        observed = next(
            (
                job["elapsed_seconds"]
                for job in previous
                if job.get("kind") == "baseline" and _positive(job.get("elapsed_seconds"))
            ),
            None,
        )
        if observed is not None:
            seconds, source = observed, "the previous baseline’s elapsed time"
        else:
            metrics = run.get("metrics") or {}
            if all(_positive(metrics.get(key)) for key in ("load_ms", "total_ms")):
                seconds, source = (
                    (metrics["load_ms"] + metrics["total_ms"]) / 1000,
                    "the measured load and generation time",
                )
    full_loads = arms * (PAIR_COUNT + 1)
    return {
        "check": {"loads": arms, "seconds": math.ceil(seconds * arms) if seconds else None},
        "full": {"loads": full_loads, "seconds": math.ceil(seconds * full_loads) if seconds else None},
        "based_on": f"Estimated from {source}. Both prompts use fresh processes, and load times can vary."
        if source
        else None,
    }


def _mtp_execution(measurement):
    raw = measurement.get("raw") or {}
    mode = raw.get("generation_mode") or {}
    blocks = (raw.get("stats") or {}).get("mtp_blocks")
    active = mode.get("mtp_active")
    return {
        "active": True if _positive(blocks) else active if type(active) is bool else None,
        "depth": mode.get("mtp_depth"),
        "requested": mode.get("mtp_requested"),
    }


def _active_at_depth(execution, depth):
    observed = execution.get("depth")
    return execution.get("active") is True and type(observed) is int and observed == depth


def _setting_option(store, db, run):
    if not run:
        return None
    profile = (run.get("runtime_profile") or {}).get("settings") or {}
    depth = profile.get("mtp_depth")
    if profile.get("mtp") is not True or type(depth) is not int or depth not in (1, 2, 3):
        return None
    config = run.get("effective_config") or {}
    recorded = (config.get("runtime_profile") or {}).get("settings") or {}
    if config.get("mtp_depth") != depth or recorded.get("mtp_depth") != depth:
        return None
    sample = (run.get("samples") or [{}])[0]
    if not sample.get("artifact_id"):
        return None
    try:
        capture = store.get(db, sample["artifact_id"], "artifacts")
        execution = _mtp_execution(json.loads(store.artifact_bytes(capture)))
    except (OSError, Problem, ValueError):
        return None
    if not _active_at_depth(execution, depth):
        return None
    return {
        "key": "mtp_depth",
        "current": depth,
        "values": [n for n in (1, 2, 3) if n != depth],
        **(
            {"can_disable_mtp": True}
            if execution.get("requested") is True
            and config.get("mtp") is True
            and recorded.get("mtp") is True
            else {}
        ),
    }


def _attempts(store, db, rid):
    return store.items(db, "experiments", investigation_id=rid, source=SOURCE)


def status(store, db, rid):
    scope, run, reference, reason = _context(store, db, rid)
    builds = _builds(store, db, scope, run, reference) if scope is not None else []
    candidates = []
    seen = set()
    for build in builds:
        identity = (build["commit"], build["runtime_digest"])
        if build["compatible"] and identity not in seen:
            candidates.append(_option(build))
            seen.add(identity)
    if scope is not None and not candidates:
        reason = "Register a different MLXL3 revision built with the same dependencies to compare it."
    settings = _setting_option(store, db, run)
    attempts = _attempts(store, db, rid)
    latest = attempts[0] if attempts else None
    result = next(
        (item for item in attempts if item["status"] == "completed" and item.get("mode") != "check"), None
    )
    checked = next((item for item in attempts if item["status"] == "completed" and item.get("check")), None)
    job = None
    if latest:
        record = store.get(db, latest["job_id"], "jobs")
        job = {
            "id": record["id"],
            "state": record["status"],
            "progress": latest["progress"],
            "candidate": latest["candidate"],
            "proposal_link": latest.get("proposal_link"),
            "mode": latest.get("mode", "confirmation"),
            **({"setting": latest["setting"]} if latest.get("setting") else {}),
            "cancel_requested": bool(record.get("cancel_requested")),
            "error": record.get("reason") if record["status"] not in ACTIVE | {"completed"} else None,
            "raw_artifact_id": latest.get("raw_artifact_id"),
        }
    return {
        "available": scope is not None and (bool(candidates) or settings is not None),
        "reason": reason,
        "reference": _option(reference) if reference else None,
        "builds": builds,
        "candidates": candidates,
        "settings": settings,
        "estimate": _estimate(store, db, run),
        "check": (
            {
                **checked["check"],
                "candidate": checked["candidate"],
                "proposal_link": checked.get("proposal_link"),
                **({"setting": checked["setting"]} if checked.get("setting") else {}),
                "raw_artifact_id": checked.get("raw_artifact_id"),
            }
            if checked
            else None
        ),
        "comparison": public(result) if result else None,
        "job": job,
    }


def _validate_setting(store, db, run, setting):
    option = _setting_option(store, db, run)
    if option:
        if setting["key"] == "mtp" and setting["value"] is False and option.get("can_disable_mtp"):
            return
        if setting["key"] == option["key"] and setting["value"] in option["values"]:
            return
    raise Problem(
        "setting_unavailable",
        "Choose an offered MTP setting for a baseline with matching execution evidence.",
        409,
    )


def _setting_candidate(reference, setting):
    name = "MTP disabled" if setting["key"] == "mtp" else f"MTP depth {setting['value']}"
    return {**_option(reference), "name": name}


def start(lab, db, rid, candidate_engine_id=None, mode="confirmation", setting=None):
    store = lab.s
    scope, run, reference, reason = _context(store, db, rid)
    if scope is None:
        raise Problem("guided_comparison_unavailable", reason, 409)
    if setting:
        _validate_setting(store, db, run, setting)
        candidate = _setting_candidate(reference, setting)
        proposal_link = _proposal_link(scope, setting=True)
    else:
        try:
            engine = store.get(db, candidate_engine_id, "engines")
        except Problem:
            raise Problem(
                "incompatible_candidate", "Choose a compatible registered MLXL3 revision.", 409
            ) from None
        issues = _compatibility_issues(reference, engine, run.get("runtime_profile"))
        if issues:
            raise Problem("incompatible_candidate", " ".join(issues), 409)
        candidate = _option(engine)
        proposal_link = _proposal_link(
            scope, _source_changes(store, reference, engine, scope.get("proposal_path"))
        )
    for attempt in _attempts(store, db, rid):
        if attempt["status"] in ACTIVE:
            if (
                attempt["candidate"] == candidate
                and attempt.get("mode", "confirmation") == mode
                and attempt.get("setting") == setting
            ):
                return attempt
            raise Problem("comparison_active", "Wait for the current comparison or cancel it first.", 409)

    context = scope["context"]
    objective = context["objective"]
    check_only = mode == "check"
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
            "mode": mode,
            "context": context,
            "reference": _option(reference),
            "candidate": candidate,
            "proposal_link": proposal_link,
            **({"setting": setting, "delta": {setting["key"]: setting["value"]}} if setting else {}),
            "plan": {
                "metric": objective,
                "objective": objective,
                "direction": "lower" if objective in {"ttft_ms", "peak_memory_bytes"} else "higher",
                "min_pairs": PAIR_COUNT,
                "required_cases": list(CASES),
                "held_out_cases": ["held-out"],
                "per_job_seconds": 3600,
            },
            "progress": {
                "completed": 0,
                "total": len(CASES) * (2 if check_only else PAIR_COUNT),
                "message": "Queued.",
            },
        },
        {"baseline": context["baseline_id"], "investigation": rid, "candidate": candidate["id"]},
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


def _with_setting(profile, change):
    return {**profile, "settings": {**profile["settings"], **change}}


def _readiness(pairs):
    cases = []
    for pair in pairs:
        baseline, candidate = [
            comparison_quality(pair[side], allow_token_digests=True) for side in ("baseline", "candidate")
        ]
        if "failed" in {baseline[0], candidate[0]}:
            status = "failed"
        elif "missing" in {baseline[0], candidate[0]}:
            status = "unverified"
        else:
            status = "passed" if baseline[1] == candidate[1] else "failed"
        cases.append({"case": pair["case"], "state": status})
    states = {case["state"] for case in cases}
    if "failed" in states:
        outcome, message = "failed", "The token sequence, stopping behavior or execution fallback differed."
    elif "unverified" in states:
        outcome, message = (
            "unverified",
            "Both arms ran. The engine did not provide all required token or stopping evidence.",
        )
    else:
        outcome, message = (
            "passed",
            "Both arms loaded with the expected settings and produced matching tokens on both prompts.",
        )
    return {"state": outcome, "message": message, "cases": cases}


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
            "mode": target.get("mode", "confirmation"),
            **({"setting": target["setting"]} if target.get("setting") else {}),
            "context": target["context"],
            "reference": target["reference"],
            "candidate": target["candidate"],
            "proposal_link": target.get("proposal_link"),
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
    check_only = target.get("mode") == "check"
    setting = target.get("setting")
    with store.connection() as db:
        scope, _ = _scope(store, db, store.get(db, target["investigation_id"], "investigations"))
        reference = store.get(db, run["engine_id"], "engines")
        candidate = store.get(db, target["candidate"]["id"], "engines")
        if (
            scope is None
            or scope["context"] != target["context"]
            or _pin_issues(reference)
            or _option(reference) != target["reference"]
        ):
            raise Problem("comparison_scope", "The report or registered runtime changed. Start again.")
        if setting:
            _validate_setting(store, db, run, setting)
            if (
                candidate["id"] != reference["id"]
                or _setting_candidate(reference, setting) != target["candidate"]
            ):
                raise Problem("comparison_scope", "The saved setting comparison changed. Start again.")
        elif _compatibility_issues(reference, candidate, run.get("runtime_profile")) or (
            _option(candidate) != target["candidate"]
        ):
            raise Problem("comparison_scope", "The registered candidate changed. Start again.")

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
        "protocol": "One fresh run per arm and prompt to check startup, settings and output."
        if check_only
        else "One warm-up per arm and prompt, then alternating AB and BA within each prompt.",
    }
    pairs: list[dict] = []
    power_verified: set[str] = set()
    decision = None
    readiness = None
    loads = 0
    baseline_settings = _effective_settings(run.get("effective_config") or {})
    candidate_profile = None
    candidate_settings = baseline_settings
    if setting:
        change = {setting["key"]: setting["value"]}
        disable_mtp = setting["key"] == "mtp"
        candidate_profile = {**_with_setting(run["runtime_profile"], change), "tuning_key": None}
        candidate_settings = {
            **baseline_settings,
            **change,
            "runtime_profile": _with_setting(baseline_settings["runtime_profile"], change),
        }
        if disable_mtp:
            candidate_profile["draft"] = None
            candidate_settings["runtime_profile"]["draft_fingerprint"] = None

    def progress(message):
        with store.transaction() as db:
            store.update(
                db,
                rid,
                progress={
                    **target["progress"],
                    "completed": loads if check_only else len(pairs),
                    "message": message,
                },
                pairs=pairs,
            )

    def capture(case, side, warmup=False):
        nonlocal loads
        check(True)
        _check_power(power)
        if check_only:
            mode = f"Load {loads + 1} of {target['progress']['total']}"
        else:
            mode = "Warm-up" if warmup else f"Pair {len(pairs) + 1} of {target['progress']['total']}"
        prompt = "held-out prompt" if case == "held-out" else "primary prompt"
        progress(f"{mode} · {prompt} · {side} engine")
        variant = side == "candidate"
        sample = measure(
            case,
            {},
            "warmup-" + side if warmup else side,
            candidate if variant else None,
            **({"selected_profile": candidate_profile} if variant and candidate_profile else {}),
        )
        _check_power(power)
        power_verified.add(sample["run_id"])
        expected = candidate_settings if variant else baseline_settings
        if _effective_settings(sample["effective_config"]) != expected:
            raise Problem(
                "comparison_settings", "The variant could not reproduce the report's effective settings."
            )
        if setting:
            execution = sample.get("mtp_execution") or {}
            if variant and setting["key"] == "mtp":
                depth = execution.get("depth")
                if not (
                    execution.get("active") is False
                    and execution.get("requested") is False
                    and type(depth) is int
                    and depth == 0
                ):
                    raise Problem(
                        "comparison_settings", "The engine did not record MTP disabled for the candidate."
                    )
            elif not _active_at_depth(execution, expected["mtp_depth"]) or (
                setting["key"] == "mtp" and execution.get("requested") is not True
            ):
                raise Problem(
                    "comparison_settings", "The engine did not record active MTP at the expected depth."
                )
        loads += 1
        return {
            "run_id": sample["run_id"],
            "artifact_sha256": sample["artifact_sha256"],
            "artifact_id": sample["artifact_id"],
            "metrics": sample["metrics"],
            "quality": _quality(sample["quality"]),
            "prompt_tokens": sample["prompt_tokens"],
        }

    def measure_pair(case, order):
        sides = {side: capture(case, side) for side in order}
        if sides["baseline"]["prompt_tokens"] != sides["candidate"]["prompt_tokens"]:
            raise Problem("comparison_prompt", "The variants rendered a different number of prompt tokens.")
        pairs.append(
            {
                "case": case,
                "held_out": case == "held-out",
                "order": order,
                "identity": digest([target["context"], case, conditions, setting]),
                **sides,
            }
        )
        if check_only:
            progress(f"Checked {case} prompt.")
        else:
            progress(f"Saved pair {len(pairs)} of {target['progress']['total']}.")

    try:
        for case in CASES:
            if check_only:
                measure_pair(case, ("baseline", "candidate"))
            else:
                for side in ("baseline", "candidate"):
                    capture(case, side, warmup=True)
                for index in range(PAIR_COUNT):
                    order = ("baseline", "candidate") if index % 2 == 0 else ("candidate", "baseline")
                    measure_pair(case, order)
        check(True)
        progress(
            "Checking output parity."
            if check_only
            else "Checking output parity, uncertainty and guardrails."
        )
        with store.transaction() as db:
            store.update(db, target["job_id"], status="validating")
        if check_only:
            readiness = _readiness(pairs)
            message = readiness["message"]
        else:
            plan = {key: value for key, value in target["plan"].items() if key in DEFAULT}
            decision = compare(pairs, plan, allow_token_digests=True)
            message = decision["verdict"]
    finally:
        with store.transaction() as db:
            _save_captures(store, db, target, pairs, conditions, power_verified, decision)

    with store.transaction() as db:
        store.update(
            db,
            rid,
            **(
                {"plan": {**decision["plan"], "objective": decision["metric"]}, "decision": decision}
                if decision
                else {}
            ),
            **({"check": readiness} if readiness else {}),
            comparison_conditions=conditions,
            token_evidence="MLXL3 ordered-token hashes",
            progress={
                **target["progress"],
                "completed": loads if check_only else len(pairs),
                "message": "Quick check complete." if check_only else "Comparison complete.",
            },
        )
        store.event(db, rid, "validating", message)
