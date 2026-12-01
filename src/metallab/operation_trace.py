"""Request-scoped allocator tracing on an exact, registered MLXL3 build."""

import json
import re

from .adapters.runner import AdapterError
from .guided_comparison import _dependencies, _effective_settings, _pin_issues
from .science.result_summary import report_selection
from .store import Problem, digest

KIND = "operation_trace"
ACTIVE = {"queued", "preparing", "running", "validating"}
OPERATION = "mlxl3_clear_cache"
PHASE = "between_output_tokens"
TRACE_BASE = "21768f7dabfb7cd1cf751ef6f7c60f5ae322349a"
TRACE_TREE = "da8381204e4388c019a7031ad49d4235d18203de"
INVALID = "The engine did not provide a complete, request-scoped cache trace."
HOST_FIELDS = ("arch", "chip", "os_build", "memory_bytes")


def parse_cache_trace(events, ready, done, tokens):
    rows = [event for event in events if event.get("type") == "operation_trace"]
    if len(rows) != 1:
        raise AdapterError("trace_unavailable", INVALID)
    trace = rows[0]
    if trace.get("request_id") != done.get("request_id") or not events.index(ready) < events.index(
        trace
    ) < events.index(done):
        raise AdapterError("invalid_trace", INVALID)
    return _capture_fields(trace, tokens)


def _capture_fields(trace, tokens):
    if (
        tokens < 2
        or type(trace.get("version")) is not int
        or trace["version"] != 1
        or trace.get("operation") != OPERATION
        or trace.get("phase") != PHASE
        or type(trace.get("generated_tokens")) is not int
        or trace["generated_tokens"] != tokens
        or any(
            type(trace.get(key)) is not int or not 0 <= trace[key] < 2**53
            for key in ("calls", "wall_ns", "window_ns")
        )
        or trace["window_ns"] == 0
        or (trace["calls"] == 0 and trace["wall_ns"] != 0)
    ):
        raise AdapterError("invalid_trace", INVALID)
    return {
        key: trace[key]
        for key in ("version", "operation", "phase", "calls", "wall_ns", "window_ns", "generated_tokens")
    }


def _output(quality):
    fingerprint = quality.get("token_hash") or ""
    count = quality.get("generated_tokens")
    stop = quality.get("stop_reason")
    if (
        not isinstance(fingerprint, str)
        or not re.fullmatch(r"[a-f0-9]{16}", fingerprint)
        or type(count) is not int
        or count < 2
        or stop not in {"length", "stop"}
    ):
        return None
    return {"token_hash": fingerprint, "generated_tokens": count, "stop_reason": stop}


def _trace_protocol(engine):
    info = engine.get("runtime_info") or {}
    return type(info.get("operation_trace_protocol")) is int and info["operation_trace_protocol"] == 1


def _trace_build(store, db, reference):
    if _trace_protocol(reference):
        return reference
    if reference.get("commit") != TRACE_BASE:
        return None
    for engine in store.items(db, "engines"):
        if (
            not engine.get("archived_at")
            and _trace_protocol(engine)
            and (engine.get("snapshot") or {}).get("tree") == TRACE_TREE
            and engine.get("tree") == TRACE_TREE
            and engine.get("dependency_digest") == reference.get("dependency_digest")
            and _dependencies(engine) == _dependencies(reference)
            and engine["runtime_info"].get("allocator_cache_limit_supported")
            == reference["runtime_info"].get("allocator_cache_limit_supported")
            and not _pin_issues(engine)
        ):
            return engine
    return None


def _context(store, db, rid):
    item = store.get(db, rid, "investigations")
    if item.get("status") not in {"completed", "stopped"} or not (
        item.get("research_data_id") and item.get("run_id")
    ):
        return None, "Finish a native investigation before recording cache calls.", False
    artifact = store.get(db, item["research_data_id"], "artifacts")
    report = json.loads(store.artifact_bytes(artifact))
    summary = report_selection(report)
    if summary.get("archived_proposal_excluded") or (
        (summary.get("capture_plan") or {}).get("operation") != OPERATION
    ):
        return None, "This report has no current allocator cache-clear proposal.", False
    run = store.get(db, item["run_id"], "runs")
    reference = store.get(db, run["engine_id"], "engines")
    model = store.get(db, run["model_id"], "models")
    workload = store.get(db, run["workload_id"], "workloads")
    baseline = report.get("baseline") or {}
    manifest = run.get("manifest") or {}
    manifest_engine = manifest.get("engine") or {}
    workload_id = digest([workload.get("prompt"), workload.get("seed"), workload.get("max_tokens")])
    output = _output(run.get("quality") or {})
    if (
        run.get("fixture")
        or run["status"] != "completed"
        or baseline.get("id") != run["id"]
        or (report.get("engine") or {}).get("commit") != reference.get("commit")
        or not manifest_engine.get("runtime_digest")
        or manifest_engine["runtime_digest"] != reference.get("runtime_digest")
        or (report.get("model") or {}).get("fingerprint") != model.get("fingerprint")
        or (report.get("workload") or {}).get("digest") != workload_id
        or baseline.get("effective_config") != run.get("effective_config")
        or not output
    ):
        return (
            None,
            "Use a matching native baseline with verified output and at least two generated tokens.",
            False,
        )
    if reference.get("archived_at"):
        return None, "The reference build is archived.", False
    if issues := _pin_issues(reference):
        return None, "Reference build: " + " ".join(issues), False
    engine = _trace_build(store, db, reference)
    if engine is None:
        if reference.get("commit") == TRACE_BASE:
            return None, "Register the matching trace-enabled MLXL3 build to record exact calls.", True
        return None, "This MLXL3 revision does not provide cache tracing.", False
    return (
        {
            "run_id": run["id"],
            "trace_engine_id": engine["id"],
            "trace_runtime_digest": engine["runtime_digest"],
            "reference_commit": reference["commit"],
            "trace_commit": engine["commit"],
            "report_sha256": artifact["sha256"],
            "workload_digest": workload_id,
            "model_fingerprint": model["fingerprint"],
            "output": output,
            "settings_digest": digest(run["effective_config"]),
            "baseline_host": {
                key: value
                for key, value in (manifest.get("hardware") or {}).items()
                if key in HOST_FIELDS and value is not None
            },
        },
        None,
        False,
    )


def status(store, db, rid):
    scope, reason, setup_patch = _context(store, db, rid)
    previous = store.items(db, "operation_traces", investigation_id=rid)
    latest = previous[0] if previous else None
    verified = next(
        (item for item in previous if item["status"] == "completed" and item.get("result")),
        None,
    )
    job = store.get(db, latest["job_id"], "jobs") if latest else {}
    return {
        "available": scope is not None,
        "reason": reason,
        "setup_patch": setup_patch,
        "trace_commit": scope["trace_commit"] if scope else None,
        "job": ({"id": job["id"], "state": job["status"], "reason": job.get("reason")} if job else None),
        "result": verified["result"] if verified else None,
    }


def start(lab, db, rid):
    store = lab.s
    scope, reason, _ = _context(store, db, rid)
    if scope is None:
        raise Problem("trace_unavailable", reason, 409)
    for existing in store.items(db, "operation_traces", investigation_id=rid):
        if existing["status"] in ACTIVE:
            return existing
    trace = store.add(
        db,
        "operation_traces",
        {
            "investigation_id": rid,
            "run_id": scope["run_id"],
            "trace_engine_id": scope["trace_engine_id"],
            "scope": scope,
            "status": "queued",
            "plan": {"per_job_seconds": 300},
        },
        {"investigation": rid, "baseline": scope["run_id"], "engine": scope["trace_engine_id"]},
    )
    job = lab.job(db, KIND, trace["id"])
    return store.update(db, trace["id"], job_id=job["id"])


def execute(store, target, run, model, workload, check, cancelled, *, timeout):
    from .adapters import benchmark, hardware_profile

    with store.connection() as db:
        scope, _, _ = _context(store, db, target["investigation_id"])
        if scope is None or scope != target["scope"]:
            raise Problem("trace_scope_changed", "The report, baseline or trace build changed.")
        engine = store.get(db, scope["trace_engine_id"], "engines")
    hardware = hardware_profile()
    if any(hardware.get(key) != value for key, value in scope["baseline_host"].items()):
        raise Problem("trace_host_changed", "Run the trace on the same recorded Mac and macOS build.")
    measured = benchmark(
        engine,
        model,
        workload,
        timeout=timeout,
        cancelled=cancelled,
        trace_cache_clear=True,
        runtime_profile=run.get("runtime_profile"),
    )
    check(True)
    if (
        _effective_settings(measured["effective_config"]) != _effective_settings(run["effective_config"])
        or _output(measured["quality"]) != scope["output"]
    ):
        raise Problem(
            "trace_replay_mismatch", "The trace replay did not match the saved settings and output."
        )
    capture = _capture_fields(
        (measured.get("raw") or {}).get("operation_trace") or {},
        scope["output"]["generated_tokens"],
    )
    with store.transaction() as db:
        artifact = store.artifact(
            db,
            {
                "scope": scope,
                "capture": capture,
                "replay_host": {key: hardware.get(key) for key in HOST_FIELDS},
            },
            "allocator-cache-trace.json",
            target["id"],
        )
        store.update(
            db,
            target["id"],
            result={**capture, "artifact_id": artifact["id"], "trace_commit": scope["trace_commit"]},
        )
        store.event(
            db, target["id"], "trace_recorded", "Recorded exact allocator calls for the saved request."
        )
