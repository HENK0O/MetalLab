"""Single-worker scheduler. SQLite commits precede every measurement dispatch."""

import os
import threading
import time
import uuid

from . import guided_comparison, investigations
from .store import Problem, digest, encode, now
from .system import accelerator_lock, disk_guard, memory_pressure_level

MEASUREMENT_PHASES = {
    "launching_runtime": "Checking inputs and starting the local engine.",
    "loading_model": "The engine started loading the model.",
    "model_ready": "The engine confirmed that the model is loaded.",
    "generating": "The engine emitted output for the reference request.",
    "saving_measurement": "The reference result was verified and is being saved.",
}


class Scheduler:
    def __init__(self, lab):
        self.lab, self.s = lab, lab.s
        self.shutdown = threading.Event()
        self.thread = threading.Thread(target=self.loop, name="metallab-worker", daemon=True)
        self.issue = None

    def recover(self):
        with self.s.transaction() as db:
            for job in self.s.items(db, "jobs"):
                if job["status"] in ("preparing", "running", "validating"):
                    if job["kind"] in {"investigation", "optimization_research"}:
                        target = self.s.get(db, job["target_id"], "investigations")
                        if target.get("report_id"):
                            self.lab.end(db, job, target["status"], target["reason"])
                            continue
                        if job["kind"] == "investigation" and target.get("baseline_job_id"):
                            self.lab.end(db, job, "completed", "The reference measurement was queued.")
                            continue
                        if target.get("finish_requested_at") and target["status"] in investigations.ACTIVE:
                            self.lab.end(db, job, "interrupted", "Agent restarted while saving findings.")
                            investigations.queue_research(self.lab, db, target)
                            continue
                    self.s.update(
                        db,
                        job["target_id"],
                        status="interrupted",
                        reason="Agent stopped during this attempt.",
                    )
                    self.lab.end(db, job, "interrupted", "Agent stopped during this attempt.")
            db.execute("DELETE FROM lease")
            for session in self.s.items(db, "sessions"):
                if session["status"] in ("running", "pausing", "paused"):
                    rid = session.get("active_id")
                    if rid:
                        exp = self.s.get(db, rid)
                        if exp.get("job_id"):
                            self.lab.cancel(db, exp["job_id"])
                    self.s.update(db, session["id"], active_id=None)
                    self.lab.end(
                        db,
                        session,
                        "paused",
                        "Agent restarted. Resume to consider the next eligible candidate.",
                    )

    def start(self):
        self.recover()
        self.thread.start()

    def close(self):
        self.shutdown.set()
        self.thread.join(timeout=12)

    def loop(self):
        while not self.shutdown.is_set():
            try:
                self.connectors()
                self.draft()
                self.plan()
                investigations.advance(self.lab)
                worked = self.step()
                self.issue = None
            except Exception as exc:  # noqa: BLE001 - persist failures at the job boundary
                self.issue = f"{type(exc).__name__}: {exc}"[:500]
                worked = False
            if not worked:
                self.shutdown.wait(0.25)

    def connectors(self):
        """Reserve each explicitly selected call durably before network access."""
        from . import science

        with self.s.connection() as db:
            pending = [
                x
                for x in self.s.items(db, "sessions", status="running")
                if x["deadline"] > time.time() + 6 and not x["active_id"]
            ]
        for session in pending:
            for kind, setting in (("public", "public_url"), ("provider", "provider_endpoint")):
                if kind == "provider" and session.get("share_source_excerpt"):
                    continue
                if not session.get(setting) or session[kind + "_calls"]:
                    continue
                try:
                    fd = accelerator_lock()
                except BlockingIOError:
                    return
                try:
                    with self.s.transaction() as db:
                        state = self.s.get(db, session["id"])
                        if state["status"] != "running" or state[kind + "_calls"]:
                            continue
                        self.s.update(db, state["id"], **{kind + "_calls": 1})
                        self.s.event(
                            db,
                            state["id"],
                            "research",
                            "Reserved the single authorized " + kind + " request.",
                        )
                        run = self.s.get(db, state["run_id"])
                        engine = self.s.get(db, run["engine_id"])
                        refs = [
                            i["id"] for i in self.lab.evidence(db, "prefill", engine["id"]) if i.get("id")
                        ]
                    if kind == "public":
                        note = science.public_note(session[setting], enabled=True)
                    else:
                        note = science.local_suggestion(
                            session[setting],
                            session["provider_model"],
                            adapter=engine["kind"],
                            metric=session["objective"],
                            allowed=[128, 256, 512, 1024, 4096],
                            evidence_ids=refs,
                            enabled=True,
                        )
                    with self.s.transaction() as db:
                        self.s.add(
                            db,
                            "evidence",
                            {**note, "engine_id": engine["id"], "session_id": state["id"]},
                            {"session": state["id"]},
                        )
                        if kind == "provider":
                            self.s.update(db, state["id"], provider_delta=note["delta"])
                except (OSError, ValueError) as exc:
                    with self.s.transaction() as db:
                        self.s.event(db, session["id"], "research_unavailable", str(exc)[:300])
                finally:
                    os.close(fd)

    @staticmethod
    def source_due(session):
        return (
            session.get("review_source")
            and not session.get("source_checked")
            and (session["attempts"] > 0 or session["max_candidates"] == 1)
            and session["attempts"] < session["max_candidates"]
            and session["deadline"] > time.time() + 6
        )

    def draft(self):
        """Freeze at most one reviewable source proposal under a finite session policy."""
        from . import science

        with self.s.connection() as db:
            pending = [
                s
                for s in self.s.items(db, "sessions", status="running")
                if self.source_due(s) and not s["active_id"]
            ]
        for session in pending:
            try:
                fd = accelerator_lock()
            except BlockingIOError:
                return
            try:
                with self.s.transaction() as db:
                    session = self.s.get(db, session["id"])
                    if session["status"] != "running" or session.get("source_checked"):
                        continue
                    self.s.update(db, session["id"], source_checked=True)
                    run = self.s.get(db, session["run_id"])
                    engine = self.s.get(db, run["engine_id"])
                    scope = {
                        "run_id": run["id"],
                        "workload_id": run["workload_id"],
                        "adapter": engine["kind"],
                        "metrics": run["metrics"],
                        "effective_config": run.get("effective_config", {}),
                    }
                    refs = self.lab.evidence(db, "clear_cache", engine["id"])
                    proposal = science.source_proposal(engine.get("snapshot"), scope, evidence=refs)
                    if not proposal or any(
                        (e.get("hypothesis") or {}).get("signature") == proposal["signature"]
                        for e in self.s.items(db, "experiments", run_id=run["id"])
                    ):
                        self.s.event(
                            db,
                            session["id"],
                            "source_skipped",
                            "The source rule has no new applicable proposal for this baseline.",
                        )
                        continue
                    self.s.update(db, session["id"], attempts=session["attempts"] + 1)
                    use_provider = bool(
                        session.get("share_source_excerpt") and not session["provider_calls"]
                    )
                    if use_provider:
                        self.s.update(db, session["id"], provider_calls=1)
                    self.s.event(
                        db, session["id"], "reserved", "Reserved one attempt for a scoped source proposal."
                    )
                if use_provider:
                    proposal = science.source_proposal(
                        engine["snapshot"],
                        scope,
                        evidence=refs,
                        provider={
                            "endpoint": session["provider_endpoint"],
                            "model": session["provider_model"],
                            "enabled": True,
                            "share_excerpt": True,
                        },
                    )
                with self.s.transaction() as db:
                    status = self.s.get(db, session["id"])
                    if status["status"] != "running" or time.time() >= status["deadline"]:
                        self.s.event(
                            db,
                            session["id"],
                            "source_interrupted",
                            "The proposal ended after a stop, pause or deadline.",
                        )
                        continue
                    hypothesis = self.s.add(db, "hypotheses", proposal, {"session": session["id"]})
                    self.lab.experiment(
                        db,
                        {**session, "patch": proposal["patch"], "allowed_paths": proposal["allowed_paths"]},
                        session,
                        hypothesis,
                    )
                    self.s.event(
                        db,
                        session["id"],
                        "review",
                        "Staged a scoped diff for human review. Configuration research can continue.",
                    )
            except (ValueError, OSError, Problem) as exc:
                with self.s.transaction() as db:
                    self.s.event(db, session["id"], "source_unavailable", str(exc)[:400])
                    self.s.update(db, session["id"], failures=session["failures"] + 1)
            finally:
                os.close(fd)

    def plan(self):
        from . import science

        with self.s.transaction() as db:
            for session in self.s.items(db, "sessions"):
                if session["status"] not in ("running", "pausing"):
                    continue
                exp = None
                if session["active_id"]:
                    exp = self.s.get(db, session["active_id"])
                    if exp["status"] in ("queued", "preparing", "running", "validating"):
                        continue
                    failed = exp["status"] in ("failed", "interrupted")
                    session = self.s.update(
                        db,
                        session["id"],
                        active_id=None,
                        failures=session["failures"] + int(failed),
                        phase="planning",
                    )
                    if exp.get("guard"):
                        self.lab.end(db, session, "paused", exp["reason"])
                        continue
                if session["status"] == "pausing":
                    self.lab.end(db, session, "paused", "Paused at a measurement checkpoint.")
                    continue
                reason = None
                if time.time() >= session["deadline"]:
                    reason = "Wall-time budget exhausted."
                elif session["attempts"] >= session["max_candidates"]:
                    reason = "Candidate budget exhausted."
                elif session["failures"] >= session["max_failures"]:
                    reason = "Repeated failures reached the policy limit."
                elif (
                    exp
                    and session["stop_on_target"]
                    and (exp.get("decision") or {}).get("verdict") == "validated improvement"
                ):
                    reason = "Preregistered target reached."
                if reason:
                    self.lab.end(db, session, "completed", reason)
                    continue
                if self.source_due(session):
                    continue
                run = self.s.get(db, session["run_id"])
                engine = self.s.get(db, run["engine_id"])
                prior = self.s.items(db, "experiments", run_id=run["id"])
                history = [
                    {
                        **(e.get("hypothesis") or {}),
                        "delta": e["delta"],
                        "verdict": (e.get("decision") or {}).get("verdict", e["status"]),
                    }
                    for e in prior
                ]
                evidence = self.lab.evidence(db, "prefill", engine["id"])
                scope = {
                    "run_id": run["id"],
                    "tree": engine.get("tree"),
                    "hardware_id": digest(
                        [run["manifest"]["hardware"].get(k) for k in ("chip", "arch", "os_build")]
                    ),
                    "policy": {
                        k: session.get(k)
                        for k in (
                            "objective",
                            "max_peak_memory_bytes",
                            "minimum_effect_pct",
                            "max_ttft_increase_pct",
                            "max_memory_increase_pct",
                        )
                    },
                    "validation_version": 1,
                    "engine_id": engine["id"],
                    "commit": engine.get("commit"),
                    "model_id": run["model_id"],
                    "workload_id": run["workload_id"],
                    "hardware": run["manifest"]["hardware"],
                    "metrics": run["metrics"],
                    "effective_config": run.get("effective_config", {}),
                    "objective": session["objective"],
                }
                choices = science.propose(engine["kind"], scope, history, evidence)
                candidates = [
                    c
                    for c in choices
                    if c.get("eligible", True) and not any(e["delta"] == c["delta"] for e in prior)
                ]
                skipped = [
                    {
                        "delta": c.get("delta"),
                        "reason": c.get("reason") or "Already attempted for this baseline.",
                    }
                    for c in choices
                    if c not in candidates
                ]
                self.s.update(db, session["id"], skipped=skipped)
                if not candidates:
                    self.lab.end(
                        db, session, "completed", "No eligible hypotheses remain for this baseline."
                    )
                    continue
                choice = next(
                    (c for c in candidates if c["delta"] == session.get("provider_delta")), candidates[0]
                )
                hypothesis = self.s.add(db, "hypotheses", choice, {"session": session["id"]})
                exp = self.lab.experiment(db, {**session, "delta": choice["delta"]}, session, hypothesis)
                self.s.update(
                    db,
                    session["id"],
                    attempts=session["attempts"] + 1,
                    active_id=exp["id"],
                    phase="screening",
                )
                self.s.event(
                    db, session["id"], "reserved", "Reserved one attempt and queued its frozen plan."
                )

    def step(self):
        with self.s.connection() as db:
            jobs = self.s.items(db, "jobs", status="queued")
        if not jobs:
            return False
        try:
            fd = accelerator_lock()
        except BlockingIOError:
            return False
        try:
            with self.s.transaction() as db:
                job = self.s.get(db, jobs[-1]["id"])
                if job["status"] != "queued":
                    return False
                attempt = uuid.uuid4().hex
                db.execute("INSERT INTO lease VALUES('accelerator',?,?,?)", (job["id"], attempt, now()))
                job = self.s.update(db, job["id"], attempt_id=attempt, status="preparing", started_at=now())
                self.s.event(db, job["id"], "preparing", "Acquired the exclusive measurement lease.")
            started = time.monotonic()
            try:
                outcome = self.execute(job)
                state, reason, guard = "completed", "Execution completed.", False
                if job["kind"] == "optimization_research":
                    reason = "Optimization report ready."
                    if outcome == "partial":
                        state, reason = "stopped", "Stopped by user. Partial report ready."
            except Exception as exc:  # noqa: BLE001 - persist failures at the job boundary
                state = "failed"
                if isinstance(exc, Problem) and exc.code == "finish_research":
                    state = "cancelled"
                elif isinstance(exc, Problem) and exc.code in ("cancelled", "paused", "interrupted"):
                    state = exc.code if exc.code != "paused" else "interrupted"
                reason = str(exc)[:1200] or type(exc).__name__
                guard = getattr(exc, "code", None) in (
                    "resource_guard",
                    "memory_pressure",
                    "disk_pressure",
                    "thermal_pressure",
                )
            with self.s.transaction() as db:
                target = self.s.get(db, job["target_id"])
                if (
                    job["kind"] == "investigation"
                    and target.get("finish_requested_at")
                    and target["status"] in {"queued", "preparing"}
                ):
                    investigations.queue_research(self.lab, db, target)
                elif (job["kind"] != "investigation" or state != "completed") and not target.get(
                    "report_id"
                ):
                    self.s.update(db, job["target_id"], status=state, reason=reason, guard=guard)
                self.s.update(
                    db,
                    job["id"],
                    status=state,
                    reason=reason,
                    elapsed_seconds=time.monotonic() - started,
                    finished_at=now(),
                )
                self.s.event(db, job["id"], state, reason)
                db.execute("DELETE FROM lease WHERE job=?", (job["id"],))
            return True
        finally:
            os.close(fd)

    def execute(self, job):
        from . import adapters, science

        rid = job["target_id"]
        with self.s.transaction() as db:
            target = self.s.get(db, rid)
            if (
                job["kind"] in {"investigation", "optimization_research"}
                and target["status"] == "cancelled"
            ):
                raise Problem("cancelled", "The investigation was cancelled.")
            self.s.update(db, job["id"], status="running")
            self.s.event(db, job["id"], "running", "Started the frozen plan.")
            preparing_investigation = job["kind"] == "investigation"
            if preparing_investigation:
                label = "Checking the selected checkpoint and engine."
                self.s.update(
                    db,
                    rid,
                    status="preparing",
                    **(
                        {
                            "research_progress": investigations.research_progress(
                                target["research"], "preparing", label
                            )
                        }
                        if target.get("research") is not None
                        else {}
                    ),
                )
                self.s.event(db, rid, "preparing", label)
                session = None
                sid = None
            elif job["kind"] == "optimization_research":
                run = self.s.get(db, target["run_id"]) if target.get("run_id") else {}
                engine_id = run.get("engine_id") or target.get("engine_id")
                engine = self.s.get(db, engine_id) if engine_id else {"kind": target["adapter"]}
                model = self.s.get(db, run["model_id"]) if run else {"name": target["name"]}
                workload = self.s.get(db, run["workload_id"]) if run else {}
                session = None
                sid = None
            elif job["kind"] != "index":
                self.s.update(db, rid, status="running")
                run = target if job["kind"] == "baseline" else self.s.get(db, target["run_id"])
                engine = self.s.get(db, run["engine_id"])
                model = self.s.get(db, run["model_id"])
                workload = self.s.get(db, run["workload_id"])
                sid = target.get("session_id")
                session = self.s.get(db, sid) if sid else None
        if job["kind"] == "index":
            with self.s.connection() as db:
                coverage = science.index_snapshot(db, target["snapshot"])
            with self.s.transaction() as db:
                self.s.update(db, rid, coverage=coverage)
            return
        limit = target.get("plan", {}).get("per_job_seconds", 600)
        if session:
            limit = min(limit, session["deadline"] - time.time())
        deadline = time.monotonic() + limit
        last_poll = 0.0
        stopped = None

        def check(force=False):
            nonlocal last_poll, stopped
            if stopped:
                raise stopped
            if self.shutdown.is_set():
                raise Problem("interrupted", "Agent stopped at a checkpoint.")
            if time.monotonic() >= deadline:
                raise Problem("timeout", "The job or session wall-time budget expired.")
            if force or time.monotonic() - last_poll > 0.5:
                last_poll = time.monotonic()
                with self.s.transaction() as db:
                    j = self.s.get(db, job["id"])
                    db.execute("UPDATE lease SET heartbeat=? WHERE job=?", (now(), job["id"]))
                    if j.get("cancel_requested"):
                        raise Problem("cancelled", "Cancelled by user.")
                    if preparing_investigation and self.s.get(db, rid).get("finish_requested_at"):
                        raise Problem("finish_research", "Stopped before the baseline started.")
                    if session and self.s.get(db, sid)["status"] == "pausing" and force:
                        raise Problem("paused", "Session paused at a bounded checkpoint.")
                issue = disk_guard(self.s.root)
                if issue:
                    raise Problem("resource_guard", issue)
                if job["kind"] == "source_smoke" and memory_pressure_level() in (2, 4):
                    raise Problem(
                        "memory_pressure", "macOS reports memory pressure. The source worker was stopped."
                    )

        def cancelled():
            nonlocal stopped
            try:
                check()
            except Problem as exc:
                stopped = exc
                return True
            return False

        if job["kind"] == "optimization_research":
            from . import research_agent

            return research_agent.execute(self.lab, target, run, engine, model, workload, check)
        check(True)
        if preparing_investigation:
            investigations.prepare(self.lab, target, check)
            return
        if job["kind"] == "operation_trace":
            from . import operation_trace

            return operation_trace.execute(
                self.s, target, run, model, workload, check, cancelled, timeout=min(300, limit)
            )
        runtime_profile = run.get("runtime_profile")
        hardware = adapters.hardware_profile()
        manifest = {
            "version": 1,
            "fixture": run["fixture"],
            "adapter": engine["kind"],
            "engine": engine,
            "model": model,
            "hardware": hardware,
            "workload": workload,
            "clock": "monotonic",
            "condition": "fresh process and model per trial; OS caches uncontrolled",
            "quality": "Exact greedy token IDs, output length and stopping reason",
            "protocol": "paired-v1",
            **({"runtime_profile": runtime_profile} if runtime_profile else {}),
        }
        with self.s.transaction() as db:
            self.s.update(db, rid, manifest=manifest)
        if job["kind"] == "profile":
            from .adapters.profiles import capture_cpu, import_profile

            dest = self.s.root / "profiles"
            if target.get("path"):
                captured = import_profile(target["path"], dest, run["id"], target["phase"])
            else:
                captured = capture_cpu(
                    engine,
                    model,
                    workload,
                    destination=dest,
                    run_id=run["id"],
                    cancelled=cancelled,
                    timeout=min(120, limit),
                    runtime_profile=runtime_profile,
                )
            check(True)
            with self.s.transaction() as db:
                self.s.update(db, rid, capture=captured)
                self.s.add(
                    db,
                    "evidence",
                    {
                        "engine_id": engine["id"],
                        "run_id": run["id"],
                        "profile_id": rid,
                        "kind": "profile",
                        "phase": captured["phase"],
                        "text": captured["coverage"],
                        "sha256": captured["sha256"],
                        "spans": captured["spans"],
                        "confidence": "Supplementary capture with a user-selected run association.",
                    },
                    {"profile": rid},
                )
            return
        if job["kind"] == "source_smoke":
            from .science.worker import run_worker_pair

            approval = target["approval"]
            result = run_worker_pair(
                engine["snapshot"],
                target["review"],
                self.s.root / "sources",
                approved_digest=approval["digest"],
                contract=approval["contract"],
                model=approval["model"],
                manifest={
                    "revision": engine["commit"],
                    "model_fingerprint": model["fingerprint"],
                    "workload": workload,
                    "plan": target["plan"],
                },
                wall_seconds=min(480, int(deadline - time.monotonic())),
                cancelled=cancelled,
            )
            with self.s.transaction() as db:
                self.s.artifact(db, result, "source-smoke.json", rid)
                self.s.update(
                    db,
                    rid,
                    decision={
                        "phase": "smoke",
                        "verdict": "incomplete",
                        "quality": "unverified",
                        "reasons": [
                            "Scoped worker smoke pair completed. Independent quality and paired confirmation are required."
                        ],
                    },
                )
            return
        scratch = self.s.root / "attempts" / job["attempt_id"]
        scratch.mkdir(mode=0o700, parents=True)

        last_phase = -1
        loaded_at = None
        live_baseline = job["kind"] == "baseline" and not run["fixture"]

        def report_progress(phase):
            nonlocal last_phase, loaded_at
            order = list(MEASUREMENT_PHASES).index(phase)
            if order <= last_phase:
                return
            last_phase = order
            at = now()
            if loaded_at is None and phase in {"model_ready", "generating", "saving_measurement"}:
                loaded_at = at
            with self.s.transaction() as db:
                self.s.update(
                    db,
                    job["id"],
                    measurement_phase=phase,
                    measurement_phase_at=at,
                    model_loaded_at=loaded_at,
                )
                self.s.event(db, job["id"], phase, MEASUREMENT_PHASES[phase])
                if investigation_id := run.get("investigation_id"):
                    item = self.s.get(db, investigation_id, "investigations")
                    if item.get("research") is not None and not item.get("finish_requested_at"):
                        self.s.update(
                            db,
                            investigation_id,
                            research_progress=investigations.research_progress(
                                item["research"], "benchmarking", MEASUREMENT_PHASES[phase]
                            ),
                        )

        def measure(case, delta, side, selected_engine=None, *, selected_profile=None):
            check(True)
            measured_engine = selected_engine or engine
            measured_profile = selected_profile if selected_profile is not None else runtime_profile
            spec = dict(workload)
            if case == "held-out":
                spec["prompt"] = spec["held_out_prompt"]
            if live_baseline:
                report_progress("launching_runtime")
            try:
                measured = adapters.benchmark(
                    measured_engine,
                    model,
                    spec,
                    delta,
                    cancelled=cancelled,
                    timeout=min(
                        300 if job["kind"] == guided_comparison.SOURCE else limit,
                        max(0.1, deadline - time.monotonic()),
                    ),
                    workdir=scratch,
                    progress=report_progress if live_baseline else None,
                    **({"runtime_profile": measured_profile} if measured_profile else {}),
                )
            except Exception:
                check(True)
                raise
            if live_baseline:
                report_progress("saving_measurement")
            check()
            identity = digest(
                {
                    "tree": measured_engine.get("tree"),
                    "runtime": measured_engine.get("runtime_digest"),
                    "model": model.get("fingerprint"),
                    "workload": spec,
                    "hardware": [hardware.get("chip"), hardware.get("arch"), hardware.get("os_build")],
                    "protocol": manifest["protocol"],
                    **({"runtime_profile": measured_profile} if measured_profile else {}),
                }
            )
            with self.s.transaction() as db:
                if session:
                    usage = self.s.get(db, sid)["consumed_bytes"] + len(encode(measured).encode())
                    if usage > session["artifact_budget_bytes"]:
                        raise Problem(
                            "resource_guard",
                            "The session reached its artifact budget. Export partial evidence.",
                        )
                    self.s.update(db, sid, consumed_bytes=usage)
                artifact = self.s.artifact(db, measured, f"{case}-{side}.json", rid)
                if job["kind"] == "baseline" and engine["kind"] == "mlxl3":
                    findings = science.runtime_inventory(
                        db,
                        engine.get("snapshot"),
                        engine_commit=engine["commit"],
                        run_id=run["id"],
                        workload_id=run["workload_id"],
                        artifact_sha256=artifact["sha256"],
                        measurement=measured,
                    )
                    for finding in findings:
                        self.s.add(
                            db,
                            "evidence",
                            {**finding, "engine_id": engine["id"]},
                            {"run": run["id"], "raw": artifact["id"]},
                        )
                row = self.s.add(
                    db,
                    "samples",
                    {
                        "owner_id": rid,
                        "case": case,
                        "side": side,
                        "metrics": measured["metrics"],
                        "artifact_id": artifact["id"],
                        "artifact_sha256": artifact["sha256"],
                    },
                    {"owner": rid, "raw": artifact["id"]},
                )
            return {
                **row,
                "run_id": row["id"],
                "identity": identity,
                "quality": measured.get("quality", {}),
                "prompt_tokens": measured.get("prompt_tokens"),
                "effective_config": measured.get("effective_config", {}),
                "metric_info": measured.get("metric_info", measured.get("provenance", {})),
                **(
                    {"mtp_execution": guided_comparison._mtp_execution(measured)}
                    if job["kind"] == guided_comparison.SOURCE and target.get("setting")
                    else {}
                ),
            }

        if job["kind"] == "baseline":
            sample = measure("primary", {}, "baseline")
            with self.s.transaction() as db:
                self.s.update(
                    db,
                    rid,
                    metrics=sample["metrics"],
                    samples=[sample],
                    quality=sample["quality"],
                    effective_config=sample["effective_config"],
                    diagnosis="Phase rates describe this workload. Dispatch traces or a controlled comparison are needed to attribute a bottleneck.",
                )
            return
        if job["kind"] == guided_comparison.SOURCE:
            guided_comparison.execute(self.s, target, run, hardware, check, measure)
            return
        plan = {k: v for k, v in target["plan"].items() if k not in ("per_job_seconds", "objective")}
        if workload["prompt"] == workload["held_out_prompt"]:
            raise Problem("held_out_required", "Choose a distinct held-out prompt before comparing.")
        all_pairs = []
        for phase, count, cases in (
            ("screening", 2, ["primary"]),
            ("confirmation", 8, ["primary", "held-out"]),
        ):
            current = []
            with self.s.transaction() as db:
                if sid:
                    self.s.update(db, sid, phase=phase)
                self.s.event(db, job["id"], phase, f"Started {phase} with fresh controls.")
            for case in cases:
                for side in ("baseline", "candidate"):
                    measure(case, {} if side == "baseline" else target["delta"], "warmup-" + side)
                for order in science.paired_order(count):
                    pair = {
                        "case": case,
                        "phase": phase,
                        "held_out": case == "held-out",
                        "order": order,
                        "valid": True,
                    }
                    for side in order:
                        pair[side] = measure(case, {} if side == "baseline" else target["delta"], side)
                    current.append(pair)
                    all_pairs.append(pair)
                    with self.s.transaction() as db:
                        self.s.update(db, rid, pairs=all_pairs)
                        self.s.event(db, job["id"], phase, f"Saved {case} pair {len(current)}.")
            phase_plan = {
                **plan,
                "required_cases": cases,
                "held_out_cases": ["held-out"] if phase == "confirmation" else [],
            }
            decision = science.compare(current, phase_plan, phase)
            with self.s.transaction() as db:
                self.s.update(db, rid, decision=decision, **{phase: decision})
                self.s.event(db, job["id"], "validating", decision["verdict"])
            if decision["verdict"] != "promising" or target.get("investigation_id"):
                break
