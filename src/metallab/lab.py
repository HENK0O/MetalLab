"""Workspace registration and durable research controls."""

import time
from pathlib import Path

from .contracts import Plan, WorkloadInput
from .engine_lifecycle import require_active_engine
from .store import Problem, digest


class Lab:
    def __init__(self, store):
        self.s = store

    def job(self, db, kind, target):
        job = self.s.add(
            db,
            "jobs",
            {"kind": kind, "target_id": target, "status": "queued", "attempt_id": None},
            {"target": target},
        )
        self.s.event(db, job["id"], "queued", f"Queued {kind}.")
        return job

    def fixture(self):
        with self.s.transaction() as db:
            existing = self.s.items(db, "engines")
            if existing and existing[0].get("kind") == "fixture":
                return
            if any(self.s.items(db, k) for k in ("engines", "models", "workloads", "jobs")):
                raise Problem(
                    "workspace_in_use", "Start a separate empty workspace for the synthetic fixture.", 409
                )
            engine = self.s.add(
                db,
                "engines",
                {
                    "name": "Fixture text engine",
                    "kind": "fixture",
                    "adapter": "fixture",
                    "commit": "fixture-v1",
                    "tree": "fixture-v1",
                    "fixture": True,
                },
            )
            model = self.s.add(
                db,
                "models",
                {
                    "name": "Synthetic token model",
                    "kind": "fixture",
                    "fixture": True,
                    "fingerprint": digest("fixture model v1"),
                },
            )
            work = self.s.add(
                db,
                "workloads",
                WorkloadInput(
                    name="Short greedy decode", prompt="Explain how a cache works.", max_tokens=32
                ).model_dump(),
            )
            ref = {"engine_id": engine["id"], "model_id": model["id"], "workload_id": work["id"]}
            self.baseline(db, ref)
            self.s.add(
                db,
                "evidence",
                {
                    "engine_id": engine["id"],
                    "kind": "fixture",
                    "path": "fixture/prefill",
                    "symbol": "prefill_step_size",
                    "text": "Synthetic scenario varies prefill scheduling. Runtime activation requires measurement.",
                    "confidence": "Synthetic test input",
                    "phase": "prefill",
                    "fixture": True,
                },
            )

    def ensure_real(self, db):
        if any(e.get("fixture") for e in self.s.items(db, "engines")):
            raise Problem("fixture_workspace", "Register real inputs in a separate empty workspace.", 409)

    def prepare_engine(self, params):
        from . import adapters, discovery, science

        source = Path(params["path"]).expanduser().resolve(strict=True)
        if source == self.s.root or source in self.s.root.parents or self.s.root in source.parents:
            raise Problem("overlap", "Keep the workspace and input checkout in separate directories.")
        revision = params.get("revision")
        runtime = params.get("executable")
        if not runtime:
            found = discovery.find_engine(params["adapter"], project_root=source)
            runtime = found.get("executable")
            revision = revision or found.get("revision")
        snap = science.snapshot(source, revision or "HEAD", self.s.root / "sources")
        engine = adapters.register_engine(params["adapter"], str(snap["path"]), snap["commit"], runtime)
        return {
            **engine,
            "adapter": params["adapter"],
            "name": source.name,
            "source_path": str(source),
            "snapshot": snap,
            "fixture": False,
        }

    def save_engine(self, db, prepared):
        item = self.s.add(db, "engines", prepared)
        if prepared.get("snapshot"):
            self.job(db, "index", item["id"])
        return item

    def engine(self, db, params):
        self.ensure_real(db)
        return self.save_engine(db, self.prepare_engine(params))

    def prepare_model(self, path):
        from . import adapters

        model = adapters.inspect_model(path, cache_dir=self.s.root / "manifests")
        return {**model, "name": Path(path).name, "fixture": False}

    def model(self, db, params):
        self.ensure_real(db)
        return self.s.add(db, "models", self.prepare_model(params["path"]))

    def baseline(self, db, inputs, *, investigation_id=None, runtime_profile=None, repeat_run_id=None):
        engine, model, workload = (
            self.s.get(db, inputs[k], kind)
            for k, kind in (("engine_id", "engines"), ("model_id", "models"), ("workload_id", "workloads"))
        )
        require_active_engine(engine)
        fixture = bool(engine.get("fixture"))
        if engine["kind"] != model["kind"] or fixture != bool(model.get("fixture")):
            raise Problem("incompatible_model", "Choose a model compatible with this engine.")
        run = self.s.add(
            db,
            "runs",
            {
                **inputs,
                **({"repeat_run_id": repeat_run_id} if repeat_run_id else {}),
                "name": workload["name"],
                "fixture": fixture,
                "status": "queued",
                "metrics": {},
                "investigation_id": investigation_id,
                **({"runtime_profile": runtime_profile} if runtime_profile else {}),
            },
            {
                **inputs,
                **({"investigation": investigation_id} if investigation_id else {}),
                **({"repeat_of": repeat_run_id} if repeat_run_id else {}),
            },
        )
        job = self.job(db, "baseline", run["id"])
        return self.s.update(db, job["id"], run_id=run["id"])

    def repeat_baseline(self, db, rid):
        run = self.check_baseline(db, rid)
        profile = run.get("runtime_profile") or (run.get("manifest") or {}).get("runtime_profile")
        return self.baseline(
            db,
            {key: run[key] for key in ("engine_id", "model_id", "workload_id")},
            runtime_profile=profile,
            repeat_run_id=rid,
        )

    def check_baseline(self, db, rid, *, require_active=True):
        run = self.s.get(db, rid, "runs")
        if run["status"] != "completed":
            raise Problem("baseline_required", "Select a completed baseline.", 409)
        if require_active:
            require_active_engine(self.s.get(db, run["engine_id"], "engines"))
        return run

    def experiment(self, db, params, session=None, hypothesis=None, *, investigation_id=None):
        from . import science

        run = self.check_baseline(db, params["run_id"])
        engine = self.s.get(db, run["engine_id"], "engines")
        if not params.get("patch") and engine.get("kind") not in ("mlx-lm", "fixture"):
            raise Problem("unavailable_recipe", "This adapter has no verified configuration recipe.")
        if params.get("delta") == {
            "prefill_step_size": run.get("effective_config", {}).get("prefill_step_size", 2048)
        }:
            raise Problem("duplicate_config", "The proposed configuration matches the baseline.")
        plan = {**Plan().model_dump(), **{k: v for k, v in params.items() if k in Plan.model_fields}}
        plan.update(
            metric=plan["objective"],
            direction="higher",
            required_cases=["primary", "held-out"],
            held_out_cases=["held-out"],
            min_pairs=8,
        )
        if plan.get("max_peak_memory_bytes") is None:
            plan.pop("max_peak_memory_bytes", None)
        links = {"baseline": run["id"]}
        if session:
            links["session"] = session["id"]
        if investigation_id:
            links["investigation"] = investigation_id
        obj = self.s.add(
            db,
            "experiments",
            {
                "name": "Source proposal" if params.get("patch") else "Prefill step size",
                "run_id": run["id"],
                "fixture": run["fixture"],
                "status": "queued",
                "delta": params.get("delta", {}),
                "plan": plan,
                "session_id": session["id"] if session else None,
                "hypothesis": hypothesis,
                "pairs": [],
                "investigation_id": investigation_id,
            },
            links,
        )
        if params.get("patch"):
            if not engine.get("snapshot"):
                raise Problem("source_required", "Register a Git engine snapshot for source review.")
            review = science.review_patch(
                engine["snapshot"],
                self.s.root / "sources",
                params["patch"],
                params["allowed_paths"],
                obj["id"],
            )
            return self.s.update(
                db, obj["id"], review=review, patch=review["patch"], status="awaiting_approval"
            )
        job = self.job(db, "experiment", obj["id"])
        return self.s.update(db, obj["id"], job_id=job["id"])

    def session(self, db, params):
        run = self.check_baseline(db, params["run_id"])
        active = [
            s for s in self.s.items(db, "sessions") if s["status"] in ("running", "paused", "pausing")
        ]
        if active:
            raise Problem("session_active", "Stop the current session before starting another.", 409)
        obj = self.s.add(
            db,
            "sessions",
            {
                **params,
                "fixture": run["fixture"],
                "status": "running",
                "phase": "planning",
                "attempts": 0,
                "failures": 0,
                "reason": None,
                "deadline": time.time() + params["wall_seconds"],
                "active_id": None,
                "consumed_bytes": 0,
                "skipped": [],
                "allowed_types": ["config", "source review"] if params.get("review_source") else ["config"],
                "provider_calls": 0,
                "public_calls": 0,
            },
            {"baseline": run["id"]},
        )
        self.s.event(db, obj["id"], "running", "Research authorized for a finite configuration search.")
        return obj

    def control(self, db, rid, action):
        session = self.s.get(db, rid, "sessions")
        state = session["status"]
        if action == "resume" and state == "paused":
            if session["deadline"] <= time.time():
                return self.end(db, session, "completed", "Wall-time budget exhausted.")
            new, reason = "running", "Resumed by user."
        elif action == "pause" and state == "running":
            new, reason = (
                ("pausing" if session["active_id"] else "paused"),
                "Pause requested at the next checkpoint.",
            )
        elif action == "stop" and state in ("running", "paused", "pausing"):
            if session["active_id"]:
                exp = self.s.get(db, session["active_id"])
                if exp.get("job_id"):
                    self.cancel(db, exp["job_id"])
            new, reason = "stopped", "Stopped by user."
        else:
            raise Problem("invalid_transition", f"Cannot {action} a {state} session.", 409)
        return self.end(db, session, new, reason)

    def end(self, db, obj, state, reason):
        self.s.event(db, obj["id"], state, reason)
        return self.s.update(db, obj["id"], status=state, reason=reason, phase=state)

    def cancel(self, db, rid):
        job = self.s.get(db, rid, "jobs")
        if job["status"] == "queued":
            self.s.update(db, job["target_id"], status="cancelled")
            return self.end(db, job, "cancelled", "Cancelled before dispatch.")
        if job["status"] in ("preparing", "running", "validating"):
            return self.s.update(db, rid, cancel_requested=True)
        return job

    def evidence(self, db, query, engine_id=None):
        from . import science

        engines = self.s.items(db, "engines")
        items = []
        for engine in engines:
            if engine_id and engine["id"] != engine_id:
                continue
            if engine.get("snapshot") and engine.get("coverage") is not None:
                items.extend(science.search(db, query, engine["snapshot"]["id"], 30))
        for row in self.s.items(db, "evidence"):
            if (not engine_id or row.get("engine_id") == engine_id) and (
                not query or query.lower() in str(row).lower()
            ):
                items.append(row)
        return items[:100]

    def state(self):
        from . import science

        with self.s.connection() as db:
            state = {
                k: self.s.items(db, k)
                for k in (
                    "engines",
                    "models",
                    "workloads",
                    "jobs",
                    "runs",
                    "experiments",
                    "investigations",
                    "sessions",
                    "hypotheses",
                    "profiles",
                    "artifacts",
                )
            }
            for session in state["sessions"]:
                session["remaining_seconds"] = max(0, int(session["deadline"] - time.time()))
            for exp in state["experiments"]:
                exp.pop("pairs", None)
        state.update(
            fixture=any(e.get("fixture") for e in state["engines"]),
            capabilities={
                "worker": science.worker_capability(),
                "adapters": ["mlxl3", "mlx-lm", "fixture"],
            },
            settings={
                "workspace": str(self.s.root),
                "retention": "Keep until manually archived",
                "public_retrieval": False,
                "provider": False,
                "workers": 1,
            },
        )
        return state
