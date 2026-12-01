"""Find local checkpoints and follow a baseline through one guided optimization check."""

import json
from pathlib import Path

from .contracts import EngineInput, ResearchInput, WorkloadInput
from .engine_lifecycle import require_active_engine
from .engine_source import (
    EngineSource,
    choose_engine_source,
    discovered_build_archived,
    verify_engine_selection,
)
from .store import Problem, digest, now

ACTIVE = {"queued", "preparing", "benchmarking", "analyzing", "experimenting"}
WORKING = {"queued", "running", "preparing", "validating"}


def research_progress(options, phase, label, work=None):
    stages = ["preparing", "benchmarking", "source_review"]
    if options.get("public_research"):
        stages.append("public_research")
    if options.get("provider_endpoint"):
        stages.append("local_provider")
    stages.append("writing_report")
    completed = (
        len(stages)
        if phase == "report_ready"
        else stages.index(phase) + int(bool(work and work["completed"] == work["total"]))
    )
    return {
        "phase": phase,
        "label": label,
        "completed": completed,
        "total": len(stages),
        **({"work": work} if work else {}),
    }


def registered_engine(store, db, kind, engine_id=None):
    if engine_id:
        engine = require_active_engine(store.get(db, engine_id, "engines"))
        if engine["kind"] != kind:
            raise Problem("incompatible_engine", "Choose an engine that supports this model format.")
        return engine
    installed = None
    for engine in store.items(db, "engines"):
        if (
            engine["kind"] != kind
            or engine.get("archived_at")
            or not engine.get("runtime")
            or not Path(engine["runtime"]).is_file()
        ):
            continue
        if engine.get("path") and Path(engine["path"]).is_dir():
            return engine
        if engine.get("runtime_only") and installed is None:
            installed = engine
    return installed


def engine_source_for_model(lab, model_path, engine_id=None):
    from . import discovery

    model = discovery.inspect_candidate(model_path)
    if not model or not model["ready"] or model["kind"] not in {"mlxl3", "mlx-lm"}:
        source = EngineSource(
            "unsupported", None, (model or {}).get("reason") or "Choose a supported local text checkpoint."
        )
        return model, source
    adapter = model["kind"]
    with lab.s.connection() as db:
        explicit = registered_engine(lab.s, db, adapter, engine_id) if engine_id else None
        saved = [] if explicit else lab.s.items(db, "engines")
    return model, choose_engine_source(adapter, saved, explicit=explicit)


def search_models(lab, folder):
    from . import discovery

    with lab.s.connection() as db:
        lab.ensure_real(db)
        saved = {kind: registered_engine(lab.s, db, kind) for kind in ("mlxl3", "mlx-lm")}
        engines = lab.s.items(db, "engines")
        registered_models = lab.s.items(db, "models") if folder is None else []
    result = discovery.find_models(folder=folder)
    seen = {item["path"] for item in result["items"]}
    for registration in registered_models:
        if registration["path"] not in seen:
            candidate = discovery.inspect_candidate(registration["path"])
            if candidate and candidate["path"] not in seen:
                candidate["source"] = "Registered model"
                result["items"].insert(0, candidate)
                seen.add(candidate["path"])
    readiness = {}
    for model in result["items"]:
        kind = model["kind"]
        if not model["ready"]:
            model.update(engine_ready=False, engine_reason=model["reason"])
            continue
        if kind not in readiness:
            readiness[kind] = (
                {"ready": True, "reason": f"Uses your registered {saved[kind]['adapter']} engine."}
                if saved[kind]
                else discovery.find_engine(kind, project_root=Path.cwd())
            )
            if not saved[kind] and discovered_build_archived(readiness[kind], engines):
                readiness[kind] = {
                    "ready": False,
                    "reason": "The detected build is archived. Register it again to use it for new work.",
                }
        info = readiness[kind]
        model.update(engine_ready=info["ready"], engine_reason=info.get("reason"))
    return result


def queue(lab, db, params, *, automatic: EngineSource | None = None):
    from . import discovery

    lab.ensure_real(db)
    candidate = discovery.inspect_candidate(params["model_path"])
    if not candidate or not candidate["ready"]:
        raise Problem(
            "unsupported_model",
            (candidate or {}).get("reason") or "Choose a supported local text checkpoint.",
        )
    path = candidate["path"]
    if any(row["status"] in ACTIVE for row in lab.s.items(db, "investigations")):
        raise Problem(
            "investigation_active", "Wait for the current optimization check or cancel it first.", 409
        )
    research = params.get("research")
    if research and research.get("profile") == "desktop" and candidate["kind"] != "mlxl3":
        raise Problem("unsupported_profile", "MLXL3 Desktop settings apply to EXL3 models.")
    engine = None
    selection = None
    if research is not None and not (research.get("checkout") or params.get("engine_id")):
        adapter = candidate["kind"]
        automatic = automatic or choose_engine_source(adapter, lab.s.items(db, "engines"))
        if automatic.status != "matched":
            raise Problem("engine_source_required", automatic.reason, 409)
        expected = params.get("engine_selection")
        if automatic.adapter != adapter or (expected and expected != automatic.selection):
            raise Problem(
                "engine_selection_changed",
                "The runtime or its matching source changed. Check the engine selection and try again.",
                409,
            )
        if automatic.engine_id:
            engine = registered_engine(lab.s, db, adapter, automatic.engine_id)
        selection = {
            "path": automatic.path,
            "revision": automatic.revision,
            "executable": automatic.executable,
            "runtime_stamp": automatic.runtime_stamp,
        }
    elif not (research and research.get("checkout")):
        engine = registered_engine(lab.s, db, candidate["kind"], params.get("engine_id"))
    item = lab.s.add(
        db,
        "investigations",
        {
            "name": candidate["name"],
            "model_path": path,
            "adapter": candidate["kind"],
            "engine_id": engine["id"] if engine else None,
            "status": "queued",
            "findings": [],
            **({"measure_only": True} if params.get("measure_only") else {}),
            **({"workload_preset": params["workload_preset"]} if params.get("workload_preset") else {}),
            **({"automatic_engine": selection} if selection is not None else {}),
            **(
                {
                    "research": research,
                    "research_progress": research_progress(research, "preparing", "Waiting to start."),
                }
                if research is not None
                else {}
            ),
        },
        {"engine": engine["id"]} if engine else None,
    )
    job = lab.job(db, "investigation", item["id"])
    return lab.s.update(db, item["id"], job_id=job["id"])


def prepare(lab, item, check):
    from . import discovery

    engine = None
    prepared_engine = None
    pinned = item.get("automatic_engine")
    check(True)
    if pinned:
        verify_engine_selection(pinned)
    if item.get("engine_id"):
        with lab.s.connection() as db:
            engine = require_active_engine(lab.s.get(db, item["engine_id"], "engines"))
        if pinned:
            verify_engine_selection(pinned, engine)
    else:
        research = item.get("research") or {}
        checkout = research.get("checkout")
        if pinned:
            found = {"ready": True, **pinned}
        elif checkout and research.get("runtime"):
            found = {
                "ready": True,
                "path": checkout,
                "executable": research["runtime"],
                "revision": research.get("revision") or "HEAD",
            }
        else:
            found = discovery.find_engine(item["adapter"], project_root=Path.cwd())
        if not checkout:
            with lab.s.connection() as db:
                if discovered_build_archived(found, lab.s.items(db, "engines")):
                    raise Problem(
                        "engine_archived",
                        "The detected build is archived. Register it again to use it for new work.",
                        409,
                    )
        if not found["ready"] and not (checkout and found.get("executable") and found.get("revision")):
            raise Problem("engine_required", found["reason"])
        if checkout or found.get("path"):
            params = EngineInput(
                adapter=item["adapter"],
                path=checkout or found["path"],
                executable=found["executable"],
                revision=research.get("revision") or found["revision"],
            )
            prepared_engine = lab.prepare_engine(params.model_dump())
            if pinned:
                verify_engine_selection(pinned, prepared_engine)
        else:
            from .adapters.identity import register_installed_mlxl3

            prepared_engine = {
                **register_installed_mlxl3(found["executable"], found["revision"]),
                "adapter": "mlxl3",
                "name": found["name"],
                "fixture": False,
            }
    check(True)
    prepared_model = lab.prepare_model(item["model_path"])
    if prepared_model["kind"] != item["adapter"]:
        raise Problem(
            "model_changed", "The checkpoint format changed after discovery. Find local models again."
        )
    check(True)
    if item["adapter"] == "mlx-lm" and not item.get("measure_only"):
        # Long enough for the 128-token chunk recipe to exercise multiple chunks on
        # normal tokenizers. The measured prompt count controls eligibility.
        prompt = "A cache stores frequently used values, so a program can retrieve them quickly. " * 18
    else:
        prompt = "Explain in one sentence how a cache helps a program run faster."
    research = item.get("research")
    profile = None
    if research is not None and item["adapter"] == "mlxl3" and research.get("profile") != "controlled":
        from .adapters import desktop_runtime_profile

        profile = desktop_runtime_profile(prepared_model, engine or prepared_engine)
        if not profile.get("available", False):
            if research.get("profile") == "desktop":
                raise Problem(
                    "profile_unavailable",
                    "No usable MLXL3 Desktop profile was found. Select Controlled baseline or configure the profile in MLXL3 Desktop.",
                )
            profile = None
    limit = prepared_model.get("context_limit")
    preset = item.get("workload_preset")
    if preset:
        from .adapters import preset_workload

        workload = preset_workload(preset, limit if type(limit) is int else None)
        if preset == "sustained" and (not isinstance(limit, int) or limit >= 256):
            workload.update(
                name="Sustained generation",
                prompt="Write a detailed guide to caching in programs. Explain six different caching strategies with a concrete example for each.",
                held_out_prompt="Write a detailed field guide to debugging performance. Describe six investigation techniques with a concrete example for each.",
            )
            workload.pop("suite_version")
        else:
            workload["preset"] = preset
        workload = WorkloadInput(**workload).model_dump()
    else:
        label = "Optimization research baseline" if research is not None else "Quick optimization check"
        workload = WorkloadInput(
            name="Model measurement" if item.get("measure_only") else label,
            prompt=(research or {}).get("prompt") or prompt,
            max_tokens=(research or {}).get("max_tokens", 16),
        ).model_dump()
        if isinstance(limit, int) and limit < 512 and not (research or {}).get("prompt"):
            workload.update(
                prompt="Explain how a cache helps a program.",
                max_tokens=min(workload["max_tokens"], 16, max(1, limit // 4)),
            )
    if research is not None or item.get("measure_only"):
        if not workload.get("preset") and isinstance(limit, int) and limit < 128:
            workload["held_out_prompt"] = "Name a color."
        if workload["prompt"].strip() == workload["held_out_prompt"].strip():
            workload["held_out_prompt"] = "Name a fruit."
    with lab.s.transaction() as db:
        current = lab.s.get(db, item["id"], "investigations")
        job = lab.s.get(db, current["job_id"], "jobs")
        if current["status"] != "preparing" or job.get("cancel_requested"):
            raise Problem("cancelled", "Cancelled before the baseline started.")
        if current.get("finish_requested_at"):
            raise Problem("finish_research", "Stopped before the baseline started.")
        lab.ensure_real(db)
        if engine is None:
            engine = lab.save_engine(db, prepared_engine)
        model = next(
            (
                m
                for m in lab.s.items(db, "models", path=prepared_model["path"])
                if m.get("files") == prepared_model["files"]
            ),
            None,
        ) or lab.s.add(db, "models", prepared_model)
        work = lab.s.add(db, "workloads", workload)
        baseline = lab.baseline(
            db,
            {"engine_id": engine["id"], "model_id": model["id"], "workload_id": work["id"]},
            investigation_id=item["id"],
            runtime_profile=profile,
        )
        lab.s.update(
            db,
            item["id"],
            engine_id=engine["id"],
            status="benchmarking",
            run_id=baseline["run_id"],
            baseline_job_id=baseline["id"],
            **(
                {
                    "research_progress": research_progress(
                        research, "benchmarking", "Waiting for the local engine."
                    )
                }
                if research is not None
                else {}
            ),
        )
        lab.s.event(db, item["id"], "benchmarking", "Queued the reference measurement.")


def cancel(lab, db, rid):
    item = lab.s.get(db, rid, "investigations")
    if item["status"] not in ACTIVE or item.get("report_id"):
        return item
    for field in ("job_id", "baseline_job_id", "experiment_job_id", "analysis_job_id"):
        if item.get(field):
            lab.cancel(db, item[field])
    return lab.end(db, item, "cancelled", "Optimization check cancelled.")


def queue_research(lab, db, item):
    job = lab.job(db, "optimization_research", item["id"])
    lab.s.event(db, item["id"], "analyzing", "Queued research for the optimization report.")
    return lab.s.update(db, item["id"], status="analyzing", analysis_job_id=job["id"])


def _saved_measurement(lab, db, previous, report=None):
    states = {"completed", "stopped"} if report is not None else {"completed"}
    if previous["status"] not in states or not previous.get("run_id"):
        raise Problem("measurement_required", "Choose a completed model measurement.", 409)
    run = lab.check_baseline(db, previous["run_id"])
    engine, model, workload = (
        lab.s.get(db, run[key], kind)
        for key, kind in (("engine_id", "engines"), ("model_id", "models"), ("workload_id", "workloads"))
    )
    manifest = run.get("manifest") or {}
    if (
        run.get("fixture")
        or engine.get("archived_at")
        or not engine.get("snapshot")
        or not run.get("effective_config")
        or any(
            (manifest.get(section) or {}).get(key) != row.get(key) or not row.get(key)
            for section, row, keys in (
                ("engine", engine, ("commit", "runtime_digest")),
                ("model", model, ("fingerprint",)),
            )
            for key in keys
        )
        or any(
            (manifest.get("workload") or {}).get(key) != workload.get(key)
            for key in ("prompt", "seed", "max_tokens", "held_out_prompt")
        )
    ):
        raise Problem(
            "measurement_scope",
            "The measurement needs a matching saved engine source, workload, and settings. Start a new investigation to capture them.",
            409,
        )
    if report is not None:
        from .science.snapshots import _owned

        captured = report.get("baseline") or {}
        if (
            captured.get("id") != run["id"]
            or captured.get("status") != "completed"
            or (report.get("engine") or {}).get("commit") != engine["commit"]
            or (report.get("model") or {}).get("fingerprint") != model["fingerprint"]
            or (report.get("workload") or {}).get("digest")
            != digest([workload["prompt"], workload["seed"], workload["max_tokens"]])
            or captured.get("effective_config", run["effective_config"]) != run["effective_config"]
        ):
            raise Problem("measurement_scope", "The original report and saved measurement differ.", 409)
        try:
            _owned(lab.s.root / "sources", engine["snapshot"])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise Problem("measurement_scope", "The saved engine source is unavailable.", 409) from exc
    return run, engine, model


def _existing_reanalysis(store, db, previous):
    return next(
        (
            row
            for row in store.items(db, "investigations", reanalyzed_report_id=previous["id"])
            if row["status"] in ACTIVE | {"completed", "stopped"}
        ),
        None,
    )


def reanalysis_details(lab, db, previous, report):
    signature = (report.get("result_summary") or {}).get("hypothesis_signature")
    comparisons = []
    for row in lab.s.items(
        db, "experiments", investigation_id=previous["id"], run_id=previous.get("run_id")
    ):
        context = row.get("context") or {}
        hypothesis = row.get("hypothesis") or {}
        if not signature or (context.get("proposal_signature") or hypothesis.get("signature")) != signature:
            continue
        outcome = (row.get("decision") or {}).get("verdict") or (row.get("check") or {}).get("state")
        if outcome:
            comparisons.append(
                {
                    "id": row["id"],
                    "name": row.get("name") or "Saved comparison",
                    "outcome": f"Build check {outcome}" if row.get("mode") == "check" else outcome,
                }
            )
    existing = _existing_reanalysis(lab.s, db, previous)
    if existing is not None:
        return {"available": False, "investigation_id": existing["id"], "comparisons": comparisons}
    try:
        _saved_measurement(lab, db, previous, report)
    except Problem as exc:
        return {"available": False, "reason": exc.message, "comparisons": comparisons}
    return {"available": True, "comparisons": comparisons}


def research_from_measurement(lab, db, rid):
    from .science.result_summary import report_selection

    lab.ensure_real(db)
    previous = lab.s.get(db, rid, "investigations")
    report = None
    if not previous.get("measure_only"):
        if previous.get("research_data_id"):
            artifact = lab.s.get(db, previous["research_data_id"], "artifacts")
            report = json.loads(lab.s.artifact_bytes(artifact))
        if not report or report_selection(report).get("archived_proposal_excluded") is not True:
            raise Problem(
                "measurement_required", "Choose a saved measurement or a superseded proposal.", 409
            )
        if existing := _existing_reanalysis(lab.s, db, previous):
            return existing
    if any(row["status"] in ACTIVE for row in lab.s.items(db, "investigations")):
        raise Problem("investigation_active", "Wait for the current investigation to finish.", 409)
    run, engine, model = _saved_measurement(lab, db, previous, report)
    inputs = {}
    if report is not None:
        for key in ("objective", "goal"):
            if isinstance(report.get(key), str):
                inputs[key] = report[key]
    options = ResearchInput.model_validate(inputs).model_dump()
    item = lab.s.add(
        db,
        "investigations",
        {
            "name": previous.get("name") or model.get("name") or "Saved measurement",
            "model_path": model["path"],
            "adapter": engine["kind"],
            "engine_id": engine["id"],
            "run_id": run["id"],
            "reused_measurement_id": rid,
            **({"reanalyzed_report_id": rid} if report is not None else {}),
            "status": "analyzing",
            "findings": [],
            "research": options,
            "research_progress": research_progress(
                options, "source_review", "Reviewing the saved measurement."
            ),
        },
        {
            "engine": engine["id"],
            "measurement": run["id"],
            **({"previous_report": rid} if report is not None else {}),
        },
    )
    return queue_research(lab, db, item)


def finish(lab, db, rid):
    item = lab.s.get(db, rid, "investigations")
    if item.get("research") is None:
        raise Problem("research_required", "Only optimization research can save a partial report.", 409)
    if item["status"] not in ACTIVE or item.get("finish_requested_at") or item.get("report_id"):
        return item
    item = lab.s.update(db, rid, finish_requested_at=now())
    lab.s.event(db, rid, "finish_requested", "Stop requested. Findings so far will be saved.")
    if item["status"] == "queued":
        job = lab.s.get(db, item["job_id"], "jobs")
        if job["status"] == "queued":
            lab.end(db, job, "cancelled", "Stopped before preparation started.")
            return queue_research(lab, db, item)
    elif item["status"] == "benchmarking":
        lab.cancel(db, item["baseline_job_id"])
    return item


def findings_for(store, db, item, run):
    findings = [
        {
            "title": "Reference measurement",
            "summary": "Recorded first-token latency, prefill and decode throughput, and allocator memory where available.",
            "status": "Measured",
        }
    ]
    for observed in store.items(db, "evidence", run_id=run["id"]):
        if observed.get("kind") != "runtime observation":
            continue
        for mechanism in observed.get("mechanisms", []):
            inactive = observed["status"] == "implemented but inactive"
            summary = (
                "This model supports the feature, and the reference run left it off. A paired test is needed to measure its impact."
                if inactive
                else observed["confidence"]
            )
            findings.append(
                {
                    "title": mechanism.upper(),
                    "summary": summary,
                    "status": observed["status"],
                    "evidence_id": observed["id"],
                }
            )
    if run.get("manifest", {}).get("engine", {}).get("runtime_only"):
        findings.append(
            {
                "title": "Source evidence",
                "summary": "This check used the installed engine. Add a matching checkout in Advanced setup to inspect the source code.",
                "status": "Runtime evidence",
            }
        )
    if item["adapter"] == "mlxl3":
        findings.append(
            {
                "title": "MLXL3 settings",
                "summary": "MetalLab can identify reported fast paths for this run. Paired configuration tests for MLXL3 are unavailable.",
                "status": "Capability limit",
            }
        )
    return findings


def advance(lab):
    """Reconcile completed measurements with their durable UI investigation."""
    with lab.s.connection() as db:
        pending = [
            x["id"]
            for x in lab.s.items(db, "investigations")
            if x["status"] in {"benchmarking", "experimenting"}
        ]
    for rid in pending:
        with lab.s.transaction() as db:
            item = lab.s.get(db, rid, "investigations")
            if item["status"] not in {"benchmarking", "experimenting"}:
                continue
            run = lab.s.get(db, item["run_id"], "runs")
            child = (
                run
                if item["status"] == "benchmarking"
                else lab.s.get(db, item["experiment_id"], "experiments")
            )
            if child["status"] in WORKING:
                continue
            if item.get("research") is not None and item["status"] == "benchmarking":
                if run["status"] == "completed":
                    lab.s.update(db, rid, findings=findings_for(lab.s, db, item, run))
                queue_research(lab, db, item)
                continue
            if child["status"] != "completed":
                lab.end(db, item, child["status"], child.get("reason") or "Measurement ended early.")
                continue
            if item["status"] == "benchmarking":
                findings = findings_for(lab.s, db, item, run)
                if item.get("measure_only"):
                    lab.s.update(db, rid, findings=findings)
                    lab.end(db, item, "completed", "Model measurement complete.")
                    continue
                tokens = (run.get("samples") or [{}])[0].get("prompt_tokens") or 0
                step = run.get("effective_config", {}).get("prefill_step_size", 0)
                if item["adapter"] == "mlx-lm" and tokens > 129 and step > 128:
                    exp = lab.experiment(
                        db,
                        {
                            "run_id": run["id"],
                            "delta": {"prefill_step_size": 128},
                            "objective": "prefill_tps",
                            "per_job_seconds": 240,
                        },
                        investigation_id=rid,
                    )
                    lab.s.update(
                        db,
                        rid,
                        status="experimenting",
                        findings=findings,
                        experiment_id=exp["id"],
                        experiment_job_id=exp["job_id"],
                    )
                    lab.s.event(
                        db, rid, "experimenting", "Queued a paired screening of smaller prefill chunks."
                    )
                    continue
                if item["adapter"] == "mlx-lm":
                    findings.append(
                        {
                            "title": "Prefill chunk size",
                            "summary": "Use a longer prompt to compare chunk sizes that change how this model processes the prompt.",
                            "status": "Needs a longer prompt",
                        }
                    )
                lab.s.update(db, rid, findings=findings)
                lab.end(db, item, "completed", "Optimization check complete.")
            else:
                decision = child.get("decision") or {}
                verdict = decision.get("verdict", "incomplete")
                extra = {
                    "title": "Smaller prefill chunks",
                    "summary": " ".join(decision.get("reasons", []))
                    or "Open the paired experiment to inspect its evidence.",
                    "status": verdict,
                }
                if verdict == "promising":
                    extra["summary"] += " Fresh confirmation is required before claiming a gain."
                lab.s.update(db, rid, findings=[*item["findings"], extra])
                lab.end(db, item, "completed", "Paired screening complete.")
