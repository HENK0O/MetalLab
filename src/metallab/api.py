"""Loopback HTTP boundary for the local controller."""

import asyncio
import hmac
import json
import secrets
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import comparison_import, guided_comparison, reports
from . import contracts as c
from .lab import Lab
from .scheduler import Scheduler
from .store import Problem, Store


def problem(code, message, status):
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status)


class Credentials:
    def __init__(self):
        self.cli = secrets.token_urlsafe(40)
        self.tickets = {}
        self.sessions = {}

    def issue(self):
        now = time.monotonic()
        self.tickets = {k: v for k, v in self.tickets.items() if v > now}
        token = secrets.token_urlsafe(32)
        self.tickets[token] = now + 90
        return token


def make_app(root, port=8765, credentials=None, *, fixture=False, shutdown=None):
    store = Store(root)
    lab = Lab(store)
    worker = Scheduler(lab)
    auth = credentials or Credentials()
    hosts = {f"localhost:{port}", f"127.0.0.1:{port}"}
    cookie = f"metallab_{port}"

    @asynccontextmanager
    async def lifetime(app):
        if fixture:
            lab.fixture()
        worker.start()
        try:
            yield
        finally:
            worker.close()

    app = FastAPI(title="MetalLab", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifetime)
    app.state.lab, app.state.auth, app.state.worker = lab, auth, worker

    @app.middleware("http")
    async def protect(req: Request, next_handler):
        host = req.headers.get("host", "")
        if host not in hosts:
            return problem("invalid_host", "Use the loopback address printed by the agent.", 403)
        origin = req.headers.get("origin")
        if origin and origin != "http://" + host:
            return problem("invalid_origin", "Open the workspace on the agent's own origin.", 403)
        mut = req.method not in ("GET", "HEAD")
        if mut:
            length = req.headers.get("content-length", "")
            if (
                not length.isdecimal()
                or len(length) > 8
                or int(length) > 1024 * 1024
                or req.headers.get("transfer-encoding")
            ):
                return problem("body_limit", "Submit a bounded JSON request of at most 1 MiB.", 413)
        cli = hmac.compare_digest(
            req.headers.get("authorization", "").encode(), ("Bearer " + auth.cli).encode()
        )
        session = auth.sessions.get(req.cookies.get(cookie, ""))
        valid = session and session[1] > time.monotonic()
        req.state.cli = cli
        if req.url.path.startswith("/api/"):
            exchange = req.url.path == "/api/v1/auth/exchange"
            if not exchange and not cli and not valid:
                return problem(
                    "authentication_required",
                    "Open the browser from the CLI or enter a fresh one-time token.",
                    401,
                )
            if (
                mut
                and not cli
                and (
                    origin != "http://" + host
                    or (
                        not exchange
                        and (
                            not session
                            or not hmac.compare_digest(
                                req.headers.get("x-csrf-token", "").encode(), session[0].encode()
                            )
                        )
                    )
                )
            ):
                return problem("csrf_failed", "Reload the workspace and resubmit from the local app.", 403)
        response = await next_handler(req)
        response.headers.update(
            {
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
                "Referrer-Policy": "no-referrer",
                "X-Frame-Options": "DENY",
                "Content-Security-Policy": "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'; form-action 'self'",
            }
        )
        return response

    @app.exception_handler(Problem)
    async def domain_error(req, exc):
        return problem(exc.code, exc.message, exc.status)

    @app.exception_handler(RequestValidationError)
    async def invalid(req, exc):
        first = exc.errors()[0]
        field = ".".join(str(x) for x in first["loc"] if x != "body")
        return problem("invalid_input", f"{field or 'Request'}: {first['msg']}", 422)

    @app.exception_handler(ValueError)
    @app.exception_handler(OSError)
    async def preflight_error(req, exc):
        return problem(getattr(exc, "code", "preflight_failed"), str(exc)[:1200], 400)

    prefix = "/api/v1"

    @app.post(prefix + "/auth/ticket")
    def ticket(req: Request):
        if not req.state.cli:
            raise Problem("cli_only", "Use metallab browser to request a one-time ticket.", 403)
        return {"token": auth.issue()}

    @app.post(prefix + "/auth/exchange")
    async def exchange(data: c.Exchange):
        if auth.tickets.pop(data.token, 0) <= time.monotonic():
            raise Problem("expired_token", "Generate a new one-time token with metallab browser.", 401)
        identifier, csrf = secrets.token_urlsafe(40), secrets.token_urlsafe(32)
        auth.sessions = {k: v for k, v in auth.sessions.items() if v[1] > time.monotonic()}
        auth.sessions[identifier] = (csrf, time.monotonic() + 43200)
        res = JSONResponse({"csrf": csrf})
        res.set_cookie(cookie, identifier, httponly=True, samesite="strict", path="/", max_age=43200)
        return res

    @app.get(prefix + "/auth/session")
    def browser_session(req: Request):
        info = auth.sessions.get(req.cookies.get(cookie))
        return {"csrf": info[0] if info else None}

    @app.get(prefix + "/state")
    def state():
        result = lab.state()
        result["capabilities"]["scheduler_error"] = worker.issue
        return result

    @app.post(prefix + "/fixture")
    def create_fixture():
        lab.fixture()
        return state()

    def submission(req, data, func):
        body = data.model_dump()
        return store.submit(
            req.headers.get("idempotency-key"), [req.url.path, body], lambda db: func(db, body)
        )

    @app.post(prefix + "/engines")
    def engine(req: Request, data: c.EngineInput):
        return submission(req, data, lab.engine)

    @app.post(prefix + "/models")
    def model(req: Request, data: c.ModelInput):
        return submission(req, data, lab.model)

    @app.get(prefix + "/workload-presets")
    def presets(model_id: str | None = None):
        from .adapters import PRESETS, preset_workload

        limit = 4096
        if model_id:
            with store.connection() as db:
                limit = store.get(db, model_id, "models").get("context_limit") or limit
        return {"items": [preset_workload(name, limit) for name in PRESETS]}

    @app.post(prefix + "/local-models/search")
    def local_models(data: c.LocalModelSearch):
        from .investigations import search_models

        return search_models(lab, data.folder)

    @app.post(prefix + "/investigations")
    def investigate(req: Request, data: c.InvestigationInput):
        from .investigations import engine_source_for_model, queue

        automatic = None
        if data.research is not None and not (data.engine_id or data.research.checkout):
            _, automatic = engine_source_for_model(lab, data.model_path)
        body = data.model_dump()
        if data.engine_selection is None:
            body.pop("engine_selection")
        if not data.measure_only:
            body.pop("measure_only")
        if data.workload_preset is None:
            body.pop("workload_preset")
        return store.submit(
            req.headers.get("idempotency-key"),
            [req.url.path, body],
            lambda db: queue(lab, db, body, automatic=automatic),
        )

    @app.get(prefix + "/research-profiles")
    def research_profiles(
        model_path: str = Query(min_length=1, max_length=4096),
        engine_id: str | None = Query(default=None, min_length=1, max_length=64),
    ):
        from . import adapters
        from .investigations import engine_source_for_model

        found, source = engine_source_for_model(lab, model_path, engine_id)
        profile = (
            adapters.desktop_runtime_profile(found["path"], source.engine, verify_draft=False)
            if found and found["ready"] and found["kind"] == "mlxl3"
            else {}
        )
        return {
            "source": source.preview(),
            "workload_caps": {
                name: adapters.preset_workload(name, (found or {}).get("context_limit"))["max_tokens"]
                for name in ("small", "medium", "long", "sustained")
            },
            "desktop": {
                "available": profile.get("available", False),
                "label": profile.get("label", "MLXL3 Desktop"),
                "values": profile.get("settings", {}),
                "limitations": profile.get("limitations", []),
            },
        }

    @app.post(prefix + "/investigations/{rid}/research")
    def research_from(req: Request, rid: str, data: c.ResearchInput):
        from .investigations import engine_source_for_model, queue

        with store.connection() as db:
            origin = store.get(db, rid, "investigations")
        automatic = None
        if not (origin.get("engine_id") or data.checkout):
            _, automatic = engine_source_for_model(lab, origin["model_path"])

        def start(db, options):
            previous = store.get(db, rid, "investigations")
            return queue(
                lab,
                db,
                {
                    "model_path": previous["model_path"],
                    "engine_id": previous.get("engine_id"),
                    "research": options,
                },
                automatic=automatic,
            )

        return submission(req, data, start)

    @app.post(prefix + "/investigations/{rid}/research/reuse")
    def research_from_measurement(req: Request, rid: str):
        from .investigations import research_from_measurement

        return store.submit(
            req.headers.get("idempotency-key"),
            [req.url.path],
            lambda db: research_from_measurement(lab, db, rid),
        )

    @app.get(prefix + "/investigations/{rid}/report")
    def research_report(rid: str, format: Literal["markdown", "json"] = "markdown"):
        with store.connection() as db:
            item = store.get(db, rid, "investigations")
            report_id = item.get("research_data_id" if format == "json" else "report_id")
            if not report_id:
                raise Problem("report_pending", "The optimization report is not ready yet.", 404)
            artifact = store.get(db, report_id, "artifacts")
        suffix, content_type = ("json", "application/json") if format == "json" else ("md", "text/markdown")
        partial = "-partial" if item.get("report_status") == "partial" else ""
        return Response(
            store.artifact_bytes(artifact),
            media_type=content_type,
            headers={
                "Content-Disposition": f'attachment; filename="metallab-optimization-{rid}{partial}.{suffix}"'
            },
        )

    @app.get(prefix + "/investigations/{rid}/summary")
    def research_summary(rid: str):
        from .investigations import reanalysis_details
        from .science.result_summary import (
            BENCHMARK_DETAILS_VERSION,
            PROPOSAL_SELECTION_VERSION,
            report_selection,
        )

        with store.connection() as db:
            item = store.get(db, rid, "investigations")
            report_id = item.get("research_data_id")
            if not report_id:
                raise Problem("report_pending", "The optimization report is not ready yet.", 404)
            summary = (item.get("research_summary") or {}).get("result_summary")
            if (
                summary
                and summary.get("benchmark_details_version") == BENCHMARK_DETAILS_VERSION
                and summary.get("proposal_selection_version") == PROPOSAL_SELECTION_VERSION
                and summary.get("archived_proposal_excluded") is not True
            ):
                return summary
            artifact = store.get(db, report_id, "artifacts")
        report = json.loads(store.artifact_bytes(artifact))
        result = report_selection(report)
        if result.get("archived_proposal_excluded") is True:
            with store.connection() as db:
                details = reanalysis_details(lab, db, item, report)
            return {**result, "legacy_reanalysis": details}
        if (
            summary
            and summary.get("headline")
            and not report.get("result_summary")
            and not summary.get("hypothesis_signature")
            and not (report.get("analysis") or {}).get("hypotheses")
        ):
            result["headline"] = summary["headline"]
        return result

    @app.get(prefix + "/investigations/{rid}/verification")
    def verification_status(rid: str):
        with store.connection() as db:
            return comparison_import.status(store, db, rid)

    @app.get(prefix + "/investigations/{rid}/verification/template")
    def verification_template(rid: str):
        with store.connection() as db:
            document = comparison_import.template(store, db, rid)
        return JSONResponse(
            document,
            headers={"Content-Disposition": f'attachment; filename="metallab-comparison-{rid}.json"'},
        )

    @app.post(prefix + "/investigations/{rid}/verification")
    def import_verification(req: Request, rid: str, data: comparison_import.ComparisonInput):
        result = submission(req, data, lambda db, body: comparison_import.save(store, db, rid, body))
        return comparison_import.public(result)

    @app.get(prefix + "/investigations/{rid}/verification/guided")
    def guided_verification_status(rid: str):
        with store.connection() as db:
            return guided_comparison.status(store, db, rid)

    @app.post(prefix + "/investigations/{rid}/verification/guided")
    def run_guided_verification(req: Request, rid: str, data: guided_comparison.GuidedInput):
        body = data.model_dump(exclude_defaults=True)
        store.submit(
            req.headers.get("idempotency-key"),
            [req.url.path, body],
            lambda db: guided_comparison.start(lab, db, rid, **body),
        )
        return guided_verification_status(rid)

    @app.post(prefix + "/investigations/{rid}/cancel")
    def cancel_investigation(rid: str):
        from .investigations import cancel

        with store.transaction() as db:
            return cancel(lab, db, rid)

    @app.post(prefix + "/investigations/{rid}/finish")
    def finish_investigation(rid: str):
        from .investigations import finish

        with store.transaction() as db:
            return finish(lab, db, rid)

    @app.post(prefix + "/workloads")
    def workload(req: Request, data: c.WorkloadInput):
        return submission(req, data, lambda db, body: store.add(db, "workloads", body))

    @app.post(prefix + "/baselines")
    def baseline(req: Request, data: c.BaselineInput):
        return submission(req, data, lab.baseline)

    @app.post(prefix + "/baselines/{rid}/repeat")
    def repeat_baseline(req: Request, rid: str):
        return store.submit(
            req.headers.get("idempotency-key"), [req.url.path], lambda db: lab.repeat_baseline(db, rid)
        )

    @app.post(prefix + "/experiments")
    def experiment(req: Request, data: c.ExperimentInput):
        return submission(req, data, lab.experiment)

    @app.post(prefix + "/sessions")
    def start_session(req: Request, data: c.SessionInput):
        return submission(req, data, lab.session)

    @app.post(prefix + "/sessions/{rid}/{action}")
    def session_control(req: Request, rid: str, action: Literal["pause", "resume", "stop"]):
        return store.submit(
            req.headers.get("idempotency-key"), [rid, action], lambda db: lab.control(db, rid, action)
        )

    @app.post(prefix + "/jobs/{rid}/cancel")
    def cancel(req: Request, rid: str):
        return store.submit(
            req.headers.get("idempotency-key"), [rid, "cancel"], lambda db: lab.cancel(db, rid)
        )

    @app.post(prefix + "/experiments/{rid}/approve")
    def approve(req: Request, rid: str, approval: c.Approval):
        from .science import worker_capability

        def authorize(db):
            obj = store.get(db, rid, "experiments")
            if not obj.get("patch") or obj["status"] not in ("awaiting_approval", "worker_unavailable"):
                raise Problem("not_pending", "Select a source proposal awaiting approval.", 409)
            if obj.get("worktree_removed"):
                raise Problem(
                    "worktree_removed", "Create a new proposal to execute this archived patch.", 409
                )
            lab.check_baseline(db, obj["run_id"])
            cap = worker_capability()
            if not cap.get("enrolled"):
                return store.update(db, rid, status="worker_unavailable", reason=cap["reason"])
            if approval.digest != obj["review"]["sha256"] or not approval.contract or not approval.model:
                raise Problem(
                    "exact_approval_required",
                    "Review the canonical patch and supply its digest, enrolled contract and model alias.",
                    409,
                )
            job = lab.job(db, "source_smoke", rid)
            store.event(
                db, rid, "queued", "Exact patch digest approved for a supervised native smoke pair."
            )
            return store.update(db, rid, approval=approval.model_dump(), status="queued", job_id=job["id"])

        return store.submit(req.headers.get("idempotency-key"), [rid, approval.model_dump()], authorize)

    @app.get(prefix + "/experiments/{rid}/patch")
    def patch(rid: str):
        with store.connection() as db:
            obj = store.get(db, rid, "experiments")
        if not obj.get("patch"):
            raise Problem("patch_unavailable", "This experiment has no source patch.", 404)
        return Response(
            obj["patch"],
            media_type="text/x-diff",
            headers={"Content-Disposition": 'attachment; filename="candidate.patch"'},
        )

    @app.post(prefix + "/evidence")
    def add_note(req: Request, data: c.Note):
        def save(db, body):
            store.get(db, body["engine_id"], "engines")
            return store.add(
                db,
                "evidence",
                {**body, "kind": "local note", "confidence": "Unverified external claim"},
                {"engine": body["engine_id"]},
            )

        return submission(req, data, save)

    @app.get(prefix + "/evidence")
    def evidence(q: str = Query("", max_length=200), engine_id: str | None = None):
        with store.connection() as db:
            return {"items": lab.evidence(db, q, engine_id)}

    @app.get(prefix + "/events")
    async def stream(req: Request, after: int = Query(0, ge=0)):
        try:
            cursor = max(after, int(req.headers.get("last-event-id", "0")))
        except ValueError:
            raise Problem("invalid_cursor", "Use a numeric event cursor.")

        async def events():
            nonlocal cursor
            yield ": connected\n\n"
            count = 0
            while not await req.is_disconnected():
                if (
                    not req.state.cli
                    and auth.sessions.get(req.cookies.get(cookie, ""), ("", 0))[1] <= time.monotonic()
                ):
                    return
                for event in store.events(cursor):
                    cursor = event["id"]
                    yield f"id: {cursor}\ndata: {json.dumps(event)}\n\n"
                count += 1
                if count % 40 == 0:
                    yield ": heartbeat\n\n"
                await asyncio.sleep(0.25)

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.get(prefix + "/investigations/{rid}/operation-trace")
    def operation_trace_status(rid: str):
        from . import operation_trace

        with store.connection() as db:
            return operation_trace.status(store, db, rid)

    @app.post(prefix + "/investigations/{rid}/operation-trace")
    def start_operation_trace(req: Request, rid: str, data: c.Input):
        from . import operation_trace

        submission(req, data, lambda db, _: operation_trace.start(lab, db, rid))
        return operation_trace_status(rid)

    @app.get(prefix + "/operation-trace/mlxl3-cache.patch")
    def trace_patch():
        from importlib.resources import files

        return Response(
            files("metallab").joinpath("mlxl3_cache_trace.patch").read_bytes(),
            media_type="text/x-patch",
            headers={"Content-Disposition": 'attachment; filename="mlxl3-cache-trace.patch"'},
        )

    @app.post(prefix + "/profiles")
    def profile(req: Request, data: c.ProfileInput):
        def create(db, body):
            run = lab.check_baseline(db, body["run_id"], require_active=not body["path"])
            if not body["path"] and run["fixture"]:
                raise Problem("profile_unavailable", "Select a native engine run for CPU sampling.")
            target = store.add(
                db, "profiles", {**body, "status": "queued", "fixture": run["fixture"]}, {"run": run["id"]}
            )
            job = lab.job(db, "profile", target["id"])
            return store.update(db, target["id"], job_id=job["id"])

        return submission(req, data, create)

    @app.get(prefix + "/profiles/{rid}/download")
    def profile_file(rid: str):
        import hashlib

        from fastapi.responses import FileResponse

        with store.connection() as db:
            entry = store.get(db, rid, "profiles")
        if "capture" not in entry:
            raise Problem("profile_unavailable", "Wait for a completed profile.", 409)
        capture = entry["capture"]
        path = root / "profiles" / capture["sha256"]
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != capture["sha256"]:
                raise Problem("artifact_corrupt", "The profile failed verification.", 409)
        return FileResponse(
            path,
            media_type="application/octet-stream",
            filename={
                "instruments-bundle": "recording.trace.zip",
                "xctrace-xml": "recording.xml",
                "macos-sample": "cpu.sample",
            }[capture["method"]],
        )

    @app.get(prefix + "/demo/comparison")
    def native_demo(download: bool = False):
        from importlib.resources import files

        headers = (
            {"Content-Disposition": 'attachment; filename="metallab-native-demo.json"'} if download else {}
        )
        return Response(
            files("metallab").joinpath("native_demo.json").read_bytes(),
            media_type="application/json",
            headers=headers,
        )

    @app.post(prefix + "/maintenance/builds/{engine_id}/archive")
    def archive_engine(engine_id: str, data: c.Cleanup):
        from .engine_lifecycle import archive_build

        with store.transaction() as db:
            return archive_build(store, db, engine_id, confirm=data.confirm)

    @app.get(prefix + "/maintenance/recovery")
    def recovery():
        from .engine_lifecycle import snapshots_in_use
        from .science.snapshots import allocated_bytes, inspect_recovery

        with store.connection() as db:
            copies = snapshots_in_use(store.items(db, "engines"), root / "sources")
        items = inspect_recovery(root / "sources", sizes=True)
        for item in items:
            if "candidate_id" not in item:
                item["engines"] = copies.get(item["snapshot_id"], [])
                item["can_preview_cleanup"] = item["status"] == "registered" and not item["engines"]
        return {
            "items": items,
            "totals": {
                "sources": sum(item["allocated_bytes"] for item in items if "candidate_id" not in item),
                "artifacts": allocated_bytes(root / "artifacts"),
                "profiles": allocated_bytes(root / "profiles"),
            },
        }

    @app.post(prefix + "/maintenance/snapshots/{snapshot_id}/cleanup")
    def cleanup_snapshot(snapshot_id: str, data: c.SnapshotCleanup):
        from .engine_lifecycle import snapshots_in_use
        from .science.snapshots import cleanup_unused_snapshot

        with store.transaction() as db:
            if any(
                job["status"] in {"queued", "preparing", "running", "validating"}
                for job in store.items(db, "jobs")
            ):
                raise Problem("active_job", "Wait for local benchmark and indexing jobs to finish.", 409)
            return cleanup_unused_snapshot(
                root / "sources",
                snapshot_id,
                registered_ids=snapshots_in_use(store.items(db, "engines"), root / "sources"),
                confirm=data.confirm,
                preview_key=data.preview_key,
            )

    @app.post(prefix + "/maintenance/cleanup/{rid}")
    def cleanup(rid: str, data: c.Cleanup):
        from .science import cleanup_worktree

        with store.transaction() as db:
            exp = store.get(db, rid, "experiments")
            run = store.get(db, exp["run_id"], "runs")
            engine = store.get(db, run["engine_id"], "engines")
            if not exp.get("patch"):
                raise Problem("source_required", "Choose a source experiment with an owned worktree.")
            active = [
                j["target_id"]
                for j in store.items(db, "jobs")
                if j["status"] in ("queued", "preparing", "running", "validating")
            ]
            result = cleanup_worktree(
                engine["snapshot"], root / "sources", rid, active_job_ids=active, confirm=data.confirm
            )
            if data.confirm:
                store.update(db, rid, worktree_removed=True)
                store.event(db, rid, "cleanup", "Removed the reviewed candidate worktree.")
            return result

    @app.get(prefix + "/artifacts/{rid}")
    def artifact(rid: str):
        with store.connection() as db:
            item = store.get(db, rid, "artifacts")
        return Response(
            store.artifact_bytes(item),
            media_type="application/json",
            headers={"Content-Disposition": 'attachment; filename="measurement.json"'},
        )

    @app.get(prefix + "/exports/{rid}")
    def export(
        rid: str,
        format: Literal["json", "markdown", "zip"] = "json",
        include_raw: bool = False,
        include_patch: bool = False,
    ):
        data = reports.bundle(store, rid)
        attachments = reports.attachments(store, data, include_raw=include_raw, include_patch=include_patch)
        if attachments:
            data["optional_files"] = [
                {"name": name, "bytes": len(content)} for name, content in attachments.items()
            ]
        if format == "json":
            return data
        if format == "markdown":
            return Response(reports.markdown(data), media_type="text/markdown")
        return Response(
            reports.archive(data, attachments),
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="metallab-{rid}.zip"'},
        )

    @app.get(prefix + "/capabilities")
    def capabilities():
        from .adapters import hardware_profile

        return {**state()["capabilities"], "hardware": hardware_profile()}

    @app.post(prefix + "/shutdown")
    def stop_agent(req: Request):
        if not req.state.cli or not shutdown:
            raise Problem("cli_only", "Use metallab stop to stop the local agent.", 403)
        shutdown()
        return {"status": "stopping"}

    @app.get(prefix + "/{kind}/{rid}")
    def detail(
        kind: Literal[
            "runs",
            "sessions",
            "experiments",
            "jobs",
            "engines",
            "models",
            "workloads",
            "profiles",
            "investigations",
        ],
        rid: str,
    ):
        with store.connection() as db:
            item = store.get(db, rid, kind)
            item["events"] = [
                dict(r)
                for r in db.execute(
                    "SELECT * FROM event WHERE target=? OR target IN (SELECT child FROM edge WHERE parent=?) ORDER BY id",
                    (rid, rid),
                )
            ]
            return item

    @app.get(prefix + "/{kind}")
    def collection(
        kind: Literal[
            "runs", "sessions", "experiments", "jobs", "engines", "models", "workloads", "hypotheses"
        ],
    ):
        with store.connection() as db:
            return {"items": store.items(db, kind)}

    static = Path(__file__).with_name("static")
    if static.is_dir():
        app.mount("/", StaticFiles(directory=static, html=True), name="web")
    else:

        @app.get("/")
        def build_ui():
            return Response(
                "Build the web application with npm ci and npm run build in web/, then restart the agent.",
                status_code=503,
            )

    return app
