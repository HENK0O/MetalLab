"""Command-line client and explicit foreground/background agent lifecycle."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import uuid
import webbrowser
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from .paths import workspace
from .system import exclusive


def parser():
    p = argparse.ArgumentParser(prog="metallab")
    p.add_argument("--workspace", help="Private local data directory")
    p.add_argument("--json", action="store_true", help="Print JSON (default for API commands)")
    p.add_argument("--idempotency-key", help="Reuse a submission key for a safe retry")
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("serve", "start"):
        q = sub.add_parser(name)
        q.add_argument("--port", type=int, default=8765)
        q.add_argument("--fixture", action="store_true")
        q.add_argument("--open", action="store_true")
    sub.add_parser("stop")
    sub.add_parser("status")
    sub.add_parser("doctor")
    q = sub.add_parser("browser")
    q.add_argument("--print-token", action="store_true")

    def group(name, names):
        z = sub.add_parser(name).add_subparsers(dest="action", required=True)
        return {n: z.add_parser(n) for n in names.split()}

    q = group("engine", "add list")["add"]
    q.add_argument("--adapter", choices=["mlxl3", "mlx-lm"], required=True)
    q.add_argument("--path", required=True)
    q.add_argument("--revision", default="HEAD")
    q.add_argument("--executable")
    mg = group("model", "add list prepare-cache")
    mg["add"].add_argument("--path", required=True)
    mg["prepare-cache"].add_argument("snapshot", type=Path)
    mg["prepare-cache"].add_argument("--output", type=Path, required=True)
    wg = group("workload", "add list presets")
    wg["presets"].add_argument("--model")
    q = wg["add"]
    q.add_argument("--name", required=True)
    prompt = q.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--prompt")
    prompt.add_argument("--prompt-file", type=Path)
    prompt.add_argument(
        "--preset", choices=["small", "medium", "long", "stress", "sustained", "repeated-prefix"]
    )
    q.add_argument("--model", help="Size a preset using the registered context limit")
    q.add_argument("--held-out-file", type=Path)
    q.add_argument("--max-tokens", type=int)
    q.add_argument("--seed", type=int, default=0)
    b = group("baseline", "run status list")
    for field in ("engine", "model", "workload"):
        b["run"].add_argument("--" + field, required=True)
    b["status"].add_argument("id")
    q = group("evidence", "search import")
    q["search"].add_argument("query", nargs="?", default="")
    q["search"].add_argument("--engine")
    q["import"].add_argument("--file", type=Path, required=True)
    q["import"].add_argument("--engine", required=True)
    q["import"].add_argument("--title", required=True)
    ex = group("experiment", "run status approve patch list")
    q = ex["run"]
    q.add_argument("--run", required=True)
    typ = q.add_mutually_exclusive_group(required=True)
    typ.add_argument("--prefill-step-size", type=int)
    typ.add_argument("--patch", type=Path)
    q.add_argument("--allow-path", action="append", default=[])
    for name in ("status", "approve", "patch"):
        ex[name].add_argument("id")
    for field in ("digest", "contract", "model"):
        ex["approve"].add_argument("--" + field)
    re = group("research", "start status pause resume stop list")
    for name in ("status", "pause", "resume", "stop"):
        re[name].add_argument("id")
    q = re["start"]
    q.add_argument("--run", required=True)
    q.add_argument("--max-candidates", type=int, default=3)
    q.add_argument("--wall-seconds", type=int, default=1800)
    q.add_argument("--public-url")
    q.add_argument("--provider-endpoint")
    q.add_argument("--provider-model")
    q.add_argument("--stop-on-target", action="store_true")
    q.add_argument("--review-source", action="store_true")
    q.add_argument("--share-source-excerpt", action="store_true")
    for q in (re["start"], ex["run"]):
        q.add_argument("--objective", choices=["decode_tps", "prefill_tps"], default="decode_tps")
        q.add_argument("--minimum-effect-pct", type=float, default=5)
        q.add_argument("--max-ttft-increase-pct", type=float, default=3)
        q.add_argument("--max-memory-increase-pct", type=float, default=2)
        q.add_argument("--max-peak-memory-bytes", type=int)
        q.add_argument("--per-job-seconds", type=int, default=600)
    j = group("job", "status cancel list")
    for name in ("status", "cancel"):
        j[name].add_argument("id")
    prof = group("profile", "import cpu status")
    prof["status"].add_argument("id")
    for name in ("import", "cpu"):
        prof[name].add_argument("--run", required=True)
    prof["import"].add_argument("--path", required=True)
    prof["import"].add_argument("--phase", default="unknown")
    clean = group("maintenance", "recovery cleanup")
    clean["cleanup"].add_argument("id")
    clean["cleanup"].add_argument("--confirm", action="store_true")
    q = sub.add_parser("export")
    q.add_argument("id")
    q.add_argument("--format", choices=["json", "markdown", "zip"], default="json")
    q.add_argument("--output", type=Path)
    q.add_argument(
        "--include-raw", action="store_true", help="Include potentially private raw measurement files"
    )
    q.add_argument("--include-patch", action="store_true", help="Include reviewed source diffs")
    return p


def runtime(root):
    path = root / "runtime.json"
    if not path.is_file() or path.is_symlink() or path.stat().st_mode & 0o077:
        raise ValueError("Start the agent for this workspace with metallab serve or metallab start.")
    return json.loads(path.read_text())


def request(root, path, body=None, key=None, raw=False):
    cfg = runtime(root)
    headers = {"Authorization": "Bearer " + cfg["token"], "Content-Type": "application/json"}
    if body is not None:
        headers["Idempotency-Key"] = key or str(uuid.uuid4())
    req = Request(
        f"http://127.0.0.1:{int(cfg['port'])}/api/v1/" + path,
        data=json.dumps(body).encode() if body is not None else None,
        headers=headers,
    )
    with build_opener(ProxyHandler({})).open(req, timeout=900) as response:
        return response.read() if raw else json.load(response)


def serve(root, args):
    import uvicorn

    from .api import Credentials, make_app

    try:
        fd = exclusive(root / "agent.lock")
    except BlockingIOError as exc:
        raise ValueError("An agent already owns this workspace.") from exc
    server: uvicorn.Server
    auth = Credentials()
    path = root / "runtime.json"
    try:
        app = make_app(
            root,
            args.port,
            auth,
            fixture=args.fixture,
            shutdown=lambda: setattr(server, "should_exit", True),
        )
        server = uvicorn.Server(
            uvicorn.Config(
                app,
                host="127.0.0.1",
                port=args.port,
                access_log=False,
                log_level="warning",
                timeout_graceful_shutdown=3,
            )
        )
        with tempfile.NamedTemporaryFile(mode="w", dir=root, delete=False) as temp:
            json.dump({"port": args.port, "pid": os.getpid(), "token": auth.cli}, temp)
            temp.flush()
            os.fsync(temp.fileno())
        os.replace(temp.name, path)
        address = f"http://127.0.0.1:{args.port}/"
        print("MetalLab at " + address + " · Open with metallab browser.", flush=True)
        if args.open:
            import threading

            def open_when_ready():
                for _ in range(100):
                    if server.started:
                        webbrowser.open(address + "#token=" + auth.issue())
                        break
                    time.sleep(0.05)

            threading.Thread(target=open_when_ready, daemon=True).start()
        server.run()
    finally:
        path.unlink(missing_ok=True)
        os.close(fd)


def main():
    os.umask(0o077)
    args = parser().parse_args()
    try:
        result = dispatch(args)
        if result is not None:
            print(json.dumps(result, ensure_ascii=False, indent=2))
    except HTTPError as exc:
        try:
            error = json.load(exc).get("error", {"code": "http_error", "message": str(exc)})
        except ValueError:
            error = {"code": "http_error", "message": str(exc)}
        print(json.dumps({"error": error}), file=sys.stderr)
        raise SystemExit(3)
    except (ValueError, OSError, URLError, KeyError) as exc:
        print(json.dumps({"error": {"code": "local_error", "message": str(exc)}}), file=sys.stderr)
        raise SystemExit(1)


def dispatch(a):
    from urllib.parse import urlencode

    cmd = a.command
    if cmd == "model" and a.action == "prepare-cache":
        from .hub_cache import prepare_cache

        return prepare_cache(a.snapshot, a.output)
    if cmd == "doctor":
        from .adapters import hardware_profile
        from .science import worker_capability

        return {
            "hardware": hardware_profile(),
            "worker": worker_capability(),
            "fixture": "available",
            "native": "Register a pinned checkout, executable and compatible local weights.",
            "ui_built": Path(__file__).with_name("static").joinpath("index.html").is_file(),
        }
    root = workspace(a.workspace)
    if cmd in ("serve", "start"):
        if not 1024 <= a.port <= 65535:
            raise ValueError("Use a port from 1024 through 65535.")
        if cmd == "serve":
            return serve(root, a)
        command = [
            sys.executable,
            "-m",
            "metallab.cli",
            "--workspace",
            str(root),
            "serve",
            "--port",
            str(a.port),
        ]
        command += [flag for flag, yes in (("--fixture", a.fixture), ("--open", a.open)) if yes]
        with (root / "agent.log").open("ab") as log:
            proc = subprocess.Popen(
                command, stdout=log, stderr=log, stdin=subprocess.DEVNULL, start_new_session=True
            )
        for _ in range(100):
            if proc.poll() is not None:
                raise ValueError("Startup failed. Inspect agent.log inside the private workspace.")
            try:
                if runtime(root)["pid"] == proc.pid:
                    request(root, "auth/session")
                    return {"status": "running", "port": a.port}
            except (OSError, ValueError):
                pass
            time.sleep(0.1)
        raise ValueError("Startup did not complete in time. Inspect the private agent log.")
    if cmd == "stop":
        return request(root, "shutdown", {})
    if cmd == "status":
        return request(root, "state")
    if cmd == "browser":
        token = request(root, "auth/ticket", {})["token"]
        if a.print_token:
            print(token)
        else:
            webbrowser.open(f"http://127.0.0.1:{runtime(root)['port']}/#token={token}")
        return None
    if cmd == "profile":
        if a.action == "status":
            return request(root, "profiles/" + a.id)
        return request(
            root,
            "profiles",
            {"run_id": a.run, "path": getattr(a, "path", None), "phase": getattr(a, "phase", "process")},
            a.idempotency_key,
        )
    if cmd == "maintenance":
        if a.action == "recovery":
            return request(root, "maintenance/recovery")
        return request(root, "maintenance/cleanup/" + a.id, {"confirm": a.confirm}, a.idempotency_key)
    if cmd == "export":
        options = urlencode(
            {"format": a.format, "include_raw": a.include_raw, "include_patch": a.include_patch}
        )
        content = request(root, "exports/" + a.id + "?" + options, raw=True)
        if a.output:
            with a.output.open("xb") as output:
                output.write(content)
            return {"file": str(a.output), "bytes": len(content)}
        if a.format == "zip" and sys.stdout.isatty():
            raise ValueError("Choose --output FILE to save a ZIP archive.")
        sys.stdout.buffer.write(content + b"" if a.format == "zip" else content + b"\n")
        return None
    endpoint = {
        "engine": "engines",
        "model": "models",
        "workload": "workloads",
        "baseline": "runs",
        "job": "jobs",
        "experiment": "experiments",
        "research": "sessions",
        "evidence": "evidence",
    }[cmd]
    action = a.action
    body = None
    if action == "list":
        pass
    elif action == "status":
        endpoint += "/" + a.id
    elif action in ("pause", "resume", "stop", "cancel", "approve"):
        endpoint += "/" + a.id + "/" + action
        body = (
            {k: getattr(a, k) for k in ("digest", "contract", "model") if getattr(a, k, None)}
            if action == "approve"
            else {}
        )
    elif action == "patch":
        sys.stdout.buffer.write(request(root, endpoint + "/" + a.id + "/patch", raw=True))
        return None
    elif cmd == "evidence":
        if action == "search":
            endpoint += "?" + urlencode({"q": a.query, **({"engine_id": a.engine} if a.engine else {})})
        else:
            body = {"engine_id": a.engine, "title": a.title, "text": a.file.read_text()}
    elif cmd == "engine":
        body = {"adapter": a.adapter, "path": a.path, "revision": a.revision, "executable": a.executable}
    elif cmd == "model":
        body = {"path": a.path}
    elif cmd == "workload" and (action == "presets" or a.preset):
        presets = request(
            root, "workload-presets" + ("?" + urlencode({"model_id": a.model}) if a.model else "")
        )
        if action == "presets":
            return presets
        body = next(w for w in presets["items"] if w["name"] == a.preset)
        body.update(name=a.name, preset=a.preset, seed=a.seed)
        if a.max_tokens is not None:
            body["max_tokens"] = a.max_tokens
        if a.held_out_file:
            body["held_out_prompt"] = a.held_out_file.read_text()
    elif cmd == "workload":
        body = {
            "name": a.name,
            "prompt": a.prompt_file.read_text() if a.prompt_file else a.prompt,
            "seed": a.seed,
            "max_tokens": a.max_tokens if a.max_tokens is not None else 32,
        }
        if a.held_out_file:
            body["held_out_prompt"] = a.held_out_file.read_text()
    elif cmd == "baseline":
        endpoint = "baselines"
        body = {"engine_id": a.engine, "model_id": a.model, "workload_id": a.workload}
    elif cmd in ("experiment", "research"):
        from .contracts import Plan

        body = {k: getattr(a, k) for k in Plan.model_fields} | {"run_id": a.run}
        if cmd == "experiment":
            body.update(
                {"patch": a.patch.read_text(), "allowed_paths": a.allow_path}
                if a.patch
                else {"delta": {"prefill_step_size": a.prefill_step_size}}
            )
        else:
            body.update(
                {
                    k: getattr(a, k)
                    for k in (
                        "max_candidates",
                        "review_source",
                        "share_source_excerpt",
                        "wall_seconds",
                        "stop_on_target",
                        "public_url",
                        "provider_endpoint",
                        "provider_model",
                    )
                    if getattr(a, k) is not None
                }
            )
    return request(root, endpoint, body, a.idempotency_key)


if __name__ == "__main__":
    main()
