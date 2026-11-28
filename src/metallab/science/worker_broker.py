#!/usr/bin/python3 -I
"""Installed, digest-pinned broker. This file runs only as the worker account."""

import fcntl
import json
import os
import pwd
import re
import resource
import selectors
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

POLICY = Path("/Library/Application Support/MetalLabWorker/policy-v1.json")
SCRATCH = Path("/Volumes/MetalLabWorker")
BASE = "/usr/bin:/bin:/usr/sbin:/sbin"
MAX_OUTPUT = 192 * 1024

# This probe only touches controller-created canaries in the one job under test.
PROBE = """
import ctypes, hashlib, json, os, pathlib, socket, subprocess, sys
job, challenge, port = pathlib.Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
marker, scratch = job / 'protected', job / 'scratch'
if '--child' not in sys.argv:
    out = subprocess.check_output([sys.executable,'-I','-c',sys.argv[4],str(job),challenge,str(port),'--child'])
    print(out.decode())
else:
    def denied(action):
        try: action()
        except (PermissionError,OSError): return True
        return False
    checks = {
        'read_denied': denied(marker.read_bytes),
        'write_denied': denied(lambda: marker.write_text('unexpected')),
        'network_denied': denied(lambda: socket.create_connection(('127.0.0.1',port),0.8).sendall(b'blocked')),
    }
    (scratch / 'allowed').write_text(challenge)
    # Link against the installed Metal framework and submit an empty command
    # buffer on the physical default device. Release no opaque user data.
    objc = ctypes.CDLL('/usr/lib/libobjc.A.dylib')
    metal = ctypes.CDLL('/System/Library/Frameworks/Metal.framework/Metal')
    metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    objc.sel_registerName.restype = ctypes.c_void_p
    def message(obj, selector, restype):
        call = ctypes.CFUNCTYPE(restype,ctypes.c_void_p,ctypes.c_void_p)(('objc_msgSend',objc))
        return call(obj,objc.sel_registerName(selector))
    device = metal.MTLCreateSystemDefaultDevice()
    if not device: raise RuntimeError('No Metal device')
    queue = message(device,b'newCommandQueue',ctypes.c_void_p)
    buffer = message(queue,b'commandBuffer',ctypes.c_void_p)
    if not buffer: raise RuntimeError('No Metal buffer')
    message(buffer,b'commit',None)
    message(buffer,b'waitUntilCompleted',None)
    checks['metal_command_buffer'] = message(buffer,b'status',ctypes.c_ulong) == 4
    child = subprocess.Popen(['/bin/sleep','30'], start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    checks['descendant_pid'] = child.pid
    print(json.dumps(checks))
"""


def dedicated_pids():
    # The launch account is exclusive to this broker. A native process list
    # also catches descendants that moved into their own session.
    command = subprocess.Popen(["/bin/ps", "-axo", "uid=,pid="], stdout=subprocess.PIPE)
    out, _ = command.communicate(timeout=2)
    if command.returncode:
        raise ValueError("Process census unavailable.")
    result = []
    for line in out.splitlines():
        uid, pid = map(int, line.split())
        if uid == os.getuid() and pid not in {os.getpid(), command.pid}:
            result.append(pid)
    return result


def clean_processes():
    for _ in range(25):
        pids = dedicated_pids()
        if not pids:
            return
        for pid in pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        time.sleep(0.04)
    raise ValueError("Worker descendants remain.")


def _profile(read_dirs, scratch):
    reads = " ".join("(subpath " + json.dumps(str(p)) + ")" for p in read_dirs)
    parents = {owner for p in [*read_dirs, scratch] for owner in Path(p).parents}
    lookup = " ".join("(literal " + json.dumps(str(p)) + ")" for p in sorted(parents))
    return f"""
(version 1)
(deny default)
(allow process-exec* process-fork sysctl-read)
(allow file-read-metadata {lookup})
(allow file-read* {reads})
(allow file-read* file-write* (subpath {json.dumps(str(scratch))}) (literal "/dev/null"))
(allow file-read* (literal "/dev/urandom") (literal "/dev/random") (literal "/dev/zero"))
(allow mach-lookup (global-name "com.apple.MTLCompilerService") (global-name "com.apple.MTLCompilerService.xpc"))
(allow iokit-open (iokit-user-client-class "AGXDeviceUserClient") (iokit-user-client-class "IOAccelDevice2")
                  (iokit-user-client-class "IOGPUDeviceUserClient"))
"""


def _limits():
    for control, value in (
        (resource.RLIMIT_CPU, 240),
        (resource.RLIMIT_NPROC, 32),
        (resource.RLIMIT_NOFILE, 128),
        (resource.RLIMIT_CORE, 0),
        (resource.RLIMIT_FSIZE, 512 * 1024**2),
    ):
        _, hard = resource.getrlimit(control)
        value = value if hard == resource.RLIM_INFINITY else min(hard, value)
        resource.setrlimit(control, (value, value))


def sandbox_run(argv, read_dirs, scratch, deadline):
    env = {
        "PATH": BASE,
        "LC_ALL": "C",
        "HOME": str(scratch),
        "TMPDIR": str(scratch),
        "CARGO_NET_OFFLINE": "true",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "CARGO_TARGET_DIR": str(scratch / "target"),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    paths = [
        "/System/Library",
        "/usr/lib",
        "/usr/share",
        "/usr/bin",
        "/bin",
        "/Library/Developer/CommandLineTools",
        *read_dirs,
    ]
    profile = _profile(paths, scratch)
    output = bytearray()
    proc = subprocess.Popen(
        ["/usr/bin/sandbox-exec", "-p", profile, *argv],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
        cwd=scratch,
        start_new_session=True,
        preexec_fn=_limits,  # noqa: PLW1509 -- this standalone broker is single-threaded.
    )
    assert proc.stdout is not None
    try:
        with selectors.DefaultSelector() as sel:
            sel.register(proc.stdout, selectors.EVENT_READ)
            while True:
                if time.monotonic() >= deadline or (scratch.parent / "cancel").exists():
                    raise ValueError("The worker step exceeded its wall budget.")
                if not sel.select(0.1):
                    continue
                data = os.read(proc.stdout.fileno(), 8192)
                if not data:
                    break
                output.extend(data)
                if len(output) > MAX_OUTPUT:
                    raise ValueError("The worker exceeded its output limit.")
        # A child may close stdout before exiting. Continue polling the
        # controller marker until it exits or the deadline is reached.
        while proc.poll() is None:
            if time.monotonic() >= deadline or (scratch.parent / "cancel").exists():
                raise ValueError("The worker step was cancelled or expired.")
            time.sleep(0.05)
        if proc.returncode != 0:
            raise ValueError("The sandbox or child command failed.")
        return output.decode("utf-8", "replace")
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        proc.stdout.close()
        clean_processes()


def run(request, policy):
    if request.get("protocol") != 1 or not re.fullmatch(r"[a-f0-9]{32}", request.get("request", "")):
        raise ValueError("Invalid protocol.")
    job = SCRATCH / request["request"]
    if job.resolve() != job or job.stat().st_uid != policy["controller_uid"]:
        raise ValueError("Unregistered staging directory.")
    scratch = job / "scratch"
    if scratch.resolve() != scratch:
        raise ValueError("Invalid scratch path.")
    if (
        not os.path.ismount(SCRATCH)
        or os.statvfs(SCRATCH).f_blocks * os.statvfs(SCRATCH).f_frsize > policy["scratch_bytes"]
    ):
        raise ValueError("The scratch volume is unbounded.")
    seconds = request.get("timeout", 20)
    if type(seconds) is not int or not 2 <= seconds <= 240:
        raise ValueError("Invalid deadline.")
    deadline = time.monotonic() + seconds
    if dedicated_pids():
        raise ValueError("The worker identity has another active process.")
    if request.get("op") == "probe":
        marker = job / "protected"
        challenge = marker.read_text()
        if not re.fullmatch("[a-f0-9]{64}", challenge):
            raise ValueError("Unexpected probe marker.")
        # Establish OS access to the disposable canaries outside the sandbox.
        # Denials inside the sandbox alone cannot distinguish unrelated errors.
        marker.write_text(challenge)
        with socket.create_connection(("127.0.0.1", request["port"]), timeout=2) as peer:
            peer.sendall(challenge.encode())
        result = sandbox_run(
            ["/usr/bin/python3", "-I", "-c", PROBE, str(job), challenge, str(request["port"]), PROBE],
            [],
            scratch,
            deadline,
        )
        return json.loads(result.strip())
    if request.get("op") != "measure":
        raise ValueError("Unsupported worker operation.")
    contract = policy["contracts"][request["contract"]]
    model = Path(policy["models"][request["model"]])
    sources = job / request["side"]
    if (
        request["side"] not in ("baseline", "candidate")
        or sources.resolve() != sources
        or model.resolve() != model
    ):
        raise ValueError("Invalid worker inputs.")
    inputs = job / "inputs"
    expansions = {
        "{source}": str(sources),
        "{scratch}": str(scratch),
        "{model}": str(model),
        "{inputs}": str(inputs),
    }
    tools = contract["toolchain"]
    output = None
    # Absolute argv templates are administrator-enrolled. No shell parsing.
    for template in contract["steps"]:
        if not template or len(template) > 100:
            raise ValueError("Invalid registered step.")
        args = list(template)
        for key, value in expansions.items():
            args = [arg.replace(key, value) for arg in args]
        if not Path(args[0]).is_absolute():
            raise ValueError("Registered executable must be absolute.")
        output = sandbox_run(args, [sources, inputs, model, *tools], scratch, deadline)
    return {"output": output, "provenance": "worker command output; engine metrics are self-reported"}


def main():
    def interrupted(signum, frame):
        raise InterruptedError("Worker supervisor interrupted.")

    signal.signal(signal.SIGTERM, interrupted)
    policy = json.loads(POLICY.read_text())
    if (
        os.getuid() != pwd.getpwnam("_metallab_worker").pw_uid
        or os.getuid() == 0
        or policy.get("protocol") != 1
    ):
        raise ValueError("Incorrect worker launch identity.")
    # The protected lock is preinstalled by the administrator. Serialize
    # cleanup and measurements across every controller process.
    with open("/Library/Application Support/MetalLabWorker/lease", "rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        raw = sys.stdin.buffer.read(16385)
        if len(raw) > 16384:
            raise ValueError("Request exceeds size bound.")
        request = json.loads(raw)
        result = run(request, policy)
        print(json.dumps({"protocol": 1, "request": request["request"], "ok": True, "result": result}))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, subprocess.SubprocessError):
        sys.exit(2)
