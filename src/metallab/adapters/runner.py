"""Supervision for registered, trusted executables. Source candidates use a separate worker."""

import contextlib
import os
import platform
import selectors
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path


class AdapterError(ValueError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


def read_system(*argv: str) -> str | None:
    try:
        proc = subprocess.run(
            argv,
            check=False,
            capture_output=True,
            timeout=2,
            text=True,
            env={"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "LC_ALL": "C"},
        )
        return proc.stdout.strip() or None if proc.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def resource_guard(scratch: Path) -> None:
    if shutil.disk_usage(scratch).free < 256 * 1024**2:
        raise AdapterError("disk_pressure", "Free at least 256 MiB on the workspace volume and resume.")
    if platform.system() == "Darwin":
        pressure = read_system("/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level")
        if pressure in {"2", "4"}:
            raise AdapterError(
                "memory_pressure",
                f"macOS reported memory pressure level {pressure}. Close other memory-intensive tasks and resume.",
            )
        thermal = read_system("/usr/bin/pmset", "-g", "therm") or ""
        if any(
            line.strip().startswith("CPU_Speed_Limit") and line.rsplit("=", 1)[-1].strip() != "100"
            for line in thermal.splitlines()
        ):
            raise AdapterError("thermal_pressure", "Allow the machine to cool and resume.")


def execute(
    argv: list[str],
    *,
    stdin: bytes = b"",
    timeout: float = 120,
    cancelled: Callable[[], bool] | None = None,
    workdir=None,
    max_bytes: int = 4 * 1024**2,
    guard: bool = False,
    disable_allocator_cache: bool = False,
    cpu_sample: Path | None = None,
    on_stdout_line: Callable[[bytes], None] | None = None,
) -> bytes:
    if not Path(argv[0]).is_absolute() or not 0 < timeout <= 86400:
        raise AdapterError("invalid_plan", "Supply an absolute registered runtime and a finite timeout.")
    deadline = time.monotonic() + timeout
    with (
        tempfile.TemporaryDirectory(prefix="metallab-", dir=workdir) as tmp,
        tempfile.TemporaryFile(dir=tmp) as source,
    ):
        scratch = Path(tmp)
        if guard:
            resource_guard(scratch)
        source.write(stdin)
        source.seek(0)
        env = {
            "HOME": tmp,
            "TMPDIR": tmp,
            "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
            "LANG": "en_US.UTF-8",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        if cpu_sample is not None:
            env["METALLAB_CPU_PROFILE"] = str(cpu_sample)
        if disable_allocator_cache:
            env["MLXL3_ALLOCATOR_CACHE_MIB"] = "0"
        read_fd, keepalive = os.pipe()
        try:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-I",
                    "-S",
                    "-B",
                    str(Path(__file__).with_name("guardian.py")),
                    str(read_fd),
                    *argv,
                ],
                pass_fds=(read_fd,),
                stdin=source,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=tmp,
                env=env,
                start_new_session=True,
                umask=0o077,
            )
        except OSError as exc:
            os.close(keepalive)
            raise AdapterError(
                "runtime_missing", "Select an executable native runtime for this adapter."
            ) from exc
        finally:
            os.close(read_fd)
        output = bytearray()
        line_start = 0
        errors = bytearray()
        next_guard = time.monotonic() + 2
        assert proc.stdout is not None and proc.stderr is not None
        try:
            with selectors.DefaultSelector() as sel:
                sel.register(proc.stdout, selectors.EVENT_READ, output)
                sel.register(proc.stderr, selectors.EVENT_READ, errors)
                while sel.get_map() or proc.poll() is None:
                    now = time.monotonic()
                    if now >= deadline:
                        raise AdapterError("timeout", "The runtime exceeded its reserved wall time.")
                    if cancelled and cancelled():
                        raise AdapterError("cancelled", "The controller cancelled the measurement.")
                    if guard and now >= next_guard:
                        resource_guard(scratch)
                        next_guard = now + 2
                    for key, _ in sel.select(min(0.10, deadline - now)):
                        chunk = os.read(key.fd, 65536)
                        if not chunk:
                            sel.unregister(key.fileobj)
                            continue
                        key.data.extend(chunk)
                        if len(output) + len(errors) > max_bytes:
                            raise AdapterError(
                                "output_limit", "The child exceeded the bounded output channel."
                            )
                        if on_stdout_line and key.data is output and b"\n" in chunk:
                            while (line_end := output.find(b"\n", line_start)) != -1:
                                on_stdout_line(bytes(output[line_start:line_end]))
                                line_start = line_end + 1
            if proc.returncode:
                if b"No Metal device" in errors:
                    raise AdapterError(
                        "metal_unavailable", "Start the agent in a native session with Metal access."
                    )
                raise AdapterError(
                    "runtime_failed",
                    f"The engine exited with status {proc.returncode}. Check the pinned runtime, model architecture, and dependencies.",
                )
            return bytes(output)
        finally:
            # The child is the leader of our dedicated process group. Include descendants
            # that keep pipes open after the immediate child has exited.
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(proc.pid, signal.SIGTERM)
                time.sleep(0.04)
                os.killpg(proc.pid, signal.SIGKILL)
            if proc.poll() is None:
                proc.kill()
            os.close(keepalive)
            proc.wait(timeout=3)
            proc.stdout.close()
            proc.stderr.close()
