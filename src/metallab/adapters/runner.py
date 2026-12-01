"""Supervision for registered, trusted executables. Source candidates use a separate worker."""

import contextlib
import os
import platform
import selectors
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

from ..system import (
    CRITICAL_MEMORY_PRESSURE,
    CRITICAL_MEMORY_SECONDS,
    MEMORY_SAMPLE_INTERVAL,
    CriticalMemoryWindow,
    disk_guard,
    memory_pressure_level,
)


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
    if issue := disk_guard(scratch):
        raise AdapterError("disk_pressure", issue)
    if platform.system() == "Darwin":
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
    inkling_draft: Path | None = None,
    cpu_sample: Path | None = None,
    trace_cache_clear: bool = False,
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
            if memory_pressure_level() == CRITICAL_MEMORY_PRESSURE:
                raise AdapterError(
                    "memory_pressure",
                    "macOS is already at critical memory pressure. Wait for it to recover before starting a model.",
                )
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
        if trace_cache_clear:
            env["MLXL3_OPERATION_TRACE"] = "clear_cache"
        if disable_allocator_cache:
            env["MLXL3_ALLOCATOR_CACHE_MIB"] = "0"
        if inkling_draft is not None:
            env["MLXL3_INKLING_DFLASH2"] = str(inkling_draft)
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
        next_memory_sample = time.monotonic()
        next_guard = next_memory_sample + 2
        memory_window = CriticalMemoryWindow()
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
                    if guard and now >= next_memory_sample:
                        level = memory_pressure_level()
                        sampled_at = time.monotonic()
                        next_memory_sample = sampled_at + MEMORY_SAMPLE_INTERVAL
                        if memory_window.observe(level, sampled_at):
                            raise AdapterError(
                                "memory_pressure",
                                f"macOS stayed at critical memory pressure for {CRITICAL_MEMORY_SECONDS:g} seconds. The runtime was stopped.",
                            )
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
