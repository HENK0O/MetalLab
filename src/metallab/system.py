"""Host-wide advisory accelerator lock and observed resource guards."""

import ctypes
import fcntl
import os
import platform
import shutil
import stat
import tempfile
from functools import cache
from pathlib import Path


def exclusive(path):
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        info = os.fstat(fd)
        if info.st_uid != os.getuid() or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("Unsafe lock file.")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fd
    except BaseException:
        os.close(fd)
        raise


def accelerator_lock():
    return exclusive(Path(tempfile.gettempdir()) / f"metallab-gpu-{os.getuid()}.lock")


def disk_guard(root):
    if shutil.disk_usage(root).free < 256 * 1024 * 1024:
        return "Free at least 256 MiB on the workspace volume before resuming."
    return None


MACOS_PRESSURE_LEVEL = b"kern.memorystatus_vm_pressure_level"
# The Darwin sysctl exposes Dispatch's normal (1), warning (2), and critical (4) flags.
CRITICAL_MEMORY_PRESSURE = 4
MEMORY_SAMPLE_INTERVAL = 0.25
CRITICAL_MEMORY_SECONDS = 3.0


@cache
def _sysctl_reader():
    if platform.system() != "Darwin":
        return None
    reader = getattr(ctypes.CDLL(None), "sysctlbyname", None)
    if reader is not None:
        reader.argtypes = [
            ctypes.c_char_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        reader.restype = ctypes.c_int
    return reader


def memory_pressure_level() -> int | None:
    read = _sysctl_reader()
    if read is None:
        return None
    value = ctypes.c_int()
    size = ctypes.c_size_t(ctypes.sizeof(value))
    if read(MACOS_PRESSURE_LEVEL, ctypes.byref(value), ctypes.byref(size), None, 0) != 0:
        return None
    return value.value if size.value == ctypes.sizeof(value) and value.value in (1, 2, 4) else None


class CriticalMemoryWindow:
    """Require regularly observed critical samples across the entire grace period."""

    def __init__(self):
        self.red_since: float | None = None
        self.last_read_at: float | None = None

    def observe(self, level: int | None, now: float) -> bool:
        gap = self.last_read_at is not None and now - self.last_read_at > 1.0
        self.last_read_at = now
        if level != CRITICAL_MEMORY_PRESSURE:
            self.red_since = None
            return False
        if gap or self.red_since is None:
            self.red_since = now
        return now - self.red_since >= CRITICAL_MEMORY_SECONDS
