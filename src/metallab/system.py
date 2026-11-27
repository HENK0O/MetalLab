"""Host-wide advisory accelerator lock and observed resource guards."""

import fcntl
import os
import platform
import shutil
import stat
import subprocess
import tempfile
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


def pressure_guard(root):
    if shutil.disk_usage(root).free < 256 * 1024 * 1024:
        return "Free at least 256 MiB on the workspace volume before resuming."
    if platform.system() == "Darwin":
        try:
            pressure = subprocess.run(
                ["/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level"],
                capture_output=True,
                timeout=1,
                text=True,
                check=False,
            )
            if pressure.stdout.strip() in ("2", "4"):
                return "macOS reports memory pressure. Free memory before resuming."
        except (OSError, subprocess.TimeoutExpired):
            pass
    return None
