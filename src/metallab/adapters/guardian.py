"""Process-group owner. Loss of the controller pipe cancels its active child."""

import os
import select
import signal
import subprocess
import sys


def main() -> int:
    descriptor = int(sys.argv[1])
    profile = os.environ.pop("METALLAB_CPU_PROFILE", None)
    child = subprocess.Popen(sys.argv[2:], close_fds=True)
    sampler = None
    if profile:
        sampler = subprocess.Popen(
            ["/usr/bin/sample", str(child.pid), "2", "10", "-mayDie", "-file", profile],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    while child.poll() is None or sampler and sampler.poll() is None:
        readable, _, _ = select.select([descriptor], [], [], 0.05)
        if readable and not os.read(descriptor, 1):
            # We are the group leader. This cannot target a recycled PID.
            os.killpg(os.getpgrp(), signal.SIGKILL)
    return child.returncode if child.returncode >= 0 else 128 - child.returncode


if __name__ == "__main__":
    sys.exit(main())
