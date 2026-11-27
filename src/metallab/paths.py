"""Private, user-selected agent storage."""

import os
from pathlib import Path


def workspace(value: str | Path | None = None) -> Path:
    setting = value or os.environ.get("METALLAB_WORKSPACE")
    root = Path(setting or "~/Library/Application Support/MetalLab").expanduser().absolute()
    if root.is_symlink():
        raise ValueError("Choose a private workspace directory without a symbolic link.")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if root.stat().st_uid != os.getuid() or root.stat().st_mode & 0o077:
        raise ValueError("Choose an owner-only directory or set its permissions to 0700.")
    return root.resolve()
