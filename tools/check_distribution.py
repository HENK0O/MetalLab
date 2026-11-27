"""Check tracked sources and release archives before publication."""

import re
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path, PurePosixPath


def check(name, data=b""):
    parts = PurePosixPath(name).parts
    banned = {
        ".codex",
        ".agents",
        ".claude",
        ".aws",
        ".venv",
        "node_modules",
        "__pycache__",
        "test-results",
        "playwright-report",
        ".DS_Store",
        "AGENTS.md",
        "runtime.json",
    }
    suffixes = (".safetensors", ".gguf", ".sqlite", ".db", ".pyc", ".key", ".pem", ".trace", ".log")
    # This checker itself contains examples of forbidden names.
    if (
        set(parts) & banned
        or any(s.startswith(".env") for s in parts)
        or name.endswith(suffixes)
        or "implementation-prompt" in name.lower()
    ):
        raise SystemExit("Unexpected file: " + name)
    if len(data) > 12 * 1024**2:
        raise SystemExit("Review oversized release input: " + name)
    if b"\0" not in data[:8192]:
        credentials = rb"gh[pousr]_[a-zA-Z0-9]{30,}|-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----|AKIA[A-Z0-9]{16}"
        absolute = rb"/(?:Users|home)/[a-zA-Z0-9_.-]+/(?:Documents|Library|Downloads|\.cache)/"
        if re.search(credentials, data) or re.search(absolute, data):
            raise SystemExit("Review private material: " + name)


def main():
    for raw in subprocess.check_output(["git", "ls-files", "-z"]).split(b"\0"):
        if raw:
            path = Path(raw.decode())
            check(path.as_posix(), path.read_bytes())
    for archive in map(Path, sys.argv[1:]):
        if archive.suffix == ".whl":
            with zipfile.ZipFile(archive) as z:
                for name in z.namelist():
                    check(name, z.read(name))
                if "metallab/static/index.html" not in z.namelist():
                    raise SystemExit("Build the frontend before packaging.")
        else:
            with tarfile.open(archive) as tar:
                for member in tar.getmembers():
                    if member.isfile():
                        stream = tar.extractfile(member)
                        assert stream
                        check(member.name, stream.read())
    print("Tracked source and requested release archives passed the distribution checks.")


if __name__ == "__main__":
    main()
