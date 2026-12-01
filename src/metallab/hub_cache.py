"""Prepare a flat local text checkpoint from an existing Hugging Face cache snapshot."""

import os
import re
import shutil
import stat
from contextlib import suppress
from itertools import islice
from pathlib import Path

from .adapters.identity import CHECKPOINT_DATA_SUFFIXES, checkpoint_metadata
from .adapters.runner import AdapterError


def is_hub_snapshot(path: Path) -> bool:
    return (
        path.parent.name == "snapshots"
        and path.parent.parent.name.startswith("models--")
        and re.fullmatch(r"[a-f0-9]{40}", path.name) is not None
    )


def prepare_cache(snapshot: Path, output: Path) -> dict:
    source = snapshot.expanduser().resolve(strict=True)
    if not source.is_dir() or not is_hub_snapshot(source):
        raise ValueError("Select a cached model revision under models--…/snapshots/<commit>.")
    repository = source.parent.parent
    blobs = repository / "blobs"
    destination = output.expanduser().absolute()
    destination = destination.parent.resolve(strict=True) / destination.name
    if destination == repository or repository in destination.parents:
        raise ValueError("Choose a new model folder outside the Hugging Face cache repository.")
    with os.scandir(source) as listing:
        entries = list(islice(listing, 1025))
    if len(entries) > 1024:
        raise ValueError("The cached snapshot contains more than 1024 entries.")
    inputs = {}
    for entry in entries:
        path = Path(entry.path)
        if path.name.startswith(".") or path.suffix not in CHECKPOINT_DATA_SUFFIXES:
            continue
        if path.is_symlink():
            if blobs.is_symlink():
                raise ValueError("The cache blob directory must be a regular directory.")
            resolved = path.resolve(strict=True)
            if resolved.parent != blobs or not re.fullmatch(
                r"(?:[a-f0-9]{40}|[a-f0-9]{64})", resolved.name
            ):
                raise ValueError(f"{path.name} must link to a blob in the same model cache.")
            inputs[path.name] = resolved
        elif entry.is_file(follow_symlinks=False):
            inputs[path.name] = path
        else:
            raise ValueError(f"{path.name} must be a regular model file.")
    if not {"config.json", "tokenizer.json"}.issubset(inputs) or not any(
        name.endswith(".safetensors") for name in inputs
    ):
        raise ValueError("The snapshot needs config.json, tokenizer.json and cached safetensors weights.")
    destination.mkdir(mode=0o700, exist_ok=False)
    created = []
    try:
        for name, path in sorted(inputs.items()):
            descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(descriptor, "rb") as original:
                info = os.fstat(original.fileno())
                if not stat.S_ISREG(info.st_mode):
                    raise ValueError(f"{name} must be a regular model file.")
                target = destination / name
                with target.open("xb") as prepared:
                    created.append(target)
                    shutil.copyfileobj(original, prepared, length=1024**2)
                updated = os.fstat(original.fileno())
                if (info.st_size, info.st_mtime_ns, info.st_ctime_ns) != (
                    updated.st_size,
                    updated.st_mtime_ns,
                    updated.st_ctime_ns,
                ):
                    raise ValueError(f"{name} changed during the copy. Try the snapshot again.")
        _, _, _, kind = checkpoint_metadata(destination)
    except (OSError, ValueError, AdapterError) as exc:
        for path in created:
            path.unlink(missing_ok=True)
        with suppress(OSError):
            destination.rmdir()
        raise ValueError(str(exc)) from exc
    return {"path": str(destination), "adapter": kind, "files": len(created)}
