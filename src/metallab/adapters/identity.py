"""Pin committed source, trusted runtimes, and data-only local checkpoints."""

import hashlib
import json
import os
import platform
import re
import shutil
import stat
import sys
import tempfile
from itertools import islice
from pathlib import Path

from .runner import AdapterError, execute, read_system

HARNESS = Path(__file__).with_name("mlx_harness.py")
KINDS = {"fixture", "mlxl3", "mlx-lm"}
CHECKPOINT_DATA_SUFFIXES = {".safetensors", ".json", ".model", ".tiktoken", ".jinja", ".txt"}


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stamp(path: Path) -> list[int]:
    s = path.stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def git(root: Path, *args: str) -> str:
    out = read_system(
        "/usr/bin/git" if Path("/usr/bin/git").exists() else shutil.which("git") or "git",
        "--no-optional-locks",
        "-c",
        "core.fsmonitor=false",
        "-C",
        str(root),
        *args,
    )
    if not out:
        raise AdapterError("revision_missing", "Select a commit present in the local checkout.")
    return out


def _read_regular(path: Path, limit: int, *, prefix: int | None = None) -> bytes:
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            raise AdapterError(
                "invalid_model", f"Supply a regular local {path.name} within the supported size limit."
            )
        data = stream.read(prefix if prefix is not None else limit + 1)
        if prefix is None and len(data) > limit:
            raise AdapterError("invalid_model", f"The size of {path.name} changed during inspection.")
        return data


def json_file(path: Path, limit=64 * 1024**2) -> dict:
    try:
        data = json.loads(_read_regular(path, limit))
        if not isinstance(data, dict):
            raise TypeError()
        return data
    except AdapterError:
        raise
    except (TypeError, ValueError, OSError) as exc:
        raise AdapterError("invalid_model", f"Repair the invalid or unreadable {path.name} file.") from exc


def checkpoint_files(root: Path, *, max_entries: int | None = None) -> list[Path]:
    files = []
    with os.scandir(root) as listing:
        entries = list(islice(listing, max_entries + 1)) if max_entries is not None else list(listing)
    if max_entries is not None and len(entries) > max_entries:
        raise AdapterError("model_scan_limit", "Choose the checkpoint folder directly to register it.")
    for entry in entries:
        p = Path(entry.path)
        if p.name.startswith("."):
            continue
        if p.is_symlink() or p.is_dir():
            raise AdapterError("invalid_model", "Materialize a flat data-only model directory.")
        if p.suffix in {".py", ".so", ".dylib", ".pkl", ".bin", ".pt"}:
            raise AdapterError("model_code_disabled", "Use a data-only safetensors checkpoint.")
        if p.suffix in CHECKPOINT_DATA_SUFFIXES:
            if p.is_symlink() or not p.is_file():
                raise AdapterError(
                    "invalid_model", "Materialize model files within the approved directory."
                )
            files.append(p)
    if not any(p.suffix == ".safetensors" for p in files) or not (root / "tokenizer.json").is_file():
        raise AdapterError(
            "model_incomplete", "Provide local safetensors weights, config.json, and tokenizer.json."
        )
    return sorted(files)


def _quantization_metadata(path: Path, *, lightweight: bool) -> dict:
    size = path.stat().st_size
    if lightweight and 1024**2 < size <= 128 * 1024**2:
        prefix = _read_regular(path, 128 * 1024**2, prefix=1024)
        # EXL3 manifests embed large calibration data after this header.
        # Full JSON validation still runs before the weights may be used.
        if re.match(rb'\s*\{\s*"quant_method"\s*:\s*"exl3"\s*[,}]', prefix):
            return {"quant_method": "exl3"}
        raise AdapterError(
            "model_scan_limit",
            "Register this checkpoint manually to verify its large quantization manifest.",
        )
    return json_file(path, limit=(1024**2 if lightweight else 128 * 1024**2))


def checkpoint_metadata(root: Path, kind=None, *, lightweight=False):
    """Validate the local model layout and manifests without opening weight files."""
    files = checkpoint_files(root, max_entries=1024 if lightweight else None)
    metadata_limit = 8 * 1024**2 if lightweight else 64 * 1024**2
    config = json_file(root / "config.json", limit=metadata_limit)
    tconfig = (
        json_file(root / "tokenizer_config.json", limit=metadata_limit)
        if (root / "tokenizer_config.json").exists()
        else {}
    )
    for settings in (config, config.get("text_config", {}), tconfig):
        if not isinstance(settings, dict) or any(
            settings.get(k) for k in ("auto_map", "model_file", "trust_remote_code", "_auto_class")
        ):
            raise AdapterError(
                "model_code_disabled", "Use a checkpoint with a built-in model and tokenizer architecture."
            )
    for field in (
        "tokenizer_file",
        "vocab_file",
        "merges_file",
        "special_tokens_map_file",
        "added_tokens_file",
        "chat_template_file",
    ):
        value = tconfig.get(field)
        if value is not None and (
            not isinstance(value, str) or Path(value).name != value or value not in {p.name for p in files}
        ):
            raise AdapterError(
                "invalid_model", "Materialize all tokenizer inputs inside the registered model."
            )
    for settings in (config, config.get("text_config", {})):
        if not re.fullmatch(
            r"[a-zA-Z0-9_\-]+", str(settings.get("model_type", config.get("model_type", "")))
        ):
            raise AdapterError(
                "unsupported_model", "The checkpoint must declare a built-in text model_type."
            )
    if not re.fullmatch(r"[a-zA-Z0-9_\-]+", str(config.get("model_type", ""))):
        raise AdapterError("unsupported_model", "The checkpoint must declare a built-in text model_type.")
    q = (
        _quantization_metadata(root / "quantization_config.json", lightweight=lightweight)
        if (root / "quantization_config.json").exists()
        else config.get("quantization", {})
    )
    family = "mlxl3" if isinstance(q, dict) and q.get("quant_method") == "exl3" else "mlx-lm"
    if q is not None and not isinstance(q, dict):
        raise AdapterError("invalid_model", "The quantization manifest must be a JSON object.")
    if kind and kind != family:
        raise AdapterError(
            "model_mismatch", "Select EXL3 weights for MLXL3 or standard MLX-LM weights for MLX-LM."
        )
    index_path = root / "model.safetensors.index.json"
    # Huge EXL3 tensor maps are checked in full at registration. During a scan
    # their existence and the presence of flat weight files are sufficient.
    if index_path.exists() and (
        not lightweight or family != "mlxl3" or index_path.stat().st_size <= metadata_limit
    ):
        refs = json_file(index_path, limit=metadata_limit).get("weight_map")
        shards = {p.name for p in files if p.suffix == ".safetensors"}
        if (
            not isinstance(refs, dict)
            or not refs
            or any(not isinstance(v, str) or v not in shards for v in refs.values())
        ):
            raise AdapterError(
                "model_incomplete", "Materialize every local shard referenced by the weights index."
            )
    return files, config, q, family


def inspect_model(path, kind=None, cache_dir=None) -> dict:
    if kind == "fixture":
        return {"kind": "fixture", "fingerprint": digest("fixture-model-v1"), "verified": True}
    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        raise AdapterError("model_missing", "Select an existing local model directory.")
    files, config, q, family = checkpoint_metadata(root, kind)
    cached = {}
    cache_file = None
    if cache_dir:
        cache = Path(cache_dir)
        cache.mkdir(parents=True, exist_ok=True, mode=0o700)
        cache_file = cache / (digest(str(root)) + ".json")
        if cache_file.is_file() and not cache_file.is_symlink():
            try:
                cached = json_file(cache_file)
            except AdapterError:
                pass
    entries = {}
    for p in files:
        version = stamp(p)
        previous = cached.get(p.name, {})
        checksum = previous.get("sha256") if previous.get("stamp") == version else None
        if not checksum:
            checksum = file_digest(p)
        if stamp(p) != version:
            raise AdapterError(
                "identity_changed", "The model changed during verification. Register it again."
            )
        entries[p.name] = {"sha256": checksum, "stamp": version}
    if cache_file:
        with tempfile.NamedTemporaryFile(mode="w", dir=cache_file.parent, delete=False) as f:
            json.dump(entries, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(f.name, cache_file)
    fingerprints = {k: v["sha256"] for k, v in entries.items()}
    return {
        "kind": family,
        "path": str(root),
        "architecture": config["model_type"],
        "quantization": {
            k: v
            for k, v in (q or {}).items()
            if k in {"quant_method", "bits", "group_size", "head_bits", "codebook"}
        },
        "context_limit": config.get("text_config", config).get("max_position_embeddings"),
        "verified": True,
        "files": entries,
        "fingerprint": digest(fingerprints),
        "tokenizer_digest": digest(
            {
                k: v
                for k, v in fingerprints.items()
                if k
                in {
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "special_tokens_map.json",
                    "chat_template.jinja",
                    "vocab.json",
                    "merges.txt",
                }
            }
        ),
    }


def check_model(model: dict) -> None:
    root = Path(model["path"])
    actual = {p.name: stamp(p) for p in checkpoint_files(root)}
    if actual != {n: e["stamp"] for n, e in model["files"].items()}:
        raise AdapterError(
            "identity_changed", "Model files changed since registration. Register this revision again."
        )


def register_engine(kind, path=None, revision="HEAD", runtime=None) -> dict:
    if kind not in KINDS:
        raise AdapterError("unknown_engine", "Choose mlxl3, mlx-lm, or fixture.")
    if kind == "fixture":
        return {
            "kind": kind,
            "commit": "fixture-v1",
            "tree": "fixture-v1",
            "runtime_digest": digest("fixture-runtime-v1"),
        }
    root = Path(path).expanduser().resolve()
    commit = git(root, "rev-parse", "--verify", "--end-of-options", f"{revision}^{{commit}}")
    tree = git(root, "rev-parse", f"{commit}^{{tree}}")
    executable = (
        Path(runtime or (root / "target/release/mlxl3-rs" if kind == "mlxl3" else sys.executable))
        .expanduser()
        .absolute()
    )
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise AdapterError(
            "runtime_missing",
            "Select the pinned native executable or an installed MLX-LM Python environment.",
        )
    if kind == "mlxl3":
        info = _mlxl3_runtime_info(executable)
        if not commit.startswith(info["commit"]):
            raise AdapterError(
                "runtime_revision_mismatch", "Supply a clean native binary built from the selected commit."
            )
        inputs = [
            p
            for p in executable.parent.iterdir()
            if p.suffix in {".dylib", ".metallib"} or p.name == "engine.json"
        ]
        inputs.append(executable)
        locks = git(root, "rev-parse", f"{commit}:Cargo.lock")
        array_source = (
            read_system("/usr/bin/git", "-C", str(root), "show", f"{commit}:native/src/array.rs") or ""
        )
        info["allocator_cache_limit_supported"] = "MLXL3_ALLOCATOR_CACHE_MIB" in array_source
    else:
        info = _runtime_json([str(executable), "-I", "-B", str(HARNESS), "version"])
        if info.get("commit") != commit:
            raise AdapterError(
                "runtime_revision_mismatch",
                "Install mlx-lm from the selected Git commit with pip/uv before registering its Python.",
            )
        tree_rows = git(root, "ls-tree", "-r", commit, "--", "mlx_lm").splitlines()
        source = {}
        for row in tree_rows:
            meta, _, name = row.partition("\t")
            if name.endswith(".py") and "/examples/" not in name:
                source[name] = meta.split()[-1]
        if not source or info.get("python_source_digest") != digest(source):
            raise AdapterError(
                "runtime_revision_mismatch", "MLX-LM module contents differ from the selected source tree."
            )
        inputs = [executable, HARNESS]
        locks = info["dependency_digest"]
    return _engine_identity(kind, root, commit, tree, executable, info, locks, _runtime_files(inputs))


def _runtime_files(inputs):
    return {str(p): {"sha256": file_digest(p), "stamp": stamp(p)} for p in inputs}


def _engine_identity(kind, root, commit, tree, executable, info, locks, signatures):
    return {
        "kind": kind,
        "path": str(root) if root is not None else None,
        "commit": commit,
        "tree": tree,
        "runtime": str(executable),
        "runtime_info": info,
        "runtime_files": signatures,
        "runtime_digest": digest({Path(p).name: v["sha256"] for p, v in signatures.items()}),
        "dependency_digest": locks,
        "adapter_version": 1,
    }


def installed_mlxl3_paths(home: Path | None = None) -> tuple[Path, ...]:
    return tuple(
        directory / "MLXL3 Desktop.app" / "Contents" / "Resources" / "runtime" / "mlxl3"
        for directory in (Path("/Applications"), (home or Path.home()) / "Applications")
    )


def _installed_manifest(executable: Path) -> dict:
    if not executable.is_file() or executable.resolve() != executable or not os.access(executable, os.X_OK):
        raise AdapterError("runtime_missing", "Install MLXL3 Desktop in Applications.")
    manifest = json_file(executable.parent / "engine.json", limit=512 * 1024)
    if manifest.get("architecture") != "arm64" or manifest.get("bridge_protocol") != 1:
        raise AdapterError("unsupported_backend", "Update MLXL3 Desktop to a native MLX/chat release.")
    return manifest


def probe_installed_mlxl3(executable: Path) -> dict:
    _installed_manifest(executable)
    return _mlxl3_runtime_info(executable, timeout=4)


def register_installed_mlxl3(runtime: str | Path, revision: str) -> dict:
    """Pin the installed application runtime for a checkout-free measurement."""
    executable = Path(runtime)
    if executable not in installed_mlxl3_paths():
        raise AdapterError("runtime_missing", "Choose the installed MLXL3 Desktop runtime.")
    manifest = _installed_manifest(executable)
    files = manifest.get("files")
    if not isinstance(files, dict) or "mlxl3" not in files or len(files) > 32:
        raise AdapterError("runtime_manifest", "Repair the MLXL3 Desktop runtime installation.")
    inputs = []
    for name, expected in files.items():
        candidate = executable.parent / name
        if (
            not re.fullmatch(r"(?:mlxl3|[A-Za-z0-9._-]+\.(?:dylib|metallib))", name)
            or candidate.is_symlink()
            or not candidate.is_file()
            or not isinstance(expected, dict)
            or candidate.stat().st_size != expected.get("size")
        ):
            raise AdapterError("runtime_manifest", "Repair the MLXL3 Desktop runtime installation.")
        inputs.append(candidate)
    signatures = _runtime_files([*inputs, executable.parent / "engine.json"])
    if any(
        signatures[str(candidate)]["sha256"] != files[candidate.name].get("sha256") for candidate in inputs
    ):
        raise AdapterError(
            "runtime_manifest", "The installed MLXL3 Desktop runtime differs from its manifest."
        )
    info = _mlxl3_runtime_info(executable)
    if info["commit"] != revision:
        raise AdapterError(
            "runtime_revision_mismatch", "Find the current MLXL3 Desktop runtime and try again."
        )
    return {
        **_engine_identity("mlxl3", None, revision, None, executable, info, None, signatures),
        "runtime_only": True,
    }


def _mlxl3_runtime_info(executable: Path, *, timeout: int = 15) -> dict:
    info = _runtime_json([str(executable), "runtime-info"], timeout=timeout, max_bytes=64 * 1024)
    identity = info.get("commit")
    if not (
        info.get("mlx_enabled") is True
        and info.get("chat_enabled") is True
        and info.get("bridge_protocol") == 1
        and info.get("backend", "mlx") == "mlx"
    ):
        raise AdapterError(
            "unsupported_backend", "Build a native MLX/chat release with JSON-lines bridge protocol 1."
        )
    if not isinstance(identity, str) or not re.fullmatch("[0-9a-f]{7,40}", identity):
        raise AdapterError("runtime_revision_mismatch", "Supply a runtime with an embedded Git revision.")
    return info


def _runtime_json(argv: list[str], *, timeout: int = 15, max_bytes: int = 4 * 1024**2) -> dict:
    try:
        value = json.loads(execute(argv, timeout=timeout, max_bytes=max_bytes))
        if isinstance(value, dict):
            return value
    except (ValueError, UnicodeError) as exc:
        if isinstance(exc, AdapterError):
            raise
    raise AdapterError("runtime_schema", "The runtime identity report has an unsupported schema.")


def hardware_profile() -> dict:
    native = platform.system() == "Darwin" and platform.machine() == "arm64"
    size = read_system("/usr/sbin/sysctl", "-n", "hw.memsize") if native else None
    return {
        "system": platform.system(),
        "arch": platform.machine(),
        "native_arm64": native,
        "os_version": platform.mac_ver()[0] or platform.release(),
        "os_build": read_system("/usr/bin/sw_vers", "-buildVersion") if native else None,
        "chip": read_system("/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string") if native else None,
        "memory_bytes": int(size) if size and size.isdigit() else None,
        "thermal_state": read_system("/usr/bin/pmset", "-g", "therm") if native else None,
        "swap": read_system("/usr/sbin/sysctl", "-n", "vm.swapusage") if native else None,
        "power_source": (read_system("/usr/bin/pmset", "-g", "batt") or "").splitlines()[:1]
        if native
        else None,
        "memory_pressure": read_system("/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level")
        if native
        else None,
        "cpu_sampler": bool(native and shutil.which("sample")),
        "metal_trace": "unverified; check xctrace list templates and permissions separately",
    }
