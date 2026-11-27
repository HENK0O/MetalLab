"""Pin committed source, trusted runtimes, and data-only local checkpoints."""

import hashlib
import json
import os
import platform
import re
import shutil
import sys
import tempfile
from pathlib import Path

from .runner import AdapterError, execute, read_system

HARNESS = Path(__file__).with_name("mlx_harness.py")
KINDS = {"fixture", "mlxl3", "mlx-lm"}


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


def json_file(path: Path, limit=64 * 1024**2) -> dict:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise AdapterError(
            "invalid_model", f"Supply a regular local {path.name} within the supported size limit."
        )
    try:
        data = json.loads(path.read_bytes())
        if not isinstance(data, dict):
            raise TypeError()
        return data
    except (TypeError, ValueError, OSError) as exc:
        raise AdapterError("invalid_model", f"Repair the invalid {path.name} file.") from exc


def checkpoint_files(root: Path) -> list[Path]:
    allowed_suffix = {".safetensors", ".json", ".model", ".tiktoken", ".jinja", ".txt"}
    files = []
    for p in root.iterdir():
        if p.name.startswith("."):
            continue
        if p.is_symlink() or p.is_dir():
            raise AdapterError("invalid_model", "Materialize a flat data-only model directory.")
        if p.suffix in {".py", ".so", ".dylib", ".pkl", ".bin", ".pt"}:
            raise AdapterError("model_code_disabled", "Use a data-only safetensors checkpoint.")
        if p.suffix in allowed_suffix:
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


def inspect_model(path, kind=None, cache_dir=None) -> dict:
    if kind == "fixture":
        return {"kind": "fixture", "fingerprint": digest("fixture-model-v1"), "verified": True}
    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        raise AdapterError("model_missing", "Select an existing local model directory.")
    files = checkpoint_files(root)
    config = json_file(root / "config.json")
    tconfig = json_file(root / "tokenizer_config.json") if (root / "tokenizer_config.json").exists() else {}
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
        json_file(root / "quantization_config.json", limit=128 * 1024**2)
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
    if index_path.exists():
        refs = json_file(index_path).get("weight_map")
        shards = {p.name for p in files if p.suffix == ".safetensors"}
        if (
            not isinstance(refs, dict)
            or not refs
            or any(not isinstance(v, str) or v not in shards for v in refs.values())
        ):
            raise AdapterError(
                "model_incomplete", "Materialize every local shard referenced by the weights index."
            )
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
        info = _runtime_json([str(executable), "runtime-info"])
        if not (
            info.get("mlx_enabled")
            and info.get("chat_enabled")
            and info.get("bridge_protocol") == 1
            and info.get("backend", "mlx") == "mlx"
        ):
            raise AdapterError(
                "unsupported_backend", "Build a native MLX/chat release with JSON-lines bridge protocol 1."
            )
        identity = info.get("commit", "")
        if not re.fullmatch("[0-9a-f]{7,40}", identity) or not commit.startswith(identity):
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
    signatures = {str(p): {"sha256": file_digest(p), "stamp": stamp(p)} for p in inputs}
    return {
        "kind": kind,
        "path": str(root),
        "commit": commit,
        "tree": tree,
        "runtime": str(executable),
        "runtime_info": info,
        "runtime_files": signatures,
        "runtime_digest": digest({Path(p).name: v["sha256"] for p, v in signatures.items()}),
        "dependency_digest": locks,
        "adapter_version": 1,
    }


def _runtime_json(argv: list[str]) -> dict:
    try:
        value = json.loads(execute(argv, timeout=15))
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
