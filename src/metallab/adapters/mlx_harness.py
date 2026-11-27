"""Owned entry point for an explicitly selected MLX-LM Python environment."""

import hashlib
import importlib.metadata as md
import inspect
import json
import os
import resource
import sys
import time
from pathlib import Path


def environment() -> dict:
    packages = sorted(
        (
            d.metadata.get("Name", ""),
            d.version,
            hashlib.sha256((d.read_text("RECORD") or "").encode()).hexdigest(),
        )
        for d in md.distributions()
    )
    dist = md.distribution("mlx-lm")
    direct = json.loads(dist.read_text("direct_url.json") or "{}")
    modules = {}
    package = Path(str(dist.locate_file("mlx_lm")))
    for path in sorted(package.rglob("*.py")):
        name = path.relative_to(package.parent).as_posix()
        if "/examples/" not in name:
            data = path.read_bytes()
            # Git object IDs use the byte length and the object header before its body.
            modules[name] = hashlib.sha1(
                b"blob " + str(len(data)).encode() + b"\0" + data, usedforsecurity=False
            ).hexdigest()
    source_digest = hashlib.sha256(
        json.dumps(modules, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {
        "version": md.version("mlx-lm"),
        "mlx_version": md.version("mlx"),
        "python_source_digest": source_digest,
        "python": sys.version.split()[0],
        "commit": direct.get("vcs_info", {}).get("commit_id"),
        "dependency_digest": hashlib.sha256(json.dumps(packages).encode()).hexdigest(),
    }


def main() -> dict:
    if sys.argv[1] == "version":
        return environment()
    import mlx.core as mx  # type: ignore[import-not-found]
    from mlx_lm import load, stream_generate  # type: ignore[import-not-found]
    from mlx_lm.generate import generate_step  # type: ignore[import-not-found]

    if (
        not mx.metal.is_available()
        or "prefill_step_size" not in inspect.signature(generate_step).parameters
    ):
        raise RuntimeError("Metal or MLX-LM prefill control unavailable")
    if sys.argv[1] == "probe":
        return {"metal": True, "device": mx.device_info()}
    req = json.load(sys.stdin)
    if not Path(req["model"]).is_absolute() or not os.path.isdir(req["model"]):
        raise ValueError("Model must exist locally")
    mx.random.seed(req["seed"])
    mx.reset_peak_memory()
    started = time.monotonic_ns()
    kwargs: dict = {"tokenizer_config": {"trust_remote_code": False, "local_files_only": True}}
    if "trust_remote_code" in inspect.signature(load).parameters:
        kwargs["trust_remote_code"] = False
    model, tokenizer = load(req["model"], **kwargs)
    mx.synchronize()
    loaded = time.monotonic_ns()
    token_ids = tokenizer.encode(req["prompt"], add_special_tokens=True)
    if not token_ids or (
        req.get("context_limit") and len(token_ids) + req["max_tokens"] > req["context_limit"]
    ):
        raise ValueError("Prompt and requested continuation exceed local context")
    start = time.monotonic_ns()
    arrival = []
    ids = []
    for event in stream_generate(
        model,
        tokenizer,
        prompt=token_ids,
        max_tokens=req["max_tokens"],
        prefill_step_size=req["prefill_step_size"],
    ):
        arrival.append(time.monotonic_ns() - start)
        ids.append(int(event.token))
    if not ids or event.finish_reason not in {"stop", "length"}:
        raise RuntimeError("Incomplete generation stream")
    return {
        "schema": 1,
        "device": mx.device_info(),
        "load_ns": loaded - started,
        "arrival_ns": arrival,
        "token_ids": ids,
        "prompt_tokens": int(event.prompt_tokens),
        "stop_reason": event.finish_reason,
        "prompt_tps": event.prompt_tps,
        "mlx_peak_bytes": mx.get_peak_memory(),
        "mlx_active_bytes": mx.get_active_memory(),
        "mlx_cache_bytes": mx.get_cache_memory(),
        "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


if __name__ == "__main__":
    print(json.dumps(main(), allow_nan=False))
