"""Registered adapters for offline, single-request greedy generation."""

import itertools
import json
import math
import re
import time
from collections.abc import Callable
from pathlib import Path

from .desktop import ProfileSettings, checked_profile, desktop_runtime_profile
from .identity import HARNESS, check_model, digest, hardware_profile, inspect_model, register_engine, stamp
from .runner import AdapterError, execute

__all__ = [
    "AdapterError",
    "benchmark",
    "desktop_runtime_profile",
    "hardware_profile",
    "inspect_model",
    "preset_workload",
    "probe",
    "register_engine",
]
STEPS = (128, 256, 512, 1024, 2048, 4096)
UNITS = {
    "decode_tps": "tokens/s",
    "prefill_tps": "tokens/s",
    "ttft_ms": "ms",
    "load_ms": "ms",
    "peak_memory_bytes": "bytes",
    "total_ms": "ms",
}


PRESETS = ("small", "medium", "long", "stress", "sustained", "repeated-prefix")


def preset_workload(name: str, context_limit=4096) -> dict:
    limit = min(16384, max(16, context_limit or 4096))
    sizes = {
        "small": (1, 16),
        "medium": (16, 64),
        "long": (128, 128),
        "stress": (max(1, (limit - 64) // 7), 32),
        "sustained": (1, 256),
        "repeated-prefix": (16, 32),
    }
    if name not in sizes:
        raise AdapterError("invalid_workload", "Select a versioned text workload preset.")
    repetitions, requested = sizes[name]
    max_tokens = min(requested, max(1, limit // 3))
    repeats = min(repetitions, max(1, (limit - max_tokens - 12) // 7))
    prefix = "Repeat the number two. " * repeats
    prompt = prefix if name != "repeated-prefix" else prefix + "Which number appeared?"
    held_out = (
        prefix + "How many distinct numbers appeared?"
        if name == "repeated-prefix"
        else "List the first three prime numbers."
    )
    return {
        "name": name,
        "suite_version": 1,
        "prompt": prompt,
        "held_out_prompt": held_out,
        "max_tokens": max_tokens,
        "seed": 0,
    }


def probe(engine: dict, model: dict | None = None) -> dict:
    kind = engine["kind"]
    reasons = []
    if kind != "fixture":
        if not hardware_profile()["native_arm64"]:
            reasons.append("Use a native arm64 macOS process with a Metal device.")
        if not engine.get("runtime") or not Path(engine["runtime"]).is_file():
            reasons.append("Register the executable for the selected revision.")
        elif kind == "mlx-lm" and not reasons:
            try:
                execute([engine["runtime"], "-I", "-B", str(HARNESS), "probe"], timeout=20)
            except AdapterError as exc:
                reasons.append(str(exc))
    if model and model.get("kind") != kind:
        reasons.append("Register a matching data-only checkpoint for this adapter.")
    return {
        "ready": not reasons,
        "kind": kind,
        "reasons": reasons,
        "fixture": kind == "fixture",
        "recipes": {"prefill_step_size": list(STEPS)} if kind in {"mlx-lm", "fixture"} else {},
        "profiling": "native phase timers" if kind != "fixture" else "synthetic phase timers",
        "source_execution": False,
        "conditions": ["fresh process, cold model, cold prompt cache; system file cache uncontrolled"],
    }


def number(value, field, *, integer=False, positive=False):
    if (
        isinstance(value, bool)
        or not isinstance(value, int if integer else (int, float))
        or not math.isfinite(value)
        or value < 0
        or (positive and not value)
    ):
        raise AdapterError("invalid_report", f"Runtime report has an invalid {field}.")
    return value


def _metadata(metrics: dict, source: str) -> dict:
    return {
        k: {
            "unit": UNITS[k],
            "status": "unavailable"
            if v is None
            else (
                "estimated"
                if source == "synthetic fixture"
                else "derived"
                if k.endswith("_tps")
                else "measured"
            ),
            "source": source,
            "reason": "Fewer than two output tokens or the adapter did not expose this counter."
            if v is None
            else None,
        }
        for k, v in metrics.items()
    }


def _matches_bridge_revision(ready, commit):
    revision = ready.get("runtime_commit")
    return (
        ready.get("bridge_protocol") == 1
        and isinstance(revision, str)
        and re.fullmatch("[0-9a-f]{7,40}", revision)
        and commit.startswith(revision)
    )


def mlxl3_progress(commit, model_path, report):
    """Observe complete bridge events without persisting raw output or token text."""
    ready = False
    generated = False

    def observe(line: bytes):
        nonlocal ready, generated
        if generated:
            return
        try:
            event = json.loads(line)
        except (ValueError, UnicodeError):
            return
        if not isinstance(event, dict):
            return
        kind = event.get("type")
        if kind == "loading" and event.get("model") == model_path and not ready:
            report("loading_model")
        elif (
            kind == "ready" and event.get("model") == model_path and _matches_bridge_revision(event, commit)
        ):
            ready = True
            report("model_ready")
        elif ready and kind == "delta" and event.get("request_id") == "measurement" and event.get("text"):
            generated = True
            report("generating")

    return observe


def _memory_counters(report):
    return (
        {
            key: value
            for key, value in report.items()
            if type(value) is int and key not in {"process_id", "process_start_abstime"}
        }
        if isinstance(report, dict)
        else {}
    )


def parse_mlxl3(
    data: bytes,
    commit: str,
    model_path: str,
    max_tokens: int,
    settings: ProfileSettings | None = None,
    tuning_key: str | None = None,
    *,
    trace_cache_clear: bool = False,
) -> dict:
    try:
        events = [json.loads(line) for line in data.splitlines() if line.strip()]
        if not all(isinstance(e, dict) for e in events):
            raise ValueError()
        if any(e.get("type") == "error" for e in events):
            raise AdapterError(
                "engine_rejected",
                "The native bridge rejected the local model or workload. Check architecture and context support.",
            )
        (ready,) = [e for e in events if e.get("type") == "ready"]
        (done,) = [
            e for e in events if e.get("type") == "complete" and e.get("request_id") == "measurement"
        ]
        if not _matches_bridge_revision(ready, commit):
            raise AdapterError(
                "runtime_revision_mismatch", "The bridge identity differs from the pinned runtime."
            )
        if ready["model"] != model_path or events.index(ready) >= events.index(done):
            raise AdapterError(
                "model_mismatch", "The bridge reported a different model or an invalid event order."
            )
        s = done["stats"]
        n = number(s["generated_tokens"], "generated_tokens", integer=True)
        p = number(s["prompt_tokens"], "prompt_tokens", integer=True, positive=True)
        if (
            not 0 < n <= max_tokens
            or s["decode_tokens"] != n - 1
            or s["cached_prompt_tokens"] != 0
            or s["evaluated_prompt_tokens"] != p
        ):
            raise AdapterError(
                "invalid_report", "Unexpected counts, prompt-cache reuse or truncated generation."
            )
        requested = settings or ProfileSettings.model_validate({})
        if (
            done.get("context_full")
            or s.get("tool_rounds", 0)
            or (s.get("dflash_blocks") and not requested.dflash2)
            or (s.get("mtp_blocks") and not requested.mtp)
            or (s.get("dspark_blocks") and settings is not None and not requested.dspark)
        ):
            raise AdapterError(
                "unexpected_dispatch", "Context truncation or an unexpected dispatch invalidated this run."
            )
        dec_s = number(s["decode_seconds"], "decode time", positive=n > 1)
        pre_s = number(s["prefill_seconds"], "prefill time", positive=True)
        mem = s.get("memory") or {}
        metrics = {
            "decode_tps": (n - 1) / dec_s if n > 1 else None,
            "prefill_tps": p / pre_s,
            "ttft_ms": 1000 * number(s["ttft_seconds"], "ttft"),
            "load_ms": 1000 * number(ready["load_seconds"], "load time"),
            "total_ms": 1000 * number(s["elapsed_seconds"], "elapsed time"),
            "peak_memory_bytes": number(mem["mlx_peak_bytes"], "allocator peak", integer=True)
            if mem.get("mlx_peak_bytes") is not None
            else None,
        }
        thash = done.get("token_hash")
        if thash is not None and not re.fullmatch("[0-9a-f]{16}", thash):
            raise ValueError()
        native_stop = done.get("stop_reason")
        if native_stop == "max_tokens" and n != max_tokens:
            raise AdapterError(
                "invalid_report", "The engine reported the token limit with a mismatched count."
            )
        stop = {"max_tokens": "length", "eos": "stop"}.get(native_stop)
        quality = {
            "token_ids": None,
            "token_hash": thash,
            "generated_tokens": n,
            "stop_reason": stop or ("length" if n == max_tokens else "engine_stop_unspecified"),
        }
        # Exclude returned text, local paths and request contents from numeric evidence.
        raw = {
            "stats": {k: v for k, v in s.items() if isinstance(v, (int, float)) or v is None},
            "memory": _memory_counters(mem),
            "load_memory": _memory_counters(ready.get("memory")),
            "ready": {
                k: ready.get(k)
                for k in (
                    "runtime_version",
                    "runtime_commit",
                    "mlx_version",
                    "load_seconds",
                    "dflash_supported",
                    "mtp_supported",
                    "context_limit",
                    "bridge_protocol",
                )
            },
            "token_hash": thash,
        }
        if trace_cache_clear:
            from ..operation_trace import parse_cache_trace

            raw["operation_trace"] = parse_cache_trace(events, ready, done, n)
        generation_mode: dict = next(
            (
                event
                for event in events
                if event.get("type") == "generation_mode" and event.get("request_id") == "measurement"
            ),
            {},
        )
        raw["generation_mode"] = {
            k: generation_mode[k]
            for k in (
                "mtp_requested",
                "mtp_active",
                "mtp_depth",
                "mtp_sampling",
                "dflash_requested",
                "dflash_active",
                "dflash_mode",
                "dflash_proposals",
            )
            if type(generation_mode.get(k)) in {bool, int}
        }
        if tuning_key:
            reported_key = ready.get("mtp_tuning_key" if requested.mtp else "dflash_tuning_key")
            raw["tuning_identity_matched"] = reported_key == tuning_key
        raw["load_memory"] = {
            k: v
            for k, v in (ready.get("memory") or {}).items()
            if type(v) is int and k not in {"process_id", "process_start_abstime"}
        }
        raw["ready"].update(
            {
                k: ready[k]
                for k in ("dspark_supported", "dspark_default", "memory_saver_supported")
                if type(ready.get(k)) is bool
            }
        )
        flash = ready.get("flash")
        if isinstance(flash, dict) and isinstance(flash.get("target_policy"), dict):
            raw["flash_target_policy"] = {
                key: v for key, v in flash["target_policy"].items() if isinstance(v, (bool, int))
            }
        limitations = [
            "The native bridge supplies an ordered token hash; individual token IDs are unavailable. Older bridge revisions omit the exact reason for early stopping.",
            "Request allocator peak and load-time memory are recorded separately. TTFT is the engine boundary; end-to-end first text is a separate native counter.",
        ]
        for enabled, name, key, evidence in (
            (requested.mtp, "MTP", "mtp_blocks", generation_mode.get("mtp_active")),
            (requested.dflash2, "DFlash2", "dflash_blocks", generation_mode.get("dflash_active")),
            (requested.dspark, "Inkling DFlash2", "dspark_blocks", None),
        ):
            if enabled and not s.get(key) and evidence is not True:
                limitations.append(
                    f"The request enabled {name}. The engine did not report activity during this sample."
                )
        return {
            "metrics": metrics,
            "quality": quality,
            "prompt_tokens": p,
            "raw": raw,
            "metric_info": _metadata(metrics, "MLXL3 native bridge v1, single generation round"),
            "limitations": [
                "The native bridge supplies an ordered token hash; individual token IDs are unavailable. Older bridge revisions omit the exact reason for early stopping.",
                "Allocator peak comes from the generation report. The ready event may provide separate startup memory counters. TTFT is the engine boundary.",
            ],
        }
    except (KeyError, TypeError, ValueError, ArithmeticError) as exc:
        if isinstance(exc, AdapterError):
            raise
        raise AdapterError("invalid_report", "Unsupported or incomplete MLXL3 protocol 1 report.") from exc


def parse_mlx(data: bytes, max_tokens: int) -> dict:
    try:
        r = json.loads(data)
        if r["schema"] != 1 or r["stop_reason"] not in {"length", "stop"}:
            raise ValueError()
        ids = r["token_ids"]
        times = r["arrival_ns"]
        if (
            not 0 < len(ids) <= max_tokens
            or len(times) != len(ids)
            or any(type(i) is not int or i < 0 for i in ids)
        ):
            raise ValueError()
        for t in times:
            number(t, "token arrival", positive=True, integer=True)
        if any(y <= x for x, y in itertools.pairwise(times)) or (
            r["stop_reason"] == "length" and len(ids) != max_tokens
        ):
            raise ValueError()
        metrics = {
            "decode_tps": (len(ids) - 1) * 1e9 / (times[-1] - times[0]) if len(ids) > 1 else None,
            "prefill_tps": number(r["prompt_tps"], "prefill", positive=True),
            "ttft_ms": times[0] / 1e6,
            "load_ms": number(r["load_ns"], "load", positive=True) / 1e6,
            "total_ms": times[-1] / 1e6,
            "peak_memory_bytes": number(r["mlx_peak_bytes"], "peak bytes", integer=True),
        }
        return {
            "metrics": metrics,
            "quality": {
                "token_ids": ids,
                "token_hash": digest(ids),
                "generated_tokens": len(ids),
                "stop_reason": r["stop_reason"],
            },
            "raw": r,
            "prompt_tokens": number(r["prompt_tokens"], "prompt_tokens", integer=True, positive=True),
            "metric_info": _metadata(metrics, "MLX-LM stream_generate and MLX allocator"),
            "limitations": [
                "Stream timings count the terminal token event, including EOS. MLX-LM prompt TPS includes first-token computation.",
                "Allocator peak resets before loading. Request timing excludes tokenization and model load.",
            ],
        }
    except (ValueError, TypeError, KeyError, ArithmeticError) as exc:
        if isinstance(exc, AdapterError):
            raise
        raise AdapterError(
            "invalid_report", "MLX-LM returned an invalid or incomplete generation stream."
        ) from exc


def benchmark(
    engine: dict,
    model: dict,
    workload: dict,
    config: dict | None = None,
    *,
    cancelled: Callable[[], bool] | None = None,
    timeout: float = 120,
    workdir=None,
    _cpu_sample: Path | None = None,
    trace_cache_clear: bool = False,
    runtime_profile: dict | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict:
    deadline = time.monotonic() + timeout
    if not 0 < timeout <= 86400:
        raise AdapterError("invalid_plan", "Choose a finite wall-time budget.")
    if cancelled and cancelled():
        raise AdapterError("cancelled", "The controller cancelled the measurement.")
    kind = engine["kind"]
    if trace_cache_clear and (
        kind != "mlxl3" or (engine.get("runtime_info") or {}).get("operation_trace_protocol") != 1
    ):
        raise AdapterError(
            "trace_unavailable", "This registered MLXL3 build does not provide operation tracing."
        )
    prompt = workload.get("prompt", "")
    limit = workload.get("max_tokens", 16)
    seed = workload.get("seed", 0)
    if (
        not isinstance(prompt, str)
        or not prompt.strip()
        or len(prompt.encode()) > 128 * 1024
        or type(limit) is not int
        or not 1 <= limit <= 4096
        or type(seed) is not int
        or not 0 <= seed < 2**32
    ):
        raise AdapterError(
            "invalid_workload", "Supply a nonempty local prompt, 1–4096 output tokens and an unsigned seed."
        )
    if kind != model["kind"]:
        raise AdapterError("model_mismatch", "The model format does not match the engine.")
    config = config or {}
    allowed = {"prefill_step_size"} if kind in {"fixture", "mlx-lm"} else set()
    if (
        set(config) - allowed
        or type(config.get("prefill_step_size", 2048)) is not int
        or config.get("prefill_step_size", 2048) not in STEPS
    ):
        raise AdapterError(
            "invalid_recipe", "Select an approved prefill size supported by the registered adapter."
        )
    effective: dict = {"prefill_step_size": config.get("prefill_step_size", 2048)} if allowed else {}
    result: dict
    if kind == "fixture":
        # Controlled, deterministic responses. Every fixture result carries its provenance.
        value = {128: 0.9, 256: 1.04, 512: 1.12, 1024: 1.06, 2048: 1.0, 4096: 0.98}[
            effective["prefill_step_size"]
        ]
        ids = [(int(digest([prompt, seed, i])[:6], 16) % 30000) for i in range(limit)]
        metrics = {
            "decode_tps": 32 * value if limit > 1 else None,
            "prefill_tps": 110 * value,
            "peak_memory_bytes": 268435456,
            "load_ms": 120.0,
            "ttft_ms": 81.0,
            "total_ms": 81 + 1000 * (limit - 1) / (32 * value),
        }
        result = {
            "quality": {
                "token_ids": ids,
                "token_hash": digest(ids),
                "generated_tokens": limit,
                "stop_reason": "length",
            },
            "metrics": metrics,
            "metric_info": _metadata(metrics, "synthetic fixture"),
            "raw": {"fixture_version": 1},
            "prompt_tokens": len(prompt.split()),
            "limitations": ["Synthetic timings are deterministic test controls."],
        }
    else:
        if not hardware_profile()["native_arm64"]:
            raise AdapterError("unsupported_host", "Run this adapter in native arm64 macOS.")
        if any(
            not Path(p).is_file() or stamp(Path(p)) != s["stamp"]
            for p, s in engine["runtime_files"].items()
        ):
            raise AdapterError(
                "identity_changed", "The registered runtime or one of its dependencies changed."
            )
        check_model(model)
        runtime = engine["runtime"]
        if kind == "mlxl3":
            profile = checked_profile(runtime_profile, model) if runtime_profile is not None else None
            requested = profile.settings if profile else ProfileSettings.model_validate({})
            req = {
                "type": "generate",
                "request_id": "measurement",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": limit,
                "temperature": 0.0,
                "top_k": 0,
                "repetition_penalty": 1.0,
                "reuse_prompt_cache": False,
                "mcp_enabled": False,
                **requested.model_dump(exclude_none=True),
            }
            draft = profile.draft if profile else None
            if draft and draft.kind == "mtp":
                req["mtp_head_path"] = draft.path
            if draft and draft.kind == "dflash2":
                req["dflash_draft_path"] = draft.path
            context = (
                profile.context_length
                if profile
                else min(model.get("context_limit") or 4096, max(4096, limit + 8))
            )
            low_memory = not profile and engine["runtime_info"].get(
                "allocator_cache_limit_supported", False
            )
            if low_memory:
                effective["allocator_cache_mib"] = 0
            output = execute(
                [
                    runtime,
                    "--registry",
                    "isolated-registry.json",
                    "bridge",
                    model["path"],
                    "--context-length",
                    str(context),
                ],
                stdin=(json.dumps(req) + "\n").encode(),
                timeout=deadline - time.monotonic(),
                cancelled=cancelled,
                workdir=workdir,
                guard=True,
                cpu_sample=_cpu_sample,
                **({"trace_cache_clear": True} if trace_cache_clear else {}),
                disable_allocator_cache=low_memory,
                inkling_draft=Path(draft.path) if draft and draft.kind == "dspark" else None,
                on_stdout_line=mlxl3_progress(engine["commit"], model["path"], progress)
                if progress
                else None,
            )
            result = parse_mlxl3(
                output,
                engine["commit"],
                model["path"],
                limit,
                requested,
                profile.tuning_key if profile else None,
                trace_cache_clear=trace_cache_clear,
            )
            effective.update(
                context_length=result["raw"]["ready"].get("context_limit") or context,
                mcp=False,
                reuse_prompt_cache=req["reuse_prompt_cache"],
                **requested.model_dump(exclude_none=True),
            )
            if profile and runtime_profile is not None:
                result["limitations"].extend(profile.limitations)
                effective["runtime_profile"] = {
                    "source": profile.source,
                    "settings": requested.model_dump(exclude_none=True),
                    "draft_fingerprint": draft.fingerprint if draft else None,
                }
                if profile.tuning_key:
                    calibrated = result["raw"]["tuning_identity_matched"]
                    effective["runtime_profile"]["verified_tuning"] = calibrated
                    if not calibrated:
                        result["limitations"].append(
                            "The engine reported a different tuning identity. The saved depth was requested but its calibration is unverified."
                        )
                checked_profile(runtime_profile, model)
        elif kind == "mlx-lm":
            info = json.loads(
                execute(
                    [runtime, "-I", "-B", str(HARNESS), "version"],
                    timeout=min(15, deadline - time.monotonic()),
                    cancelled=cancelled,
                    workdir=workdir,
                )
            )
            if info != engine["runtime_info"]:
                raise AdapterError(
                    "identity_changed", "The installed MLX-LM environment changed after registration."
                )
            req = {
                "model": model["path"],
                "prompt": prompt,
                "max_tokens": limit,
                "seed": seed,
                "context_limit": model.get("context_limit"),
                **effective,
            }
            output = execute(
                [runtime, "-I", "-B", str(HARNESS), "run"],
                stdin=json.dumps(req).encode(),
                timeout=deadline - time.monotonic(),
                cancelled=cancelled,
                workdir=workdir,
                guard=True,
                cpu_sample=_cpu_sample,
            )
            result = parse_mlx(output, limit)
        else:
            raise AdapterError("unknown_engine", "Select a registered adapter.")
        check_model(model)
    effective.update(
        {
            "temperature": 0,
            "batch": 1,
            "concurrency": 1,
            "max_tokens": limit,
            "seed": seed,
            "prompt_cache": "cold",
            "model_cache": "cold",
            "process": "fresh",
            "system_file_cache": "uncontrolled",
            "chat_template": "engine chat" if kind == "mlxl3" else "raw text",
        }
    )
    result.update(
        {
            "schema_version": 1,
            "fixture": kind == "fixture",
            "effective_config": effective,
            "adapter": kind,
            "engine_commit": engine.get("commit"),
            "model_fingerprint": model.get("fingerprint"),
            "workload_digest": digest([prompt, limit, seed]),
            "runtime_digest": engine.get("runtime_digest"),
        }
    )
    return result
