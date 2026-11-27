"""Allowlist-based portable report projection, shared by UI and CLI."""

import hashlib
import io
import json
import zipfile

from .store import Problem, digest

METRICS = ("load_ms", "ttft_ms", "prefill_tps", "decode_tps", "peak_memory_bytes", "total_ms")
UNITS = {
    "load_ms": "ms",
    "ttft_ms": "ms",
    "total_ms": "ms",
    "prefill_tps": "tokens/s",
    "decode_tps": "tokens/s",
    "peak_memory_bytes": "bytes",
}


def select(value, keys):
    return {k: value[k] for k in keys if k in value}


def measurements(value):
    return {
        k: v if isinstance(v, (float, int)) and not isinstance(v, bool) else None
        for k, v in ((key, value.get(key)) for key in METRICS)
    }


def sample(row):
    return {
        **select(row, ("case", "side", "artifact_sha256", "identity", "run_id")),
        "metrics": measurements(row["metrics"]),
    }


def quality(value):
    return {
        "generated_tokens": value.get("generated_tokens"),
        "token_id_digest": digest(value["token_ids"]) if value.get("token_ids") is not None else None,
        "stop_reason": value.get("stop_reason")
        if value.get("stop_reason") in ("length", "stop", "eos", "max_tokens", "limit")
        else "unavailable",
    }


def experiment(item):
    pairs = []
    for p in item.get("pairs", []):
        pairs.append(
            {
                **select(p, ("case", "phase", "order", "valid", "held_out")),
                **{s: sample(p[s]) for s in ("baseline", "candidate") if s in p},
            }
        )
    return {
        **select(
            item,
            (
                "id",
                "run_id",
                "session_id",
                "created_at",
                "status",
                "delta",
                "plan",
                "screening",
                "decision",
            ),
        ),
        "pairs": pairs,
        "source_patch_digest": digest(item["patch"]) if item.get("patch") else None,
    }


def bundle(store, rid):
    with store.connection() as db:
        row = db.execute("SELECT kind FROM record WHERE id=?", (rid,)).fetchone()
        if not row or row[0] not in ("runs", "sessions", "experiments"):
            raise Problem("report_unavailable", "Choose a run, experiment or session.", 404)
        kind = row[0]
        item = store.get(db, rid)
        run = item if kind == "runs" else store.get(db, item["run_id"])
        eng = store.get(db, run["engine_id"])
        model = store.get(db, run["model_id"])
        work = store.get(db, run["workload_id"])
        attempts = (
            [item]
            if kind == "experiments"
            else (store.items(db, "experiments", session_id=rid) if kind == "sessions" else [])
        )
        ids = [run["id"], rid] + [e["id"] for e in attempts]
        artifacts = [
            select(a, ("owner_id", "name", "sha256", "size"))
            for a in store.items(db, "artifacts")
            if a.get("owner_id") in ids
        ]
        jobs = [
            select(
                j,
                (
                    "id",
                    "attempt_id",
                    "target_id",
                    "kind",
                    "status",
                    "elapsed_seconds",
                    "started_at",
                    "finished_at",
                ),
            )
            for j in store.items(db, "jobs")
            if j["target_id"] in ids
        ]
        evidence = []
        if eng.get("coverage") and eng.get("snapshot"):
            from .science import search

            evidence = [
                select(e, ("id", "commit", "blob", "line_start", "line_end", "confidence"))
                for e in search(db, "prefill", eng["snapshot"]["id"], 8)
            ]
    hardware = run.get("manifest", {}).get("hardware", {})
    report = {
        "schema": "metallab.report.v1",
        "report_id": rid,
        "kind": kind,
        "fixture": run["fixture"],
        "units": UNITS,
        "baseline": {
            **select(run, ("id", "status", "created_at")),
            "metrics": measurements(run.get("metrics", {})),
            "quality": quality(run.get("quality", {})),
            "samples": [sample(s) for s in run.get("samples", [])],
            "effective_config": select(
                run.get("effective_config", {}), ("prefill_step_size", "max_tokens", "seed", "batch_size")
            ),
        },
        "engine": select(
            eng, ("adapter", "commit", "tree", "runtime_digest", "dependency_digest", "adapter_version")
        ),
        "model": select(
            model, ("kind", "fingerprint", "tokenizer_digest", "quantization", "architecture", "verified")
        ),
        "hardware": select(hardware, ("system", "arch", "os_version", "os_build", "chip", "memory_bytes")),
        "workload": {
            **select(work, ("max_tokens", "seed")),
            "prompt_sha256": hashlib.sha256(work["prompt"].encode()).hexdigest(),
            "held_out_sha256": hashlib.sha256(work["held_out_prompt"].encode()).hexdigest(),
        },
        "protocol": select(run.get("manifest", {}), ("condition", "clock", "quality", "protocol")),
        "experiments": [experiment(e) for e in attempts],
        "attempts": jobs,
        "raw_references": artifacts,
        "source_references": evidence,
        "limitations": [
            "Shareable export omits raw files, prompts, local paths and private source. Recover inputs locally and compare their hashes before replay.",
            "A phase throughput measurement alone cannot establish GPU utilization or a dispatch bottleneck.",
        ],
        "replay": [
            "metallab --workspace WORKSPACE serve",
            "metallab engine add --adapter ADAPTER --path CHECKOUT --revision COMMIT --executable RUNTIME",
            "metallab model add --path LOCAL_MODEL",
            "metallab workload add --name Replay --prompt-file PROMPT_FILE --held-out-file HELD_OUT_FILE --max-tokens MAX_TOKENS --seed SEED",
            "metallab baseline run --engine ENGINE_ID --model MODEL_ID --workload WORKLOAD_ID",
        ],
    }
    if kind == "sessions":
        report["session"] = select(
            item,
            (
                "id",
                "status",
                "objective",
                "reason",
                "max_candidates",
                "wall_seconds",
                "attempts",
                "failures",
                "skipped",
                "consumed_bytes",
                "public_calls",
                "provider_calls",
            ),
        )
    return report


def markdown(data):
    lines = [
        "# MetalLab investigation",
        "",
        f"Report `{data['report_id']}` · {'synthetic fixture' if data['fixture'] else 'local engine measurement'}",
        "",
        f"Baseline `{data['baseline']['id']}` · {data['baseline']['status']}",
        "",
        "| Metric | Value | Unit |",
        "| --- | ---: | --- |",
    ]
    for key, value in data["baseline"]["metrics"].items():
        lines.append(f"| {key} | {value if value is not None else 'Unavailable'} | {UNITS[key]} |")
    for exp in data["experiments"]:
        dec = exp.get("decision") or {}
        lines += [
            "",
            f"## Experiment {exp['id']}",
            "",
            f"**{dec.get('verdict', exp['status'])}**",
            *["- " + r for r in dec.get("reasons", [])],
        ]
    if "session" in data:
        s = data["session"]
        lines += [
            "",
            "## Research outcome",
            "",
            str(s.get("reason") or s["status"]),
            f"Attempts used: {s['attempts']} of {s['max_candidates']}.",
        ]
    lines += [
        "",
        "## Scope",
        "",
        "Engine revision: `" + str(data["engine"].get("commit")) + "`",
        "",
        *data["limitations"],
        "",
        "## Replay",
        "",
        "```sh",
        *data["replay"],
        "```",
        "",
    ]
    return "\n".join(lines)


def archive(report):
    files = {"report.json": json.dumps(report, indent=2).encode(), "report.md": markdown(report).encode()}
    sums = "".join(hashlib.sha256(v).hexdigest() + "  " + k + "\n" for k, v in files.items())
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name, body in files.items():
            z.writestr(name, body)
        z.writestr("SHA256SUMS", sums)
    return out.getvalue()
