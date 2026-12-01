"""Compare matching baselines and qualify how public evidence can be used locally."""

import math
import re
from statistics import median

from ..store import digest

OPERATION_TERMS = {
    "dispatch or evaluation": r"\b(?:lazy evaluation|async[_ ]eval|eval(?=\s*\()|command buffer|kernel launch|dispatch)\b",
    "host wait or scalar read": r"\b(?:synchroni[sz]ation|host wait|blocked on|scalar read|command buffer)\b",
    "buffer allocation or copy": r"\b(?:allocat\w*|copied bytes|memory cop(?:y|ies)|materiali[sz]\w*|scratch|buffer reuse)\b",
    "state mutation": r"\b(?:rollback|recurrent state|cache growth|state update|checkpoint)\b",
    "verification call": r"\b(?:verifier|verification|acceptance|accepted tokens)\b",
}
OBJECTIVE_DIMENSIONS = {
    "decode_tps": {"throughput", "acceptance"},
    "prefill_tps": {"throughput", "context length"},
    "ttft_ms": {"token latency", "context length"},
    "peak_memory_bytes": {"memory", "context length", "precision"},
}


def _token_identity(quality, adapter):
    tokens = quality.get("token_ids")
    count = quality.get("generated_tokens")
    if (
        isinstance(tokens, list)
        and tokens
        and all(type(token) is int and token >= 0 for token in tokens)
        and (count is None or (type(count) is int and count == len(tokens)))
    ):
        return ["ids", tokens]
    token_hash = quality.get("token_hash")
    if (
        adapter == "mlxl3"
        and isinstance(token_hash, str)
        and re.fullmatch(r"[0-9a-f]{16}", token_hash)
        and type(count) is int
        and count > 0
    ):
        return ["mlxl3 token hash", token_hash, count]
    return None


def baseline_identity(run):
    """Fingerprint the measured engine, hardware, workload, settings and output."""
    if run.get("status") != "completed":
        return None
    manifest = run.get("manifest") or {}
    engine, model, hardware, workload = (
        manifest.get(key) or {} for key in ("engine", "model", "hardware", "workload")
    )
    config = run.get("effective_config") or {}
    quality = run.get("quality") or {}
    tokens = _token_identity(quality, engine.get("kind"))
    stopping = quality.get("stop_reason") or quality.get("finish_reason")
    if not (
        engine.get("commit")
        and engine.get("runtime_digest")
        and model.get("fingerprint")
        and all(hardware.get(key) for key in ("chip", "arch", "os_build"))
        and all(key in workload for key in ("prompt", "seed", "max_tokens"))
        and all(manifest.get(key) for key in ("protocol", "clock", "condition"))
        and config
        and tokens
        and isinstance(stopping, str)
        and stopping
        and not quality.get("fallback")
        and not quality.get("unexpected_fallback")
        and quality.get("parity") is not False
    ):
        return None
    return digest(
        [
            [engine.get(key) for key in ("kind", "commit", "tree", "runtime_digest", "dependency_digest")],
            model["fingerprint"],
            [
                hardware.get(key)
                for key in (
                    "chip",
                    "arch",
                    "os_build",
                    "memory_bytes",
                    "power_source",
                    "thermal_state",
                    "memory_pressure",
                )
            ],
            [workload[key] for key in ("prompt", "seed", "max_tokens")],
            [manifest[key] for key in ("protocol", "clock", "condition")],
            config,
            tokens,
            stopping,
        ]
    )


def repeatability(run, prior_runs, objective):
    """Use independent, matching baselines to describe observed spread for one metric."""
    identity = baseline_identity(run)
    if not identity:
        return None
    seen_runs = set()
    seen_artifacts = set()
    values = []
    for candidate in (run, *prior_runs[:29]):
        rid = candidate.get("id")
        samples = candidate.get("samples") or []
        artifact = samples[0].get("artifact_sha256") if len(samples) == 1 else None
        value = (candidate.get("metrics") or {}).get(objective)
        if (
            not rid
            or rid in seen_runs
            or not artifact
            or artifact in seen_artifacts
            or not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            or value <= 0
            or (candidate is not run and baseline_identity(candidate) != identity)
        ):
            if candidate is run:
                return None
            continue
        values.append({"run_id": rid, "artifact_sha256": artifact, "value": value})
        seen_runs.add(rid)
        seen_artifacts.add(artifact)
    if len(values) < 2:
        return None
    observed = [entry["value"] for entry in values]
    return {
        "metric": objective,
        "runs": values,
        "minimum": min(observed),
        "median": median(observed),
        "maximum": max(observed),
        "scope": "Matched runtime, model, device, workload, effective settings, and token IDs or the engine-reported token hash. File caches and host load may vary.",
        "interpretation": "The range describes prior baseline variation. A fresh paired comparison is required to establish an effect.",
    }


def _literature_match(source, candidate, objective):
    transport = source.get("transfer") or {}
    hardware = transport.get("hardware_mentioned") or []
    dimensions = transport.get("comparison_dimensions") or []
    publisher = source.get("publisher") or ""
    upstream = publisher.lower().startswith("ml-explore/") or publisher.lower() == "henk0o/mlxl3"
    apple = "Apple Silicon / Metal" in hardware
    other_accelerator = not apple and any(device in hardware for device in ("NVIDIA GPU", "AMD GPU"))
    operation = (candidate.get("research_design") or {}).get("operation")
    pattern = OPERATION_TERMS.get(operation) if isinstance(operation, str) else None
    text = f"{source.get('title') or ''} {source.get('summary') or ''}"
    same_operation = bool(pattern and re.search(pattern, text, re.IGNORECASE))
    relevant_dimensions = sorted(set(dimensions) & OBJECTIVE_DIMENSIONS.get(objective, set()))
    different_quality = candidate.get("mechanism") == "speculation" and re.search(
        r"\b(?:relaxed|lossy|approximate) (?:speculative|verification|acceptance)",
        source.get("title") or "",
        re.IGNORECASE,
    )
    if different_quality:
        role = "Different acceptance rule"
        note = "The title describes a relaxed or approximate method. Compare under MetalLab's exact output controls before transferring it."
        score = 0
    elif same_operation and (upstream or apple) and not other_accelerator:
        role = "Platform reference"
        note = "Describes this operation for the Apple or upstream MLX platform. Measure its cost in the pinned engine before editing."
        score = 3
    elif same_operation:
        role = "Transfer lead"
        note = (
            "Describes a similar operation on a different accelerator. Reproduce the workload and quality check on Apple Silicon."
            if other_accelerator
            else "Describes a similar operation. Establish hardware and workload comparability before adapting it."
        )
        score = 2
    else:
        role = "Background"
        note = "Provides context for this mechanism. Verify the selected operation independently in the local engine."
        score = 1
    return {
        "source_id": source["id"],
        "title": source.get("title"),
        "section": source.get("section"),
        "local_target_id": (candidate.get("target") or {}).get("id"),
        "applicability": source.get("applicability"),
        "role": role,
        "note": note,
        "hardware_mentioned": hardware,
        "comparison_dimensions": relevant_dimensions,
    }, (score, int(bool(relevant_dimensions)), int(upstream or apple))


def review_literature(analysis, sources, objective):
    """Select useful references by exact operation and transfer constraints after retrieval."""
    public = [source for source in sources if source.get("id") and source.get("mechanism")]
    hypotheses = []
    for candidate in analysis.get("hypotheses", []):
        found = [
            _literature_match(source, candidate, objective)
            for source in public
            if candidate.get("mechanism") in (source.get("mechanisms") or [source["mechanism"]])
        ]
        found.sort(key=lambda result: result[1], reverse=True)
        comparisons = [match for match, _ in found[:4]]
        hypotheses.append(
            {
                **candidate,
                "source_ids": [match["source_id"] for match in comparisons],
                "literature_comparison": comparisons,
            }
        )
    return {**analysis, "hypotheses": hypotheses, "public_sources": public}
