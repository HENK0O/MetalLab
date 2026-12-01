"""Import bounded paired measurements for a frozen investigation proposal."""

import hashlib
import json
from collections import Counter
from typing import Annotated, Literal

from pydantic import Field, JsonValue, model_validator

from .contracts import Input
from .science.compare import compare
from .science.result_summary import archived_hypothesis, report_selection
from .store import Problem, digest

HEX = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
REVISION = Annotated[str, Field(pattern=r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")]
TOKEN = Annotated[int, Field(ge=0, le=2**32 - 1)]
POSITIVE_METRIC = Annotated[float, Field(ge=1e-9, le=2**53)]
CASES = ("primary", "held-out")
SOURCE = "external_comparison"


class ComparisonContext(Input):
    investigation_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    baseline_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    report_sha256: HEX
    adapter: Literal["mlxl3", "mlx-lm"]
    engine_revision: REVISION
    baseline_runtime_digest: HEX
    model_fingerprint: HEX
    workload_digest: HEX
    held_out_digest: HEX
    baseline_settings_digest: HEX
    hardware_digest: HEX
    objective: Literal["decode_tps", "prefill_tps", "ttft_ms", "peak_memory_bytes"]
    proposal_signature: HEX


class Candidate(Input):
    name: str = Field(min_length=1, max_length=120)
    revision: REVISION
    runtime_digest: HEX
    configuration_change: str | None = Field(default=None, min_length=1, max_length=300)


class Conditions(Input):
    power: Literal["AC Power", "Battery Power"]
    model_state: Literal["fresh process", "resident"]
    protocol: str = Field(min_length=1, max_length=600)


class WorkloadCase(Input):
    prompt: str = Field(min_length=1, max_length=131072)
    seed: int = Field(ge=0, le=2147483647)
    max_tokens: int = Field(ge=1, le=4096)


class Workloads(Input):
    primary: WorkloadCase
    held_out: WorkloadCase


class MetricSamples(Input):
    ttft_ms: POSITIVE_METRIC
    peak_memory_bytes: int = Field(gt=0, le=2**53)
    decode_tps: POSITIVE_METRIC | None = None
    prefill_tps: POSITIVE_METRIC | None = None


class TokenEvidence(Input):
    token_ids: list[TOKEN] | None = Field(default=None, min_length=1, max_length=4096)
    mlxl3_token_hash: str | None = Field(default=None, pattern=r"^[0-9a-f]{16}$")
    generated_tokens: int = Field(ge=1, le=4096)
    stop_reason: Literal["length", "stop", "eos", "max_tokens", "limit"]
    fallback: bool = False

    @model_validator(mode="after")
    def evidence_shape(self):
        if (self.token_ids is None) == (self.mlxl3_token_hash is None):
            raise ValueError("Provide ordered token IDs or the engine-reported MLXL3 token hash.")
        if self.token_ids is not None and len(self.token_ids) != self.generated_tokens:
            raise ValueError("The generated token count must match the ordered token IDs.")
        return self


class Measurement(Input):
    run_id: str = Field(pattern=r"^[A-Za-z0-9_.:-]{1,100}$")
    artifact_sha256: HEX
    metrics: MetricSamples
    quality: TokenEvidence


class Pair(Input):
    case: Literal["primary", "held-out"]
    order: Literal["AB", "BA"]
    baseline: Measurement
    candidate: Measurement


class ComparisonInput(Input):
    version: Literal[1]
    context: ComparisonContext
    candidate: Candidate
    conditions: Conditions
    workloads: Workloads | None = None
    baseline_settings: dict[str, JsonValue] | None = Field(default=None, max_length=64)
    pairs: list[Pair] = Field(min_length=1, max_length=64)
    raw_samples: dict[HEX, Annotated[str, Field(min_length=2, max_length=131072)]] = Field(
        default_factory=dict, max_length=128
    )


def _scope(store, db, investigation):
    if investigation.get("status") not in {"completed", "stopped"} or not all(
        investigation.get(key) for key in ("run_id", "research_data_id")
    ):
        return None, "Finish a research investigation with a completed baseline."

    run = store.get(db, investigation["run_id"], "runs")
    artifact = store.get(db, investigation["research_data_id"], "artifacts")
    report = json.loads(store.artifact_bytes(artifact))
    summary = report.get("result_summary") or {}
    if not summary.get("hypothesis_signature"):
        return None, "A selected experiment with a recorded source target is required."
    proposal = archived_hypothesis(report)
    if proposal and report_selection(report).get("hypothesis_signature") != summary["hypothesis_signature"]:
        return (
            None,
            "The original proposal is outside the saved request. Reanalyze the saved measurement from the report to verify a new proposal.",
        )
    engine = store.get(db, run["engine_id"], "engines")
    model = store.get(db, run["model_id"], "models")
    work = store.get(db, run["workload_id"], "workloads")
    if run["status"] != "completed" or run.get("fixture") or not engine.get("snapshot"):
        return None, "Use a completed native baseline with a matching engine source checkout."

    captured = report.get("baseline") or {}
    if (
        captured.get("id") != run["id"]
        or (report.get("engine") or {}).get("commit") != engine.get("commit")
        or (report.get("model") or {}).get("fingerprint") != model.get("fingerprint")
    ):
        return None, "The report and its stored baseline no longer match."

    if (
        not all(work.get(key) for key in ("prompt", "held_out_prompt", "max_tokens"))
        or work["prompt"] == work["held_out_prompt"]
    ):
        return None, "Use a baseline with distinct saved primary and held-out prompts."

    def case(prompt):
        return {"prompt": prompt, "seed": work["seed"], "max_tokens": work["max_tokens"]}

    workloads = {"primary": case(work["prompt"]), "held_out": case(work["held_out_prompt"])}
    workload_digest = digest([work["prompt"], work["seed"], work["max_tokens"]])
    if (report.get("workload") or {}).get("digest") != workload_digest:
        return None, "The report and its saved workload no longer match."
    hardware = (run.get("manifest") or {}).get("hardware") or {}
    context = {
        "investigation_id": investigation["id"],
        "baseline_id": run["id"],
        "report_sha256": artifact["sha256"],
        "adapter": engine.get("kind"),
        "engine_revision": engine.get("commit"),
        "baseline_runtime_digest": engine.get("runtime_digest"),
        "model_fingerprint": model.get("fingerprint"),
        "workload_digest": workload_digest,
        "held_out_digest": digest([work["held_out_prompt"], work["seed"], work["max_tokens"]]),
        "baseline_settings_digest": digest(run.get("effective_config") or {}),
        "hardware_digest": digest(
            [hardware.get(key) for key in ("chip", "arch", "os_build", "memory_bytes")]
        ),
        "objective": report.get("objective"),
        "proposal_signature": summary["hypothesis_signature"],
    }
    try:
        ComparisonContext.model_validate(context)
    except ValueError:
        return None, "The saved report is missing a pinned runtime or proposal identity."
    return {
        "context": context,
        "workloads": workloads,
        "baseline_settings": run.get("effective_config") or {},
        "proposal": summary.get("headline"),
        "proposal_path": ((proposal or {}).get("target") or {}).get("path"),
    }, None


def status(store, db, rid):
    investigation = store.get(db, rid, "investigations")
    scope, reason = _scope(store, db, investigation)
    saved = store.items(db, "experiments", investigation_id=rid, source=SOURCE)
    return {
        "available": scope is not None,
        "reason": reason,
        "comparison": public(saved[0]) if saved else None,
    }


def public(result):
    return {key: value for key, value in result.items() if key != "pairs"}


def template(store, db, rid):
    scope, reason = _scope(store, db, store.get(db, rid, "investigations"))
    if scope is None:
        raise Problem("comparison_unavailable", reason, 409)
    return {
        "version": 1,
        "context": scope["context"],
        "workloads": scope["workloads"],
        "baseline_settings": scope["baseline_settings"],
        "candidate": {"name": scope["proposal"], "revision": "", "runtime_digest": ""},
        "conditions": {"power": "AC Power", "model_state": "fresh process", "protocol": ""},
        "pairs": [
            {
                "case": name,
                "order": "AB",
                **{
                    side: {
                        "run_id": "",
                        "artifact_sha256": "",
                        "metrics": {
                            "decode_tps": 0,
                            "prefill_tps": 0,
                            "ttft_ms": 0,
                            "peak_memory_bytes": 0,
                        },
                        "quality": {"token_ids": [], "generated_tokens": 0, "stop_reason": "max_tokens"},
                    }
                    for side in ("baseline", "candidate")
                },
            }
            for name in CASES
        ],
    }


def _scoring_pairs(document, scope):
    only_ids, seen_artifacts, rows = True, set(), []
    orders: Counter[tuple[str, str]] = Counter()
    context = scope["context"]
    for pair in document["pairs"]:
        case = pair["case"]
        orders[case, pair["order"]] += 1
        row = {**pair, "held_out": case == "held-out", "phase": "confirmation"}
        row["order"] = ["baseline", "candidate"] if pair["order"] == "AB" else ["candidate", "baseline"]
        case_key = "primary" if case == "primary" else "held_out"
        both_hashes = all(
            pair[side]["quality"].get("mlxl3_token_hash") for side in ("baseline", "candidate")
        )
        for side in ("baseline", "candidate"):
            source = pair[side]
            evidence = source["quality"]
            artifact = source["artifact_sha256"]
            if artifact in seen_artifacts:
                raise Problem(
                    "reused_sample", "Supply a distinct raw sample digest for every measured arm."
                )
            seen_artifacts.add(artifact)
            if evidence["generated_tokens"] > scope["workloads"][case_key]["max_tokens"]:
                raise Problem(
                    "token_budget", "A measured output exceeds the saved workload’s token budget."
                )
            if source["metrics"].get(context["objective"]) is None:
                raise Problem(
                    "objective_missing", "Supply the saved objective metric for every measured arm."
                )
            if hash_value := evidence.get("mlxl3_token_hash"):
                if context["adapter"] != "mlxl3" or not both_hashes:
                    raise Problem(
                        "token_evidence", "Use the same token evidence type for both measured arms."
                    )
                evidence = {**evidence, "ordered_token_digest": hash_value}
                only_ids = False
            row[side] = {**source, "quality": evidence}
        row["identity"] = digest([context, case, document["conditions"]])
        rows.append(row)
    for name in CASES:
        ab, ba = orders[name, "AB"], orders[name, "BA"]
        if ab + ba >= 8 and abs(ab - ba) > 1:
            raise Problem("order_imbalance", "Balance AB and BA measurement order within each case.")
    return rows, only_ids


def _validate_raw_samples(pairs, raw_samples):
    claims = {
        pair[side]["artifact_sha256"]: pair[side] for pair in pairs for side in ("baseline", "candidate")
    }
    if raw_samples.keys() - claims.keys():
        raise Problem(
            "unreferenced_capture", "Attach only capture digests referenced by the paired samples."
        )
    for sha, capture in raw_samples.items():
        try:
            data = capture.encode("utf-8")
            raw = json.loads(capture)
        except (ValueError, RecursionError):
            raise Problem("invalid_capture", f"Capture {sha} must contain a UTF-8 JSON object.") from None
        if hashlib.sha256(data).hexdigest() != sha:
            raise Problem("capture_digest", f"Capture {sha} does not match its SHA-256 digest.")
        expected = claims[sha]
        metrics = raw.get("metrics") if isinstance(raw, dict) else None
        quality = raw.get("quality") if isinstance(raw, dict) else None
        if not isinstance(metrics, dict) or not isinstance(quality, dict):
            raise Problem("invalid_capture", f"Capture {sha} must contain metrics and quality objects.")
        try:
            ids = quality.get("token_ids")
            observed = TokenEvidence(
                token_ids=ids,
                mlxl3_token_hash=quality.get("token_hash", quality.get("mlxl3_token_hash"))
                if ids is None
                else None,
                generated_tokens=quality["generated_tokens"],
                stop_reason=quality["stop_reason"],
                fallback=quality.get("fallback", False),
            )
        except (ValueError, KeyError):
            raise Problem("invalid_capture", f"Capture {sha} has invalid token evidence.") from None
        if observed.model_dump() != {
            key: expected["quality"].get(key) for key in TokenEvidence.model_fields
        }:
            raise Problem("capture_claim", f"Capture {sha} disagrees with the declared token evidence.")
        for key, value in expected["metrics"].items():
            if value is not None and (type(metrics.get(key)) not in (int, float) or metrics[key] != value):
                raise Problem("capture_claim", f"Capture {sha} disagrees with the declared {key}.")
    return {"hashes_reported": len(claims), "hashes_verified": len(raw_samples)}


def save(store, db, rid, document):
    scope, reason = _scope(store, db, store.get(db, rid, "investigations"))
    if scope is None:
        raise Problem("comparison_unavailable", reason, 409)
    context = scope["context"]
    if (
        document["context"] != context
        or document.get("workloads") not in (None, scope["workloads"])
        or (
            document.get("baseline_settings") is not None
            and digest(document["baseline_settings"]) != context["baseline_settings_digest"]
        )
    ):
        raise Problem(
            "comparison_scope", "Use the template from this exact report and saved workload.", 409
        )
    candidate = document["candidate"]
    if (
        candidate["revision"] == context["engine_revision"]
        and candidate["runtime_digest"] == context["baseline_runtime_digest"]
        and not (candidate.get("configuration_change") or "").strip()
    ):
        raise Problem("duplicate_candidate", "Identify the changed runtime or configuration separately.")

    raw = {
        key: value
        for key, value in document.items()
        if key not in {"workloads", "baseline_settings", "raw_samples"}
    }
    captures = document.get("raw_samples") or {}
    pairs, only_ids = _scoring_pairs(raw, scope)
    provenance = _validate_raw_samples(pairs, captures)
    content_id = digest([raw, sorted(captures)]) if captures else digest(raw)
    saved = store.items(
        db, "experiments", investigation_id=rid, source=SOURCE, comparison_digest=content_id
    )
    if saved:
        return saved[0]
    metric = context["objective"]
    plan = {
        "metric": metric,
        "direction": "lower" if metric in {"ttft_ms", "peak_memory_bytes"} else "higher",
        "required_cases": list(CASES),
        "held_out_cases": ["held-out"],
    }
    decision = compare(pairs, plan, allow_token_digests=True)
    result = store.add(
        db,
        "experiments",
        {
            "name": candidate["name"],
            "run_id": context["baseline_id"],
            "investigation_id": rid,
            "status": "completed",
            "fixture": False,
            "source": SOURCE,
            "comparison_digest": content_id,
            "candidate": candidate,
            "comparison_conditions": raw["conditions"],
            "token_evidence": "Ordered token IDs" if only_ids else "MLXL3 ordered-token hashes",
            "sample_provenance": provenance,
            "hypothesis": {"signature": context["proposal_signature"]},
            "plan": {**decision["plan"], "objective": metric},
            "decision": decision,
            "pairs": pairs,
        },
        {"baseline": context["baseline_id"], "investigation": rid},
    )
    artifact = store.artifact(db, raw, "external-comparison.json", result["id"])
    raw_artifact = (
        store.artifact(db, captures, "external-comparison-raw.json", result["id"]) if captures else None
    )
    store.event(db, result["id"], "completed", "Imported paired measurements and evaluated the comparison.")
    return store.update(
        db,
        result["id"],
        artifact_ids=[artifact["id"]],
        **({"raw_artifact_id": raw_artifact["id"]} if raw_artifact else {}),
    )
