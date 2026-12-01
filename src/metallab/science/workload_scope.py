"""Eligibility and runtime evidence for a request-scoped source proposal."""

import re

# These MLXL3 modules implement image encoding. Inkling's prepare_images
# returns before encoder work on empty images, and the bridge returns before
# LFM3's prepare_images call. Checkpoint discovery can still check for weights
# during loading, which is outside the prefill and decode analysis.
IMAGE_ENCODERS = ("native/src/inkling2_vision.rs", "native/src/lfm3_vision.rs")


def excluded_source_paths(adapter, input_kind):
    return IMAGE_ENCODERS if (adapter, input_kind) == ("mlxl3", "text") else ()


def report_input_kind(report):
    workload = report.get("workload") or {}
    if "input_kind" in workload:
        return workload["input_kind"]
    # Older MetalLab reports only persisted the digest and budget of their
    # text WorkloadInput. Native benchmark requests never accepted attachments.
    if report.get("version") == 1 and workload.get("digest"):
        return "text"
    return None


def speculative_observations(target, observations):
    """Keep counters for the verifier named by this source path or symbol."""
    location = f"{target.get('path') or ''} {target.get('symbol') or ''}".lower()
    dflash = re.search(r"(?<![a-z0-9])dflash2?(?![a-z0-9])", location)
    mtp = re.search(r"(?<![a-z0-9])mtp(?![a-z0-9])", location)
    if bool(mtp) == bool(dflash):
        return observations
    technique = "mtp" if mtp else "dflash"
    return [row for row in observations if re.search(rf"\.{technique}_", str(row.get("source_field")))]


def execution_evidence(target, mechanism, observations):
    if mechanism != "speculation":
        return "unverified"
    selected = speculative_observations(target, observations)
    for row in selected:
        if row.get("status") != "observed":
            continue
        field, value = row.get("source_field"), row.get("value")
        if field in {"stats.mtp_acceptance", "stats.dflash_acceptance"} and isinstance(value, dict):
            value = value.get("blocks")
        elif field not in {"stats.mtp_blocks", "stats.dflash_blocks"}:
            continue
        if type(value) is int and value > 0:
            return "mechanism observed"
    states = {row.get("status") for row in selected}
    if "inactive" in states and "active" not in states:
        return "outside measured path"
    return "unverified"


def hypothesis_order(row):
    return (
        row.get("execution_evidence") == "mechanism observed",
        row["rank_score"],
    )
