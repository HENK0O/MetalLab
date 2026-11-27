"""Revision-pinned evidence, experiment planning, and validation."""

from .compare import compare, paired_order
from .connectors import local_suggestion, public_note
from .evidence import index_snapshot, init_evidence, search
from .planner import propose
from .snapshots import ScienceError, review_patch, snapshot, validate_patch
from .worker import run_worker_pair, verify_worker, worker_capability

__all__ = [
    "ScienceError",
    "compare",
    "index_snapshot",
    "init_evidence",
    "local_suggestion",
    "paired_order",
    "propose",
    "public_note",
    "review_patch",
    "run_worker_pair",
    "search",
    "snapshot",
    "validate_patch",
    "verify_worker",
    "worker_capability",
]
