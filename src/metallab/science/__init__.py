"""Revision-pinned evidence, experiment planning, and validation."""

from .compare import compare, paired_order
from .connectors import local_suggestion, public_note
from .drafting import source_proposal
from .evidence import index_snapshot, init_evidence, runtime_inventory, search
from .planner import propose
from .snapshots import (
    ScienceError,
    cleanup_worktree,
    inspect_recovery,
    review_patch,
    snapshot,
    validate_patch,
)
from .worker import run_worker_pair, verify_worker, worker_capability

__all__ = [
    "ScienceError",
    "cleanup_worktree",
    "compare",
    "index_snapshot",
    "init_evidence",
    "inspect_recovery",
    "local_suggestion",
    "paired_order",
    "propose",
    "public_note",
    "review_patch",
    "run_worker_pair",
    "runtime_inventory",
    "search",
    "snapshot",
    "source_proposal",
    "validate_patch",
    "verify_worker",
    "worker_capability",
]
