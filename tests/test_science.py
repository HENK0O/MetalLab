"""Known controls for the revision evidence and paired-decision contract."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
from pathlib import Path

import pytest

from metallab import science
from metallab.science import connectors, worker


def local_git(root, *args):
    result = subprocess.run(
        [
            "git",
            "-c",
            "user.email=fixture@example.test",
            "-c",
            "user.name=Fixture",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.hooksPath=/dev/null",
            *args,
        ],
        cwd=root,
        capture_output=True,
        check=True,
    )
    return result.stdout.decode().strip()


@pytest.fixture
def checkout(tmp_path):
    root = tmp_path / "engine"
    root.mkdir()
    local_git(root, "init", "--quiet")
    (root / "core.py").write_text("def prefill_step_size():\n    return 64\n")
    (root / "opti.md").write_text(
        "# Prefill\nRejected prefilling all layers together after measured slowdown.\n"
    )
    (root / "conditional.rs").write_text("fn dispatch() {\n    if can_fuse { prefill(); }\n}\n")
    (root / ".secrets").write_text("FOREVER_PRIVATE")
    (root / "symlink.py").symlink_to("core.py")
    local_git(root, "add", ".")
    local_git(root, "commit", "--quiet", "-m", "Record the prefill experiment")
    return root


def test_snapshot_excludes_dirty_and_preserves_index(checkout, tmp_path):
    head = local_git(checkout, "rev-parse", "HEAD")
    (checkout / "core.py").write_text("dirty\n")
    local_git(checkout, "add", "core.py")
    (checkout / "untracked.py").write_text("an untracked edit")
    original_index = (checkout / ".git/index").read_bytes()
    refs = local_git(checkout, "show-ref")
    snap = science.snapshot(checkout, head, tmp_path / "lab")
    assert snap["commit"] == head and snap["dirty"] is True
    baseline = Path(snap["path"])
    assert "return 64" in (baseline / "core.py").read_text()
    assert not (baseline / "untracked.py").exists()
    assert (checkout / ".git/index").read_bytes() == original_index
    assert local_git(checkout, "show-ref") == refs
    assert not (Path(snap["repository"]) / "objects/info/alternates").exists()
    assert all(obj.stat().st_nlink == 1 for obj in Path(snap["repository"]).glob("objects/pack/*.pack"))


def test_filters_hooks_not_executed(checkout, tmp_path):
    (checkout / ".gitattributes").write_text("core.py filter=fixture\n")
    local_git(checkout, "add", ".gitattributes")
    local_git(checkout, "commit", "-qm", "Add fixture attribute")
    marker = tmp_path / "hook-ran"
    local_git(checkout, "config", "filter.fixture.clean", f"touch '{marker}'; cat")
    local_git(checkout, "config", "filter.fixture.smudge", f"touch '{marker}'; cat")
    snap = science.snapshot(checkout, "HEAD", tmp_path / "lab")
    assert snap["dirty"] is False
    assert not marker.exists()


def test_reject_escape_link_and_lfs(checkout, tmp_path):
    link = checkout / "escape"
    link.symlink_to("../outside")
    local_git(checkout, "add", "escape")
    local_git(checkout, "commit", "-qm", "Fixture contains an out-of-tree link")
    with pytest.raises(science.ScienceError, match="symbolic link"):
        science.snapshot(checkout, "HEAD", tmp_path / "lab")
    link.unlink()
    (checkout / "pointer").write_text(
        "version https://git-lfs.github.com/spec/v1\noid sha256:" + "0" * 64 + "\nsize 123\n"
    )
    local_git(checkout, "add", "-A")
    local_git(checkout, "commit", "-qm", "Fixture contains a pointer")
    with pytest.raises(science.ScienceError, match="LFS"):
        science.snapshot(checkout, "HEAD", tmp_path / "lab")


def test_search_separates_history_implementation_and_activation(checkout, tmp_path):
    db = sqlite3.connect(":memory:")
    s = science.snapshot(checkout, "HEAD", tmp_path / "lab")
    report = science.index_snapshot(db, s)
    assert report == science.index_snapshot(db, s)
    assert report["skipped_files"] >= 2
    hits = science.search(db, 'preFill OR "garbage', s["id"], limit=100)
    journal = next(h for h in hits if h["kind"] == "journal")
    assert journal["status"] == "historically rejected"
    conditional = next(h for h in hits if h["path"] == "conditional.rs")
    assert (
        conditional["activation"] == "unverified" and conditional["status"] == "partial or model-specific"
    )
    blob = local_git(checkout, "rev-parse", s["commit"] + ":conditional.rs")
    assert conditional["blob"] == blob and conditional["line_start"] == 1
    assert science.search(db, "FOREVER_PRIVATE", s["id"]) == []
    assert science.search(db, "nomatch", s["id"]) == []
    (checkout / "core.py").write_text("def replacement():\n    return 2\n")
    local_git(checkout, "commit", "-qam", "New implementation")
    newer = science.snapshot(checkout, "HEAD", tmp_path / "lab")
    science.index_snapshot(db, newer)
    assert not science.search(db, "replacement", s["id"])
    assert science.search(db, "replacement", newer["id"])[0]["commit"] == newer["commit"]
    assert science.search(db, "prefill", s["id"])[0]["snapshot_id"] == s["id"]


PATCH = """diff --git a/core.py b/core.py
--- a/core.py
+++ b/core.py
@@ -1,2 +1,2 @@
 def prefill_step_size():
-    return 64
+    return 128
"""


def test_review_patch_is_detached_and_exportable(checkout, tmp_path):
    lab = tmp_path / "lab"
    snap = science.snapshot(checkout, "HEAD", lab)
    review = science.review_patch(snap, lab, PATCH, ["core.py"], "exp_1")
    assert review["base"] == snap["commit"]
    assert review["sha256"] == hashlib.sha256(review["patch"].encode()).hexdigest()
    assert (Path(review["path"]) / "core.py").read_text().endswith("128\n")
    assert (Path(snap["path"]) / "core.py").read_text() == (checkout / "core.py").read_text()
    assert local_git(checkout, "status", "--porcelain") == ""
    with pytest.raises(science.ScienceError):
        science.review_patch(snap, lab, PATCH.replace("core.py", "symlink.py"), ["symlink.py"], "exp_2")


@pytest.mark.parametrize(
    "target",
    [
        "../engine.py",
        "foo/../engine.py",
        ".git/hook.py",
        "tests/case.py",
        "build.rs",
        "setup.py",
        "Cargo.lock",
        "/abs.py",
    ],
)
def test_diff_boundaries(target):
    with pytest.raises(science.ScienceError):
        science.validate_patch(PATCH.replace("core.py", target), [target])


def measurements(control=100, candidate=115, n=8, case="primary", held=False):
    pairs = []
    for i in range(n):
        baseline = {
            "metrics": {"decode_tps": control, "ttft_ms": 20, "peak_memory_bytes": 2048},
            "quality": {"token_ids": [1, 7], "stop_reason": "length", "generated_tokens": 2},
            "identity": "pinned",
            "run_id": f"{case}:b{i}",
        }
        changed = {
            **baseline,
            "metrics": {**baseline["metrics"], "decode_tps": candidate},
            "run_id": f"{case}:c{i}",
        }
        pairs.append({"case": case, "held_out": held, "baseline": baseline, "candidate": changed})
    return pairs


def test_paired_confirmation_needs_held_out_provenance_and_quality():
    blocks = measurements()
    assert science.compare(blocks)["verdict"] == "incomplete"
    blocks += measurements(case="other", held=True)
    result = science.compare(blocks)
    assert result["verdict"] == "validated improvement"
    assert result["cases"][0]["objective"]["interval_pct"] == [15.0, 15.0]
    blocks[0]["candidate"]["quality"] = {"token_ids": [1, 8], "stop_reason": "length"}
    assert science.compare(blocks)["verdict"] == "validation failed"
    blocks[0]["candidate"]["quality"] = {"token_ids": None, "stop_reason": "length"}
    assert science.compare(blocks)["verdict"] == "incomplete"
    blocks[1]["candidate"]["identity"] = "changed hardware"
    assert science.compare(blocks)["verdict"] == "incomparable"


def test_guard_and_weak_or_partial_evidence():
    pairs = measurements(case="held-out", held=True)
    for p in pairs:
        p["candidate"]["metrics"]["peak_memory_bytes"] *= 1.09
    assert science.compare(pairs)["verdict"] == "trade-off"
    assert science.compare(measurements(candidate=90, held=True))["verdict"] == "regression"
    noisy = measurements(held=True)
    for p in noisy[:4]:
        p["candidate"]["metrics"]["decode_tps"] = 89
    assert science.compare(noisy)["verdict"] == "inconclusive"
    flat = measurements(candidate=102, held=True)
    assert science.compare(flat)["verdict"] == "equivalent within tested bounds"
    flat[0]["valid"] = False
    flat[0]["reason"] = "swap observed"
    assert science.compare(flat)["cases"][0]["invalid_pairs"] == [{"index": 0, "reason": "swap observed"}]
    flat[1]["candidate"]["metrics"]["ttft_ms"] = float("nan")
    assert science.compare(flat)["verdict"] == "incomplete"
    with pytest.raises(science.ScienceError):
        science.compare(flat, {"min_pairs": 1})


def test_direction_screening_and_balanced_order():
    examples = measurements(n=2)
    for pair in examples:
        pair["candidate"]["metrics"]["ttft_ms"] = 18
    result = science.compare(examples, {"metric": "ttft_ms", "direction": "lower"}, "screening")
    assert result["verdict"] == "promising"
    assert result["cases"][0]["objective"]["absolute_change"] == -2
    order = science.paired_order(8)
    assert order.count(("baseline", "candidate")) == order.count(("candidate", "baseline")) == 4
    assert order == science.paired_order(8)


def test_prior_memory_and_suppressed_defaults():
    scope = {"run_id": "r1", "hardware_id": "h1", "effective_config": {"prefill_step_size": 2048}}
    suggestions = science.propose("mlx-lm", scope, evidence=[{"id": "abc", "symbol": "prefill_step_size"}])
    chosen = suggestions[0]
    assert chosen["eligible"] and chosen["evidence_ids"] == ["abc"]
    assert not next(c for c in suggestions if c["delta"] == {"prefill_step_size": 2048})["eligible"]
    next_batch = science.propose("mlx-lm", scope, [{**chosen, "id": "exp", "verdict": "regression"}])
    duplicate = next(c for c in next_batch if c["signature"] == chosen["signature"])
    assert not duplicate["eligible"] and duplicate["prior_attempt"] == "exp"
    changed = science.propose("mlx-lm", {**scope, "hardware_id": "h2"}, [chosen])
    assert any(c["delta"] == chosen["delta"] and c["eligible"] for c in changed)
    assert science.propose("mlxl3", scope) == []


def test_connectors_default_off_and_reject_unknown_destinations(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Unexpected network call")

    monkeypatch.setattr(connectors, "_read", unexpected)
    with pytest.raises(science.ScienceError):
        science.public_note("https://arxiv.org/abs/2401.12345v1")
    for url in (
        "https://localhost/private",
        "https://arxiv.org/abs/2401.12345v1?q=private",
        "https://user@arxiv.org/abs/2401.12345v1",
    ):
        with pytest.raises(science.ScienceError):
            science.public_note(url, enabled=True)
    with pytest.raises(science.ScienceError):
        science.local_suggestion(
            "http://example.org:80",
            "m",
            adapter="fixture",
            metric="decode_tps",
            allowed=[512],
            evidence_ids=["a" * 32],
            enabled=True,
        )


def test_provider_accepts_only_typed_bounded_recipes(monkeypatch):
    key = "a" * 32

    def response(delta):
        return json.dumps({"choices": [{"message": {"content": json.dumps(delta)}}]})

    params = {
        "adapter": "fixture",
        "metric": "decode_tps",
        "allowed": [512],
        "evidence_ids": [key],
        "enabled": True,
    }

    def model_reply(conn, method, path, body, cap):
        assert path == "/v1/chat/completions" and method == "POST" and cap == 16384
        assert json.loads(body)["max_tokens"] == 128
        return response({"prefill_step_size": 512, "evidence_id": key})

    monkeypatch.setattr(connectors, "_read", model_reply)
    assert science.local_suggestion("http://127.0.0.1:8080/v1", "local", **params)["delta"] == {
        "prefill_step_size": 512
    }
    monkeypatch.setattr(
        connectors,
        "_read",
        lambda *args: response({"prefill_step_size": 512, "evidence_id": key, "program": "invalid"}),
    )
    with pytest.raises(science.ScienceError):
        science.local_suggestion("http://127.0.0.1:8080", "local", **params)


def test_enrollment_requires_real_controls(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "POLICY", tmp_path / "missing")
    monkeypatch.setenv("METALLAB_WORKER_VERIFIED", "1")
    assert not science.worker_capability()["available"]
    with pytest.raises(science.ScienceError):
        science.verify_worker()
    with pytest.raises(science.ScienceError):
        science.run_worker_pair(
            {}, {}, tmp_path, approved_digest="abc", contract="native", model="fixture", manifest={}
        )
