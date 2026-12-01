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


def test_materialize_link_metadata_and_reject_lfs(checkout, tmp_path):
    link = checkout / "escape"
    link.symlink_to("../outside")
    local_git(checkout, "add", "escape")
    local_git(checkout, "commit", "-qm", "Fixture contains an out-of-tree link")
    (tmp_path / "outside").write_text("Private input")
    snap = science.snapshot(checkout, "HEAD", tmp_path / "lab")
    copy = Path(snap["path"]) / "escape"
    assert link.is_symlink() and not copy.is_symlink()
    assert copy.read_text() == "../outside"
    assert snap["inert_symlinks"] == 2
    reviewed = science.review_patch(snap, tmp_path / "lab", PATCH, ["core.py"], "inert-links")
    candidate = Path(reviewed["path"]) / "escape"
    assert not candidate.is_symlink() and candidate.read_text() == "../outside"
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


def test_cleanup_scopes_and_idempotency(checkout, tmp_path):
    lab = tmp_path / "lab"
    s = science.snapshot(checkout, "HEAD", lab)
    a = science.review_patch(s, lab, PATCH, ["core.py"], "first")
    b = science.review_patch(s, lab, PATCH, ["core.py"], "second")
    assert [r["status"] for r in science.inspect_recovery(lab)].count("registered candidate") == 2
    with pytest.raises(science.ScienceError, match="lease"):
        science.cleanup_worktree(s, lab, "first", active_job_ids=["first"], confirm=True)
    preview = science.cleanup_worktree(s, lab, "first", active_job_ids=[])
    assert preview["bytes"] and preview["status"] == "preview" and Path(a["path"]).exists()
    private = Path(a["path"]) / "my-note"
    private.write_text("outside reviewed inputs")
    with pytest.raises(science.ScienceError, match="beyond"):
        science.cleanup_worktree(s, lab, "first", active_job_ids=[], confirm=True)
    private.unlink()
    assert science.cleanup_worktree(s, lab, "first", active_job_ids=[], confirm=True)["status"] == "removed"
    assert (
        science.cleanup_worktree(s, lab, "first", active_job_ids=[], confirm=True)["status"]
        == "already absent"
    )
    assert Path(b["path"]).is_dir() and Path(s["path"]).is_dir() and (checkout / "core.py").is_file()
    assert all(x["job_id"] != "first" for x in science.inspect_recovery(lab) if "job_id" in x)


def test_cleanup_rejects_replaced_worktree(checkout, tmp_path):
    s = science.snapshot(checkout, "HEAD", tmp_path / "lab")
    a = science.review_patch(s, tmp_path / "lab", PATCH, ["core.py"], "first")
    candidate = Path(a["path"])
    candidate.rename(candidate.with_name("kept"))
    candidate.symlink_to(checkout)
    with pytest.raises(science.ScienceError, match="belongs"):
        science.cleanup_worktree(s, tmp_path / "lab", "first", active_job_ids=[], confirm=True)
    assert (checkout / "core.py").is_file()


def test_failed_snapshot_rolls_back(checkout, tmp_path):
    lab = tmp_path / "lab"
    with pytest.raises(science.ScienceError):
        science.snapshot(checkout, "unknown-revision", lab)
    assert science.inspect_recovery(lab) == []


def test_unused_source_cleanup_is_scoped_and_requires_a_preview(checkout, tmp_path):
    from metallab.science.snapshots import cleanup_unused_snapshot

    lab = tmp_path / "lab"
    saved = science.snapshot(checkout, "HEAD", lab)
    source_id = saved["id"]
    [copy] = science.inspect_recovery(lab, sizes=True)
    assert copy["commit"] == saved["commit"] and copy["allocated_bytes"] > 0
    with pytest.raises(ValueError, match="Registered source copies"):
        cleanup_unused_snapshot(lab, source_id, registered_ids={source_id}, confirm=True)
    with pytest.raises(ValueError, match="Preview the same source copy"):
        cleanup_unused_snapshot(lab, source_id, registered_ids=set(), confirm=True)
    preview = cleanup_unused_snapshot(lab, source_id, registered_ids=set())
    assert preview["allocated_bytes"] == copy["allocated_bytes"]
    result = cleanup_unused_snapshot(
        lab, source_id, registered_ids=set(), confirm=True, preview_key=preview["preview_key"]
    )
    assert result["status"] == "removed"
    assert science.inspect_recovery(lab) == [] and (checkout / "core.py").is_file()


def test_provider_content_cap():
    from metallab.science.http_transport import read_response

    class Reply:
        status = 200

        def getheader(self, key):
            return None

        def read(self, limit):
            return b"x" * limit

    class FakeConnection:
        closed = False

        def request(self, *args, **kwargs):
            pass

        def getresponse(self):
            return Reply()

        def close(self):
            self.closed = True

    conn = FakeConnection()
    with pytest.raises(ValueError, match="size"):
        read_response(conn, "GET", "/", None, 20)
    assert conn.closed


def test_activation_needs_runtime_marker_and_null_needs_exact_producer(checkout, tmp_path):
    src = checkout / "native/src"
    src.mkdir(parents=True)
    (src / "main.rs").write_text(
        "fn stats() {\n    mtp_blocks: mtp_session.as_ref().map(|s| s.blocks),\n}\n"
    )
    local_git(checkout, "add", "native/src/main.rs")
    local_git(checkout, "commit", "-qm", "Fixture bridge counter producer")
    s = science.snapshot(checkout, "HEAD", tmp_path / "lab")
    db = sqlite3.connect(":memory:")
    science.index_snapshot(db, s)
    raw = {
        "ready": {
            "bridge_protocol": 1,
            "runtime_commit": s["commit"][:9],
            "mtp_supported": True,
            "dflash_supported": True,
        },
        "stats": {"mtp_blocks": None, "dflash_blocks": None},
    }

    def items():
        return {
            x["mechanisms"][0]: x
            for x in science.runtime_inventory(
                db, s, run_id="run", workload_id="case", artifact_sha256="a" * 64, measurement={"raw": raw}
            )
        }

    assert items()["mtp"]["status"] == "implemented but inactive"
    assert items()["mtp"]["line_start"] == 2
    assert items()["dflash"]["activation"] == "unverified"
    raw["stats"]["dflash_blocks"] = 3
    assert items()["dflash"]["status"] == "active on this run"
    raw["ready"]["dflash_supported"] = False
    assert "conflicts" in items()["dflash"]["confidence"]
    del raw["stats"]["mtp_blocks"]
    assert items()["mtp"]["activation"] == "unverified"
    raw["ready"]["runtime_commit"] = "0000000"
    assert not items()


def test_worker_source_allowlist_and_staging_cancel(checkout, tmp_path):
    import time

    snap = science.snapshot(checkout, "HEAD", tmp_path / "managed")
    repo = Path(snap["repository"])
    stage = tmp_path / "staged"
    worker._stage_tree(repo, snap["tree"], stage, ["core.py"], time.monotonic() + 20, None)
    assert {p.name for p in stage.iterdir()} == {"core.py"}
    assert (stage / "core.py").stat().st_mode & 0o222 == 0
    with pytest.raises(science.ScienceError, match="private"):
        worker._stage_tree(
            repo, snap["tree"], tmp_path / "hidden", [".secrets"], time.monotonic() + 20, None
        )
    with pytest.raises(science.ScienceError, match="cancelled"):
        worker._stage_tree(
            repo, snap["tree"], tmp_path / "stopped", ["core.py"], time.monotonic() + 20, lambda: True
        )


def test_worker_profile_restricts_ancestors():
    from metallab.science.worker_broker import _profile

    profile = _profile(
        ["/System/Library", "/Library/MetalLabWorker/Models/control"], "/Volumes/MetalLabWorker/job/scratch"
    )
    assert '(subpath "/System")' not in profile
    assert '(literal "/System")' in profile
    assert "(allow file-read-metadata)" not in profile
    assert "(allow network" not in profile


def test_model_with_different_fingerprint_is_refused(tmp_path, monkeypatch):
    import time

    from metallab.adapters import runner

    monkeypatch.setattr(worker, "_protected", lambda path: None)
    monkeypatch.setattr(runner, "execute", lambda *args, **kwargs: b"b" * 64)
    with pytest.raises(science.ScienceError, match="differs"):
        worker._verify_model(tmp_path, "a" * 64, time.monotonic() + 10, None)
    monkeypatch.setattr(runner, "execute", lambda *args, **kwargs: b"a" * 64)
    worker._verify_model(tmp_path, "a" * 64, time.monotonic() + 10, None)
    (tmp_path / "ignored.py").write_text("# local executable content")
    with pytest.raises(science.ScienceError, match="regular registered data"):
        worker._verify_model(tmp_path, "a" * 64, time.monotonic() + 10, None)
