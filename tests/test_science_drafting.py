"""Synthetic source fixtures for bounded draft generation and consent."""

import hashlib
import json
import subprocess

import pytest

from metallab import science
from metallab.science import connectors, drafting


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    repo = tmp_path / "checkout"
    path = repo / drafting.TARGET
    path.parent.mkdir(parents=True)
    # Minimal synthetic generator with the conditions recognized by the recipe.
    source = (
        "def example(y, logprobs, mx):\n"
        "    n = 0\n"
        "    with mx.stream():\n"
        "        while True:\n"
        "            yield y.item(), logprobs\n"
        "            if n % 256 == 0:\n"
        "                mx.clear_cache()\n"
        "            n += 1\n"
    )
    path.write_text(source)
    cmd = [
        "git",
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=test@example.test",
        "-c",
        "commit.gpgsign=false",
        "-c",
        "core.hooksPath=/dev/null",
    ]
    for args in (["init", "-q"], ["add", "."], ["commit", "-qm", "Synthetic allocator guard"]):
        subprocess.run([*cmd, *args], cwd=repo, check=True)
    managed = tmp_path / "workspace"
    snap = science.snapshot(repo, "HEAD", managed)
    data = source.encode()
    oid = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
    monkeypatch.setattr(drafting, "CALIBRATED_BLOB", oid)
    return (
        {"adapter": "mlx-lm", "run_id": "r1", "workload_id": "w1", "metrics": {"decode_tps": 30}},
        snap,
        managed,
    )


def test_offline_proposal_requires_supported_measured_path(fixture):
    scope, snap, managed = fixture
    assert science.source_proposal(snap, {**scope, "metrics": {}}) is None
    assert science.source_proposal(snap, {**scope, "adapter": "fixture"}) is None
    result = science.source_proposal(snap, scope)
    assert result["base"] == snap["commit"] and result["anchor"]["line_start"] == 6
    review = science.review_patch(snap, managed, result["patch"], result["allowed_paths"], "draft")
    assert review["execution"] == "review_only" and result["execution"] == "review_only"
    assert result["anchor"]["id"] in result["evidence_ids"]


def test_provider_drafts_only_exact_approved_scoped_effect(fixture, monkeypatch):
    scope, snap, _ = fixture
    draft = science.source_proposal(snap, scope)
    provider = {
        "endpoint": "http://127.0.0.1:8080",
        "model": "test",
        "enabled": True,
        "share_excerpt": True,
    }
    denied = {**provider, "share_excerpt": False}
    with pytest.raises(science.ScienceError, match="approve"):
        science.source_proposal(snap, scope, provider=denied)

    def response(patch):
        return json.dumps(
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps({"patch": patch, "evidence_id": draft["anchor"]["id"]})
                        }
                    }
                ]
            }
        )

    def fake(conn, method, path, body, cap):
        payload = json.loads(body)
        authorized = json.loads(payload["messages"][1]["content"])
        assert len(authorized["excerpt"].splitlines()) == 5
        assert scope["run_id"] not in str(authorized) and str(snap["path"]) not in str(authorized)
        return response(draft["patch"])

    monkeypatch.setattr(connectors, "_read", fake)
    result = science.source_proposal(snap, scope, provider=provider)
    assert result["signature"] == draft["signature"]
    monkeypatch.setattr(
        connectors, "_read", lambda *args: response(draft["patch"].replace("n > 0", "n > 500"))
    )
    with pytest.raises(science.ScienceError, match="scope"):
        science.source_proposal(snap, scope, provider=provider)
