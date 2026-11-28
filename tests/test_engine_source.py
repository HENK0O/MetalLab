from fastapi.testclient import TestClient

from metallab import discovery
from metallab.adapters.identity import stamp
from metallab.api import make_app
from metallab.engine_source import choose_engine_source


def local_executable(path):
    path.write_bytes(b"synthetic runtime")
    path.chmod(0o700)
    return str(path)


def test_automatic_research_previews_and_pins_the_detected_pair(tmp_path, monkeypatch):
    app = make_app(tmp_path / "state")
    lab = app.state.lab
    model = tmp_path / "model"
    model.mkdir()
    candidate = {"path": str(model), "name": "Local model", "kind": "mlx-lm", "ready": True}
    monkeypatch.setattr(discovery, "inspect_candidate", lambda _: candidate)
    checkout = tmp_path / "source"
    checkout.mkdir()
    runtime = local_executable(tmp_path / "mlx-python")
    revision = "a" * 40
    detected = {
        "ready": True,
        "name": "MLX-LM",
        "path": str(checkout),
        "revision": revision,
        "executable": runtime,
    }
    monkeypatch.setattr(discovery, "find_engine", lambda *_args, **_kwargs: detected)
    client = TestClient(
        app, base_url="http://127.0.0.1:8765", headers={"Authorization": "Bearer " + app.state.auth.cli}
    )

    response = client.get("/api/v1/research-profiles", params={"model_path": str(model)})
    assert response.is_success
    source = response.json()["source"]
    assert source["status"] == "matched" and source["revision"] == revision
    assert source["path"] == str(checkout) and source["executable"] == runtime
    assert source["engine_id"] is None
    with lab.s.connection() as db:
        assert not lab.s.items(db, "engines") and not lab.s.items(db, "jobs")

    launch = {"model_path": str(model), "research": {}, "engine_selection": source["selection"]}
    detected["revision"] = "b" * 40
    response = client.post("/api/v1/investigations", json=launch)
    assert response.status_code == 409 and response.json()["error"]["code"] == "engine_selection_changed"

    detected["path"] = None
    response = client.post("/api/v1/investigations", json=launch)
    assert response.status_code == 409 and response.json()["error"]["code"] == "engine_source_required"
    assert detected["revision"] in response.json()["error"]["message"]

    detected.update(path=str(checkout), revision=revision)
    response = client.post("/api/v1/investigations", json=launch)
    assert response.is_success, response.text
    assert response.json()["automatic_engine"]["revision"] == revision
    assert len(lab.state()["jobs"]) == 1

    detected.update(path=str(tmp_path), revision="c" * 40)
    observed = []

    def prepare_engine(params):
        observed.append(params)
        return {
            "adapter": "mlx-lm",
            "kind": "mlx-lm",
            "path": str(checkout),
            "runtime": runtime,
            "commit": revision,
            "snapshot": {"commit": revision},
        }

    lab.prepare_engine = prepare_engine
    lab.prepare_model = lambda path: {"path": path, "kind": "mlx-lm", "files": {}, "context_limit": 2048}
    monkeypatch.setattr("metallab.scheduler.disk_guard", lambda _: None)
    assert app.state.worker.step()
    assert observed == [
        {"adapter": "mlx-lm", "path": str(checkout), "executable": runtime, "revision": revision}
    ]
    result = client.get("/api/v1/investigations/" + response.json()["id"]).json()
    assert result["status"] == "benchmarking"


def test_installed_runtime_reuses_only_its_matching_saved_source(tmp_path, monkeypatch):
    desktop = tmp_path / "desktop"
    runtime = local_executable(desktop)
    alternate = local_executable(tmp_path / "alternate-runtime")
    pinned = tmp_path / "pinned"
    pinned.mkdir()
    repository = tmp_path / "repository.git"
    repository.mkdir()
    origin = tmp_path / "stale-origin"
    origin.mkdir()
    revision = "a" * 40

    def saved(identifier, executable, commit):
        return {
            "id": identifier,
            "kind": "mlxl3",
            "path": str(pinned),
            "source_path": str(origin),
            "commit": commit,
            "snapshot": {"commit": commit, "repository": str(repository)},
            "runtime": executable,
            "runtime_files": {executable: {"stamp": stamp(tmp_path / executable)}},
        }

    unrelated = saved("unrelated", alternate, "b" * 40)
    matching = saved("matching", runtime, revision)
    detected = {
        "ready": True,
        "name": "MLXL3 Desktop",
        "path": None,
        "revision": revision[:8],
        "executable": runtime,
    }
    monkeypatch.setattr(discovery, "find_engine", lambda *_args, **_kwargs: detected)
    missing = choose_engine_source("mlxl3", [unrelated])
    assert missing.status == "source_missing" and missing.engine_id is None
    reuse = choose_engine_source("mlxl3", [unrelated, matching])
    assert reuse.engine_id == "matching" and reuse.path == str(pinned)

    desktop.write_bytes(b"updated runtime")
    stale = choose_engine_source("mlxl3", [matching], explicit=matching)
    assert stale.status == "runtime_changed" and stale.selection is None
    detected.clear()
    detected.update(ready=False, reason="Install the native runtime.")
    assert choose_engine_source("mlxl3", [unrelated]).engine_id == "unrelated"
