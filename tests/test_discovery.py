import hashlib
import json
import shlex
import subprocess
from pathlib import Path

import pytest

from metallab import discovery
from metallab.adapters import identity
from metallab.adapters.runner import AdapterError
from metallab.hub_cache import prepare_cache


def checkpoint(folder, *, exl3=False):
    folder.mkdir(parents=True)
    (folder / "config.json").write_text('{"model_type":"llama"}')
    (folder / "tokenizer.json").write_text("{}")
    (folder / "model.safetensors").write_bytes(b"synthetic weights")
    if exl3:
        (folder / "quantization_config.json").write_text('{"quant_method":"exl3"}')
    return folder


def test_known_stores_and_weight_preflight(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setenv("HF_HUB_CACHE", str(home / "hub"))
    exl = checkpoint(
        home / "Library" / "Application Support" / "io.mlxl3.desktop" / "Models" / "EXL3", exl3=True
    )
    mlx = checkpoint(home / "Models" / "MLX")
    (home / ".lmstudio" / "models").mkdir(parents=True)
    (home / ".lmstudio" / "models" / "model.gguf").write_bytes(b"GGUF")
    image = home / "hub" / "models--owner--image" / "snapshots" / ("b" * 40)
    checkpoint(image / "text_encoder")
    (image / "model_index.json").write_text("{}")
    hub = home / "hub" / "models--owner--text" / "snapshots" / ("c" * 40)
    hub.mkdir(parents=True)
    (hub / "config.json").symlink_to(mlx / "config.json")
    (hub / "model.safetensors").symlink_to(mlx / "model.safetensors")

    def unexpected_file_hash(_path):
        pytest.fail("Discovery must not hash weights")

    monkeypatch.setattr(identity, "file_digest", unexpected_file_hash)
    found = discovery.find_models()
    by_name = {item["name"]: item for item in found["items"]}
    assert set(by_name) == {"EXL3", "MLX", "model", "owner/text"}
    assert by_name["EXL3"]["ready"] and by_name["EXL3"]["kind"] == "mlxl3"
    assert by_name["MLX"]["ready"] and by_name["MLX"]["kind"] == "mlx-lm"
    assert by_name["MLX"]["size_bytes"] == (mlx / "model.safetensors").stat().st_size
    assert not by_name["model"]["ready"] and "GGUF" in by_name["model"]["reason"]
    cached = by_name["owner/text"]
    assert not cached["ready"] and "cached links" in cached["reason"]
    assert shlex.split(cached["preparation_command"]) == [
        "metallab",
        "model",
        "prepare-cache",
        str(hub),
        "--output",
        "./owner--text-cccccccc-prepared",
    ]
    assert str(exl.parent) in found["searched"] and not found["truncated"]


def test_prepare_cache_materializes_only_this_models_data(tmp_path):
    repo = tmp_path / "models--owner--text"
    source = repo / "snapshots" / ("d" * 40)
    blobs = repo / "blobs"
    source.mkdir(parents=True)
    blobs.mkdir()
    data = {"config.json": b'{"model_type":"llama"}', "tokenizer.json": b"{}", "model.safetensors": b"test"}
    for name, content in data.items():
        blob = blobs / hashlib.sha256(content).hexdigest()
        blob.write_bytes(content)
        (source / name).symlink_to(Path("../../blobs") / blob.name)
    (source / "custom.py").write_text("raise RuntimeError('This source must not be copied')")
    result = tmp_path / "prepared"
    assert prepare_cache(source, result)["adapter"] == "mlx-lm"
    assert {file.name: file.read_bytes() for file in result.iterdir()} == data
    assert all(not file.is_symlink() for file in result.iterdir())
    assert discovery.inspect_candidate(result)["ready"]
    with pytest.raises(FileExistsError):
        prepare_cache(source, result)
    (source / "config.json").unlink()
    (source / "config.json").symlink_to(result / "config.json")
    with pytest.raises(ValueError, match="same model cache"):
        prepare_cache(source, tmp_path / "unwritten")
    assert not (tmp_path / "unwritten").exists()


def test_selected_folder_bounds_traversal_and_ignores_linked_folders(tmp_path, monkeypatch):
    selected = tmp_path / "selected"
    outside = checkpoint(tmp_path / "outside")
    valid = checkpoint(selected / "subfolder" / "valid")
    (selected / "outside").symlink_to(outside, target_is_directory=True)
    (selected / "subfolder" / "second").mkdir()
    assert [item["path"] for item in discovery.find_models(folder=str(selected))["items"]] == [str(valid)]
    monkeypatch.setattr(discovery, "MAX_DIRECTORIES", 1)
    result = discovery.find_models(folder=str(selected))
    assert result["items"] == [] and result["truncated"]


def test_large_exl3_metadata_preflight_is_bounded(tmp_path):
    weights = checkpoint(tmp_path / "large-exl3", exl3=True)
    with (weights / "quantization_config.json").open("wb") as calib:
        calib.write(b'{"quant_method":"exl3","calibration":"large payload"}')
        calib.truncate(16 * 1024**2)
    with (weights / "model.safetensors.index.json").open("wb") as index:
        index.truncate(12 * 1024**2)
    assert discovery.inspect_candidate(weights)["ready"]
    with pytest.raises(AdapterError):
        identity.inspect_model(weights)


def test_candidate_rejects_model_code_and_missing_weight_shards(tmp_path):
    candidate = checkpoint(tmp_path / "checkpoint")
    (candidate / "config.json").write_text('{"model_type":"llama","auto_map":{"AutoModel":"custom.Model"}}')
    assert not discovery.inspect_candidate(candidate)["ready"]
    (candidate / "config.json").write_text('{"model_type":"llama"}')
    (candidate / "model.safetensors.index.json").write_text('{"weight_map":{"one":"missing.safetensors"}}')
    assert "every local shard" in discovery.inspect_candidate(candidate)["reason"]


def setup_source(checkout):
    checkout.mkdir(parents=True)

    def run(*args):
        return subprocess.check_output(["git", "-C", str(checkout), *args], text=True).strip()

    run("init", "--quiet")
    (checkout / "Cargo.lock").write_text(checkout.name)
    run("add", "Cargo.lock")
    run("-c", "user.name=Fixture", "-c", "user.email=fixture@example.test", "commit", "-qm", "Lock engine")
    return run("rev-parse", "HEAD")


def test_detected_runtime_prefers_matching_linked_source(tmp_path, monkeypatch):
    home = tmp_path / "home"
    project = tmp_path / "projects" / "MetalLab"
    project.mkdir(parents=True)
    checkout = project.parent / "mlxl3-checkout"
    setup_source(checkout)
    nested = checkout / "build" / "feature-branch"
    revision = setup_source(nested)
    binary = home / "Applications" / "MLXL3 Desktop.app" / "Contents" / "Resources" / "runtime" / "mlxl3"

    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setattr(discovery.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(discovery.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(discovery, "_desktop_runtime", lambda _home: (binary, {"commit": revision[:12]}))

    engine = discovery.find_engine("mlxl3", project_root=project)
    assert engine["ready"] and (engine["revision"], engine["path"]) == (revision, str(nested))

    monkeypatch.setattr(discovery, "_source_options", lambda *_args: iter(()))
    fallback = discovery.find_engine("mlxl3", project_root=project)
    assert fallback["ready"] and fallback["path"] is None and fallback["revision"] == revision[:12]


def test_runtime_only_requires_matching_bundle_manifest_and_revision(tmp_path, monkeypatch):
    binary = tmp_path / "runtime" / "mlxl3"
    binary.parent.mkdir()
    binary.write_bytes(b"synthetic native executable")
    binary.chmod(0o700)
    manifest = binary.with_name("engine.json")
    revision = "0b" * 6
    files = {
        "mlxl3": {"size": binary.stat().st_size, "sha256": hashlib.sha256(binary.read_bytes()).hexdigest()}
    }
    manifest.write_text(json.dumps({"architecture": "arm64", "bridge_protocol": 1, "files": files}))
    monkeypatch.setattr(identity, "installed_mlxl3_paths", lambda: (binary,))
    monkeypatch.setattr(
        identity,
        "execute",
        lambda *_args, **_kwargs: json.dumps(
            {"commit": revision, "bridge_protocol": 1, "chat_enabled": True, "mlx_enabled": True}
        ).encode(),
    )
    engine = identity.register_installed_mlxl3(binary, revision)
    assert engine["runtime_only"] and engine["path"] is None and engine["tree"] is None
    assert engine["commit"] == revision and str(manifest) in engine["runtime_files"]
    with pytest.raises(AdapterError, match="current MLXL3"):
        identity.register_installed_mlxl3(binary, "deadbeef")
    with pytest.raises(AdapterError, match="installed MLXL3"):
        identity.register_installed_mlxl3(tmp_path / "untrusted", revision)
    files["mlxl3"]["sha256"] = "0" * 64
    manifest.write_text(json.dumps({"architecture": "arm64", "bridge_protocol": 1, "files": files}))
    with pytest.raises(AdapterError, match="differs from"):
        identity.register_installed_mlxl3(binary, revision)
