import json
import plistlib
from pathlib import Path

import pytest

from metallab import adapters
from metallab.adapters.desktop import checked_profile, desktop_runtime_profile
from metallab.adapters.identity import inspect_model
from metallab.adapters.runner import AdapterError

RUNTIME_REVISION = "21768f7dabfb"
RUNTIME_INFO = {"version": "2.0.39", "commit": RUNTIME_REVISION, "profile": "release"}


def checkpoint(path, architecture):
    path.mkdir(parents=True)
    (path / "config.json").write_text(
        json.dumps({"model_type": architecture, "text_config": {"max_position_embeddings": 8192}})
    )
    (path / "quantization_config.json").write_text('{"quant_method":"exl3"}')
    (path / "tokenizer.json").write_text("{}")
    (path / "model.safetensors").write_bytes(b"synthetic model")
    return inspect_model(path)


@pytest.fixture
def desktop(tmp_path, monkeypatch):
    support = tmp_path / "Library" / "Application Support" / "io.mlxl3.desktop"
    prefs = tmp_path / "Library" / "Preferences" / "io.mlxl3.desktop.plist"
    prefs.parent.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    model = checkpoint(support / "Models" / "Qwen3.6-35B-A3B", "qwen3_5_moe")
    draft = support / "Drafts" / "Qwen-MTP"
    draft.mkdir(parents=True)
    (draft / "config.json").write_text("{}")
    (draft / "model.safetensors").write_bytes(b"synthetic head")
    head_revision = "|".join(
        f"{p.name}:{p.stat().st_size}:{p.stat().st_mtime}" for p in sorted(draft.iterdir())
    )
    tuning_key = f"1234:2.0.39:{RUNTIME_REVISION}:release:0.32.2:Apple M5:8192:allocator-cache-v1=0"
    data = {
        "studio.mtpEnabled": True,
        "studio.mtpEnabledByModel": {model["path"]: True},
        "studio.mtpHead." + model["path"]: str(draft),
        "studio.memorySaverEnabled": True,
        "studio.reasoning." + model["path"]: "low",
        "studio.mtpSelections": json.dumps(
            [
                {
                    "key": {
                        "modelPath": model["path"],
                        "headPath": str(draft),
                        "headRevision": head_revision,
                        "runtime": tuning_key,
                    },
                    "depth": 3,
                }
            ]
        ).encode(),
        "studio.unknown": {"token": "private-value"},
    }
    prefs.write_bytes(plistlib.dumps(data))
    return prefs, data, model, draft, tuning_key


def test_profile_preview_and_freeze_are_scoped_to_selected_local_head(desktop):
    _, _, model, _, tuning_key = desktop
    preview = desktop_runtime_profile(model["path"])
    assert preview["available"] and preview["label"] == "MLXL3 Desktop"
    assert preview["settings"]["mtp"] is True and preview["draft"]["fingerprint"] is None
    assert preview["settings"]["mtp_depth"] == 1
    assert "private-value" not in json.dumps(preview)
    preview_with_engine = desktop_runtime_profile(
        model["path"], {"runtime_info": RUNTIME_INFO}, verify_draft=False
    )
    assert preview_with_engine["tuning_key"] == tuning_key
    assert preview_with_engine["settings"]["mtp_depth"] == 3
    assert preview_with_engine["draft"]["fingerprint"] is None

    frozen = desktop_runtime_profile(model, {"runtime_info": RUNTIME_INFO})
    assert checked_profile(frozen, model).draft.fingerprint
    assert frozen["settings"]["mtp_depth"] == 3 and frozen["tuning_key"] == tuning_key
    changed = desktop_runtime_profile(model, {"runtime_info": {**RUNTIME_INFO, "commit": "7" * 12}})
    assert changed["settings"]["mtp_depth"] == 1 and changed["tuning_key"] is None


def test_profile_does_not_use_wrong_model_missing_or_linked_assets(desktop):
    prefs, data, model, draft, _ = desktop
    inkling = checkpoint(Path(model["path"]).parent / "inkling", "inkling2_loop")
    profile = desktop_runtime_profile(inkling)
    assert not profile["settings"]["mtp"] and profile["settings"]["lookup"] is True
    data["studio.inklingDFlash2Enabled"] = True
    prefs.write_bytes(plistlib.dumps(data))
    assert not desktop_runtime_profile(inkling)["available"]
    (draft / "model.safetensors").unlink()
    (draft / "model.safetensors").symlink_to(Path(model["path"]) / "model.safetensors")
    bad = desktop_runtime_profile(model)
    assert not bad["available"] and "unavailable" in " ".join(bad["limitations"])
    data["studio.mtpHead." + model["path"]] = "https://example.invalid/head"
    prefs.write_bytes(plistlib.dumps(data))
    assert not desktop_runtime_profile(model)["available"]


def test_native_bridge_requests_attested_desktop_settings(desktop, monkeypatch):
    _, _, model, draft, tuning_key = desktop
    engine = {
        "kind": "mlxl3",
        "runtime": "/local/mlxl3",
        "commit": RUNTIME_REVISION + "0" * 28,
        "runtime_info": {**RUNTIME_INFO, "allocator_cache_limit_supported": True},
        "runtime_files": {},
    }
    profile = desktop_runtime_profile(model, engine)
    calls = []

    def execute(argv, **kwargs):
        request = json.loads(kwargs["stdin"])
        calls.append((argv, kwargs, request))
        return b"\n".join(
            json.dumps(event).encode()
            for event in (
                {
                    "type": "ready",
                    "bridge_protocol": 1,
                    "runtime_commit": RUNTIME_REVISION,
                    "model": model["path"],
                    "context_limit": 8192,
                    "load_seconds": 1,
                    "mtp_tuning_key": tuning_key,
                },
                {
                    "type": "generation_mode",
                    "request_id": "measurement",
                    "mtp_active": True,
                    "mtp_depth": 3,
                },
                {
                    "type": "complete",
                    "request_id": "measurement",
                    "token_hash": "a" * 16,
                    "stop_reason": "max_tokens",
                    "stats": {
                        "prompt_tokens": 4,
                        "evaluated_prompt_tokens": 4,
                        "cached_prompt_tokens": 0,
                        "decode_tokens": 2,
                        "generated_tokens": 3,
                        "decode_seconds": 0.5,
                        "prefill_seconds": 0.02,
                        "ttft_seconds": 0.03,
                        "elapsed_seconds": 0.55,
                        "mtp_blocks": 1,
                    },
                },
            )
        )

    monkeypatch.setattr(adapters, "execute", execute)
    monkeypatch.setattr(adapters, "hardware_profile", lambda: {"native_arm64": True})
    result = adapters.benchmark(engine, model, {"prompt": "Test", "max_tokens": 3}, runtime_profile=profile)
    argv, kwargs, payload = calls.pop()
    assert argv[-1] == "0" and not kwargs["disable_allocator_cache"]
    assert payload["memory_saver"] and payload["mtp"] and payload["mtp_depth"] == 3
    assert payload["mtp_head_path"] == str(draft)
    assert payload["reasoning_effort"] == "low"
    assert payload["temperature"] == 0 and payload["mcp_enabled"] is False
    assert result["effective_config"]["reuse_prompt_cache"] is payload["reuse_prompt_cache"] is False
    assert result["raw"]["generation_mode"]["mtp_active"] is True
    assert result["effective_config"]["runtime_profile"]["verified_tuning"] is True
    assert str(draft) not in json.dumps(result)

    (draft / "model.safetensors").write_bytes(b"replacement")
    with pytest.raises(AdapterError, match="changed|changing"):
        adapters.benchmark(engine, model, {"prompt": "Test", "max_tokens": 3}, runtime_profile=profile)
    assert not calls
