"""Read the bounded local MLXL3 Desktop configuration used for a fresh measurement."""

import json
import os
import plistlib
from itertools import islice
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .identity import _read_regular, digest, file_digest, json_file, stamp
from .runner import AdapterError

REASONING = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]
DraftKind = Literal["mtp", "dflash2", "dspark"]
_PROFILE_OPTIONS = {"reference", "optimized"}
_SPECULATION_MODELS = {"qwen3_5", "qwen3_5_moe", "qwen4_exp"}
_BINARY_SUFFIXES = {".json", ".safetensors", ".bin"}


class ProfileSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    mtp: bool = False
    lookup: bool | None = None
    dflash2: bool = False
    dspark: bool = False
    memory_saver: bool = False
    reasoning_effort: REASONING | None = None
    mtp_depth: int = Field(1, ge=1, le=3)
    dflash_mode: int = Field(1, ge=1, le=3)


class Draft(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    kind: DraftKind
    path: str
    files: dict[str, list[int]] = Field(default_factory=dict)
    fingerprint: str | None = None
    built_in: bool = False


class RuntimeProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    source: Literal["MLXL3 Desktop", "Engine defaults"]
    label: Literal["MLXL3 Desktop", "Engine defaults"]
    available: bool
    model_path: str
    context_length: int = Field(ge=0, le=2_147_483_647)
    qwen_profile: Literal["reference", "optimized"] = "reference"
    settings: ProfileSettings
    draft: Draft | None = None
    tuning_key: str | None = None
    limitations: list[str] = Field(max_length=16)


def _desktop_support() -> Path:
    return Path.home() / "Library" / "Application Support" / "io.mlxl3.desktop"


def _preferences(path: Path) -> tuple[dict, str]:
    try:
        data = plistlib.loads(_read_regular(path, 1024**2))
        if isinstance(data, dict):
            return data, ""
    except FileNotFoundError:
        return {}, "Saved MLXL3 Desktop settings are unavailable. Using engine defaults."
    except (OSError, ValueError, plistlib.InvalidFileException):
        pass
    return {}, "Saved MLXL3 Desktop settings could not be read. Using engine defaults."


def _settings_dict(preferences: dict, key: str) -> dict:
    value = preferences.get(key)
    return value if isinstance(value, dict) else {}


def _registry_name(model: Path) -> str | None:
    try:
        registry = json_file(Path.home() / ".config" / "mlxl3" / "models.json", limit=256 * 1024)
        models = registry.get("models")
        if isinstance(models, dict):
            for name, record in models.items():
                if isinstance(record, dict) and record.get("path") == str(model):
                    return name
    except (OSError, AdapterError):
        pass
    return None


def _is_selected_model(preferences: dict, model: Path) -> bool:
    startup = preferences.get("studio.startupModelPath")
    return isinstance(startup, str) and startup == str(model)


def _path_preference(preferences: dict, model: Path, stem: str, legacy_key: str) -> str | None:
    preferred = preferences.get(stem + str(model))
    if preferred is None and _is_selected_model(preferences, model):
        preferred = preferences.get(legacy_key)
    return preferred if isinstance(preferred, str) and preferred else None


def _draft_files(directory: Path) -> dict[str, list[int]]:
    with os.scandir(directory) as entries:
        paths = [Path(entry.path) for entry in islice(entries, 65)]
    if len(paths) > 64:
        raise AdapterError("desktop_draft", "The configured draft contains too many files.")
    nested = directory / "draft"
    if nested.exists():
        if nested.is_symlink() or not nested.is_dir():
            raise AdapterError("desktop_draft", "Use a regular local draft folder.")
        with os.scandir(nested) as entries:
            extra = [Path(entry.path) for entry in islice(entries, 65)]
        if len(extra) > 64:
            raise AdapterError("desktop_draft", "The configured draft contains too many files.")
        paths.extend(extra)
    files = {}
    for path in paths:
        if path.suffix.lower() not in _BINARY_SUFFIXES:
            continue
        if path.is_symlink() or not path.is_file():
            raise AdapterError("desktop_draft", "Use regular files for the configured draft.")
        files[str(path.relative_to(directory))] = stamp(path)
    if not any(Path(name).suffix in {".bin", ".safetensors"} for name in files) or not (
        "config.json" in files or "draft/config.json" in files or "draft/manifest.json" in files
    ):
        raise AdapterError("desktop_draft", "The configured draft needs its local metadata and weights.")
    return dict(sorted(files.items()))


def _existing_draft(path: str | Path | None, model: Path, kind: DraftKind) -> Draft | None:
    if not path:
        return None
    try:
        requested = Path(path).expanduser()
        if not requested.is_absolute() or requested.resolve(strict=True) != requested:
            return None
        if requested == model and kind == "mtp":
            return Draft(path=str(model), kind=kind, built_in=True)
        app_drafts = _desktop_support() / "Drafts"
        if not (requested.is_relative_to(app_drafts) or requested.is_relative_to(model.parent)):
            return None
        return Draft(path=str(requested), kind=kind, files=_draft_files(requested))
    except (OSError, RuntimeError, ValueError):
        return None


def _head_revision_matches(value: str, files: dict[str, list[int]]) -> bool:
    recorded: dict[str, tuple[int, float]] = {}
    try:
        for item in value.split("|"):
            name, size, modified = item.rsplit(":", 2)
            recorded[name] = (int(size), float(modified))
    except (ValueError, TypeError):
        return False
    return set(recorded) == set(files) and all(
        size == files[name][2] and abs(mtime - files[name][3] / 1_000_000_000) <= 0.000_001
        for name, (size, mtime) in recorded.items()
    )


def _saved_tuning(
    preferences: dict, model: Path, draft: Draft, engine: dict, context: int
) -> tuple[int, str | None]:
    if draft.built_in or not context:
        return 1, None
    info = engine.get("runtime_info", {})
    version, commit, build = (info.get(key) for key in ("version", "commit", "profile"))
    if not all(isinstance(v, str) and v for v in (version, commit, build)):
        return 1, None
    storage_key = "studio.mtpSelections" if draft.kind == "mtp" else "studio.dflashSelections"
    data = preferences.get(storage_key)
    if not isinstance(data, bytes) or len(data) > 256 * 1024:
        return 1, None
    try:
        records = json.loads(data)
    except ValueError:
        return 1, None
    if not isinstance(records, list):
        return 1, None
    files = draft.files
    if draft.kind == "dflash2" and any(name.startswith("draft/") for name in files):
        files = {Path(name).name: value for name, value in files.items() if name.startswith("draft/")}
    candidates = []
    for record in records[-64:]:
        key = record.get("key") if isinstance(record, dict) else None
        if not isinstance(key, dict) or (key.get("modelPath"), key.get("headPath")) != (
            str(model),
            draft.path,
        ):
            continue
        identity, revision, depth = key.get("runtime"), key.get("headRevision"), record.get("depth")
        if not (
            isinstance(identity, str)
            and isinstance(revision, str)
            and type(depth) is int
            and 1 <= depth <= 3
            and _head_revision_matches(revision, files)
        ):
            continue
        fields = identity.split(":")
        if len(fields) > 7 and fields[1:4] == [version, commit, build] and fields[6] == str(context):
            candidates.append((depth, identity))
    return candidates.pop() if len(set(candidates)) == 1 else (1, None)


def desktop_runtime_profile(
    model: dict | str | Path,
    engine: dict | None = None,
    *,
    verify_draft: bool = True,
) -> dict:
    """Read settings for the exact selected model; hash optional local drafts only when freezing."""
    path = (
        (Path(model["path"]) if isinstance(model, dict) else Path(model)).expanduser().resolve(strict=True)
    )
    support = _desktop_support()
    preferences, warning = _preferences(Path.home() / "Library" / "Preferences" / "io.mlxl3.desktop.plist")
    config = json_file(path / "config.json", limit=1024 * 1024)
    architecture = config.get("model_type")
    context = config.get("text_config", config)
    model_context = (
        (context.get("max_position_embeddings") or context.get("model_max_length"))
        if isinstance(context, dict)
        else None
    )
    model_name = _registry_name(path)
    lengths = _settings_dict(preferences, "studio.contextLengths")
    saved_context = lengths.get(model_name, lengths.get(path.name, 0))
    context_length = (
        saved_context if type(saved_context) is int and 0 <= saved_context <= 2_147_483_647 else 0
    )
    if type(model_context) is int and model_context > 0 and context_length > model_context:
        context_length = 0
    profile = preferences.get("studio.nativeQwenProfile")
    qwen_profile = profile if isinstance(profile, str) and profile in _PROFILE_OPTIONS else "reference"
    notes = [
        "Uses a fresh process, a fixed prompt and deterministic sampling. Desktop conversation history, tools and cached prompts are excluded."
    ]
    if warning:
        notes.append(warning)
    available = not bool(warning)
    if qwen_profile == "optimized":
        notes.append(
            "The saved Qwen optimized profile targets the direct-Metal engine. This adapter uses the MLX runtime."
        )
    head = _path_preference(preferences, path, "studio.mtpHead.", "studio.mtpHeadPath")
    packed = _path_preference(preferences, path, "studio.dflashDraft.", "studio.dflashDraftPath")
    mtp_choices = _settings_dict(preferences, "studio.mtpEnabledByModel")
    mtp = architecture in _SPECULATION_MODELS and mtp_choices.get(str(path)) is True
    if "studio.mtpEnabledByModel" not in preferences and _is_selected_model(preferences, path):
        mtp = architecture in _SPECULATION_MODELS and preferences.get("studio.mtpEnabled") is True
    dflash = architecture in _SPECULATION_MODELS and preferences.get("studio.dflash2Enabled") is True
    draft = None
    if dflash:
        draft = _existing_draft(packed, path, "dflash2")
        if draft is None:
            notes.append(
                "DFlash2 is enabled in Desktop settings but its configured local draft is unavailable."
            )
    if mtp and draft is None:
        draft = _existing_draft(path if architecture == "qwen4_exp" else head, path, "mtp")
        if draft is None:
            available = False
            notes.append("MTP is enabled in Desktop settings but its configured local head is unavailable.")
    if architecture == "inkling2_loop" and preferences.get("studio.inklingDFlash2Enabled") is not False:
        for choice in (
            path / "dflash2",
            path.parent / "Inkling-2-Mini-DFlash2",
            support / "Drafts" / "Inkling-2-Mini-DFlash2-4f9088ea",
        ):
            draft = _existing_draft(choice, path, "dspark")
            if draft:
                break
        if draft is None and preferences.get("studio.inklingDFlash2Enabled") is True:
            available = False
            notes.append(
                "Inkling DFlash2 is enabled in Desktop settings but its local drafter is unavailable."
            )
    mode, tuning_key = (1, None)
    if engine is None and draft is not None and draft.kind != "dspark":
        notes.append(
            "Speculative depth is resolved against the registered runtime when the measurement starts."
        )
    if engine is not None and draft is not None:
        effective_context = context_length or (model_context if type(model_context) is int else 0)
        mode, tuning_key = _saved_tuning(preferences, path, draft, engine, effective_context)
        if verify_draft:
            if draft.built_in:
                draft.fingerprint = model.get("fingerprint") if isinstance(model, dict) else None
            else:
                folder = Path(draft.path)
                fingerprints = {file: file_digest(folder / file) for file in draft.files}
                if draft.files != _draft_files(folder):
                    raise AdapterError(
                        "identity_changed", "The configured Desktop draft changed during verification."
                    )
                draft.fingerprint = digest(fingerprints)
        if draft.kind != "dspark" and not draft.built_in and tuning_key is None:
            notes.append(
                "Using the engine's default speculative depth; no matching saved tuning record was verified."
            )
    reasoning = preferences.get("studio.reasoning." + str(path))
    if not isinstance(reasoning, str) or reasoning not in {
        "none",
        "minimal",
        "low",
        "medium",
        "high",
        "xhigh",
        "max",
    }:
        reasoning = None
    return RuntimeProfile.model_validate(
        {
            "source": "Engine defaults" if warning else "MLXL3 Desktop",
            "label": "Engine defaults" if warning else "MLXL3 Desktop",
            "available": available,
            "model_path": str(path),
            "context_length": context_length,
            "qwen_profile": qwen_profile,
            "settings": {
                "mtp": draft is not None and draft.kind == "mtp",
                "dflash2": draft is not None and draft.kind == "dflash2",
                "dspark": draft is not None and draft.kind == "dspark",
                "lookup": True if architecture == "inkling2_loop" else None,
                "memory_saver": preferences.get("studio.memorySaverEnabled") is True,
                "reasoning_effort": reasoning,
                "mtp_depth": mode if draft is not None and draft.kind == "mtp" else 1,
                "dflash_mode": mode if draft is not None and draft.kind == "dflash2" else 1,
            },
            "draft": draft,
            "tuning_key": tuning_key,
            "limitations": notes,
        }
    ).model_dump()


def checked_profile(data: dict, model: dict) -> RuntimeProfile:
    try:
        profile = RuntimeProfile.model_validate(data)
    except ValidationError as exc:
        raise AdapterError(
            "desktop_profile", "The registered Desktop profile contains unsupported settings."
        ) from exc
    if not profile.available:
        raise AdapterError(
            "desktop_profile", " ".join(profile.limitations[1:]) or "Desktop settings are unavailable."
        )
    path = Path(model["path"]).resolve()
    if profile.model_path != str(path):
        raise AdapterError("desktop_profile", "The Desktop profile belongs to a different model.")
    enabled = [name for name in ("mtp", "dflash2", "dspark") if getattr(profile.settings, name)]
    draft = profile.draft
    if enabled != ([draft.kind] if draft else []):
        raise AdapterError("desktop_profile", "Use one verified local speculative draft at a time.")
    if draft:
        current = _existing_draft(draft.path, path, draft.kind)
        if (
            not current
            or current.files != draft.files
            or current.built_in != draft.built_in
            or not draft.fingerprint
        ):
            raise AdapterError(
                "identity_changed", "Refresh the Desktop profile after changing its local draft."
            )
        if draft.built_in and draft.fingerprint != model.get("fingerprint"):
            raise AdapterError(
                "identity_changed", "Refresh the built-in Desktop head after changing the model."
            )
    return profile
