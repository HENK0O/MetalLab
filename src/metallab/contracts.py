"""Validated requests. Only registered adapter settings reach an engine."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)


class EngineInput(Input):
    adapter: Literal["mlxl3", "mlx-lm"]
    path: str = Field(min_length=1, max_length=4096)
    revision: str | None = Field(default=None, min_length=1, max_length=200)
    executable: str | None = Field(default=None, max_length=4096)


class ModelInput(Input):
    path: str = Field(min_length=1, max_length=4096)


class LocalModelSearch(Input):
    folder: str | None = Field(default=None, min_length=1, max_length=4096)


class ResearchInput(Input):
    checkout: str | None = Field(default=None, min_length=1, max_length=4096)
    revision: str | None = Field(default=None, min_length=1, max_length=200)
    runtime: str | None = Field(default=None, min_length=1, max_length=4096)
    objective: Literal["decode_tps", "prefill_tps", "peak_memory_bytes", "ttft_ms"] = "decode_tps"
    profile: Literal["desktop", "controlled"] | None = None
    public_research: bool = False
    provider_endpoint: str | None = Field(default=None, min_length=1, max_length=200)
    provider_model: str | None = Field(default=None, min_length=1, max_length=100)
    share_excerpts: bool = False
    goal: str | None = Field(default=None, min_length=1, max_length=600)
    prompt: str | None = Field(default=None, min_length=1, max_length=16384)
    max_tokens: int = Field(default=64, ge=1, le=512)

    @model_validator(mode="after")
    def validate_selection(self):
        if not self.checkout and (self.revision or self.runtime):
            raise ValueError("Choose a repository checkout before overriding its revision or executable.")
        if bool(self.provider_endpoint) != bool(self.provider_model):
            raise ValueError("Provide both the local model endpoint and model alias.")
        if self.share_excerpts and not self.provider_endpoint:
            raise ValueError("Choose a local provider before sharing excerpts.")
        return self


class InvestigationInput(Input):
    research: ResearchInput | None = None
    model_path: str = Field(min_length=1, max_length=4096)
    engine_id: str | None = Field(default=None, min_length=1, max_length=64)
    engine_selection: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    measure_only: bool = False
    workload_preset: Literal["small", "medium", "long", "sustained"] | None = None

    @model_validator(mode="after")
    def validate_engine_selection(self):
        if self.engine_selection and (self.research is None or self.engine_id or self.research.checkout):
            raise ValueError("An automatic engine selection applies to research without a manual engine.")
        if self.research is not None and self.measure_only:
            raise ValueError("Choose a measurement or source analysis.")
        if (
            self.workload_preset
            and self.research is not None
            and (self.research.prompt or "max_tokens" in self.research.model_fields_set)
        ):
            raise ValueError("Choose a benchmark preset or enter a custom workload.")
        return self


class WorkloadInput(Input):
    preset: Literal["small", "medium", "long", "stress", "sustained", "repeated-prefix"] | None = None
    suite_version: Literal[1] | None = None
    name: str = Field(min_length=1, max_length=100)
    prompt: str = Field(min_length=1, max_length=131072)
    max_tokens: int = Field(default=32, ge=1, le=4096)
    seed: int = Field(default=0, ge=0, le=2147483647)
    held_out_prompt: str = Field(
        default="List the first three prime numbers.", min_length=1, max_length=131072
    )


class BaselineInput(Input):
    engine_id: str
    model_id: str
    workload_id: str


class Plan(Input):
    objective: Literal["decode_tps", "prefill_tps"] = "decode_tps"
    minimum_effect_pct: float = Field(default=5, ge=0, le=1000)
    max_ttft_increase_pct: float = Field(default=3, ge=0, le=100)
    max_memory_increase_pct: float = Field(default=2, ge=0, le=100)
    max_peak_memory_bytes: int | None = Field(default=None, ge=1)
    per_job_seconds: int = Field(default=600, ge=5, le=86400)


class ExperimentInput(Plan):
    run_id: str
    delta: dict[str, int] = Field(default_factory=dict)
    patch: str | None = Field(default=None, min_length=1, max_length=65536)
    allowed_paths: list[str] = Field(default_factory=list, max_length=16)

    @model_validator(mode="after")
    def check_change(self):
        if self.patch:
            if self.delta or not self.allowed_paths:
                raise ValueError("Supply a scoped patch and its allowed paths.")
        elif (
            len(self.delta) != 1
            or "prefill_step_size" not in self.delta
            or self.delta["prefill_step_size"] not in (128, 256, 512, 1024, 2048, 4096)
        ):
            raise ValueError("Select one supported prefill step size.")
        return self


class SessionInput(Plan):
    run_id: str
    max_candidates: int = Field(default=3, ge=1, le=100)
    wall_seconds: int = Field(default=1800, ge=5, le=86400)
    artifact_budget_bytes: int = Field(default=128 * 1024 * 1024, ge=1024, le=2**31)
    public_url: str | None = Field(default=None, max_length=512)
    provider_endpoint: str | None = Field(default=None, max_length=200)
    provider_model: str | None = Field(default=None, max_length=100)
    review_source: bool = False
    share_source_excerpt: bool = False
    stop_on_target: bool = False

    @model_validator(mode="after")
    def connector_pair(self):
        if bool(self.provider_endpoint) != bool(self.provider_model):
            raise ValueError("Supply both a local provider endpoint and its model alias.")
        if self.share_source_excerpt and not (self.review_source and self.provider_endpoint):
            raise ValueError("Enable source review and select a local provider before sharing an excerpt.")
        return self

    max_failures: int = Field(default=2, ge=1, le=10)


class Exchange(Input):
    token: str = Field(min_length=16, max_length=200)


class Note(Input):
    engine_id: str
    title: str = Field(min_length=1, max_length=100)
    text: str = Field(min_length=1, max_length=32768)


class Approval(Input):
    digest: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    contract: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    model: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9_-]{1,64}$")


class ProfileInput(Input):
    run_id: str
    path: str | None = Field(default=None, min_length=1, max_length=4096)
    phase: Literal["load", "prefill", "decode", "generation", "process", "unknown"] = "unknown"


class Cleanup(Input):
    confirm: bool = False


class SnapshotCleanup(Cleanup):
    preview_key: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
