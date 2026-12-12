"""Pydantic v2 schemas for Local Gateway, Registry, Runtime, and Chat APIs."""

from __future__ import annotations

import re
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from app.hf_tasks import TASK_ID_RE, default_task_for_modality, normalize_tags


SLUG_PATTERN = re.compile(r"^[a-z0-9-]+$")
VMMode = Literal["shared_vm", "multi_vm"]


def _normalize_task(value: str | None) -> str | None:
    if value is None:
        return None
    task = value.strip().lower()
    if not task:
        return None
    if not TASK_ID_RE.match(task):
        raise ValueError("task must be a Hugging Face category id such as 'text-generation' (lowercase letters, digits, dashes)")
    return task


class RuntimeState(str, Enum):
    STOPPED = "STOPPED"
    PROVISIONING = "PROVISIONING"
    AWAITING_DRIVE_AUTH = "AWAITING_DRIVE_AUTH"
    BOOTSTRAPPING = "BOOTSTRAPPING"
    IDLE_NO_MODEL = "IDLE_NO_MODEL"
    STAGING_MODEL = "STAGING_MODEL"
    LOADING_MODEL = "LOADING_MODEL"
    READY = "READY"
    GENERATING = "GENERATING"
    UNLOADING = "UNLOADING"
    STOPPING = "STOPPING"
    ERROR = "ERROR"


class RegistryPolicy(BaseModel):
    allowed_gpus: list[str] = Field(default_factory=lambda: ["L4", "T4"])
    blocked_gpus: list[str] = Field(default_factory=lambda: ["A100", "H100"])
    default_idle_timeout_minutes: int = Field(default=15, ge=1, le=240)
    drive_cache_root: str = "/content/drive/MyDrive/LumenBench"
    nvme_cache_root: str = "/content/active_models"
    prefer_nvme_staging: bool = True

    @field_validator("allowed_gpus", "blocked_gpus")
    @classmethod
    def normalize_gpus(cls, values: list[str]) -> list[str]:
        return [v.strip().upper() for v in values if v.strip()]


class LoraConfig(BaseModel):
    id: str = "default"
    repo_id: str
    weight_name: str | None = None
    scale: float = 1.0
    # Optional per-request control. `scale_param`: request param that sets this LoRA's weight
    # (e.g. "lora_scale"). `toggle_param`: boolean param that switches it between `scale` and 0
    # (e.g. a Lightning accelerator). `preset`: params the UI applies while the toggle is on.
    label: str | None = None
    scale_param: str | None = None
    toggle_param: str | None = None
    preset: dict[str, Any] = Field(default_factory=dict)
    # Params the UI restores when the toggle is turned off (defaults to the model defaults).
    preset_off: dict[str, Any] = Field(default_factory=dict)
    # Pipeline component to load into (e.g. "transformer_2" for Wan 2.2's low-noise expert).
    target: str | None = None


class ComponentConfig(BaseModel):
    """Extra repo staged next to the base (e.g. a replacement diffusers transformer)."""

    id: str
    repo_id: str
    revision: str = "main"
    allow_patterns: list[str] | None = None


class ModelSource(BaseModel):
    repo_id: str
    revision: str = "main"
    allow_patterns: list[str] | None = None
    entry_model_glob: str | None = None
    mmproj_glob: str | None = None
    loras: list[LoraConfig] = Field(default_factory=list)
    components: list[ComponentConfig] = Field(default_factory=list)


class ModelCapabilities(BaseModel):
    supports_streaming: bool = False
    supports_progress_steps: bool = False
    supports_images_in: bool = False
    max_images_in: int = Field(default=0, ge=0, le=16)
    # The model watches uploaded videos itself (e.g. llama.cpp `input_video`); otherwise the UI
    # attaches a video's last frame instead.
    supports_video_in: bool = False
    supports_images_out: bool = False
    supports_video_out: bool = False
    supports_audio_in: bool = False
    supports_audio_out: bool = False
    supports_system_prompt: bool = False


def _normalize_fallback_gpus_list(value: list[str] | None) -> list[str] | None:
    if value is None:
        return None
    out: list[str] = []
    for item in value:
        v = str(item).strip().upper()
        if v and v not in out:
            out.append(v)
    return out


def _normalize_gpu_overrides_map(
    value: dict[str, dict[str, Any]] | None,
) -> dict[str, dict[str, Any]] | None:
    if value is None:
        return None
    return {str(k).strip().upper(): dict(v) for k, v in value.items() if str(k).strip()}


class ModelConfig(BaseModel):
    id: str
    name: str
    description: str = ""
    adapter: str
    modality: Literal["image_edit", "image_to_video", "multimodal_chat", "text_chat", "task_pipeline"]
    # Hugging Face category (pipeline_tag), e.g. "text-generation"; free-form tags on top of it.
    task: str | None = None
    tags: list[str] = Field(default_factory=list)
    gpu: str
    fallback_gpus: list[str] = Field(default_factory=list)
    high_mem: bool = False
    quantization: str | None = None
    estimated_vram_gb: float | None = None
    estimated_disk_gb: float | None = None
    source: ModelSource
    runtime_args: dict[str, Any] = Field(default_factory=dict)
    gpu_runtime_overrides: dict[str, dict[str, Any]] = Field(default_factory=dict)
    defaults: dict[str, Any] = Field(default_factory=dict)
    capabilities: ModelCapabilities

    @field_validator("id")
    @classmethod
    def validate_id(cls, value: str) -> str:
        if not SLUG_PATTERN.match(value):
            raise ValueError("Model id must match ^[a-z0-9-]+$")
        return value

    @field_validator("task")
    @classmethod
    def validate_task(cls, value: str | None) -> str | None:
        return _normalize_task(value)

    @field_validator("tags")
    @classmethod
    def validate_tags(cls, value: list[str]) -> list[str]:
        return normalize_tags(value)

    @field_validator("gpu")
    @classmethod
    def normalize_gpu(cls, value: str) -> str:
        v = value.strip().upper()
        if not v:
            raise ValueError("gpu must be a non-empty string")
        return v

    @field_validator("fallback_gpus")
    @classmethod
    def normalize_fallback_gpus(cls, value: list[str]) -> list[str]:
        return _normalize_fallback_gpus_list(value) or []

    @field_validator("gpu_runtime_overrides")
    @classmethod
    def normalize_gpu_overrides(
        cls, value: dict[str, dict[str, Any]]
    ) -> dict[str, dict[str, Any]]:
        return _normalize_gpu_overrides_map(value) or {}

    @model_validator(mode="after")
    def default_task(self) -> "ModelConfig":
        if self.task is None:
            self.task = default_task_for_modality(self.modality)
        if self.task is None:
            raise ValueError("task is required for transformers_pipeline models (e.g. automatic-speech-recognition).")
        return self


class ModelRegistryFile(BaseModel):
    version: int = 1
    policy: RegistryPolicy = Field(default_factory=RegistryPolicy)
    models: list[ModelConfig] = Field(default_factory=list)


class ModelCreateRequest(BaseModel):
    id: str
    name: str
    description: str = ""
    adapter: str
    modality: Literal["image_edit", "image_to_video", "multimodal_chat", "text_chat", "task_pipeline"]
    # Hugging Face category (pipeline_tag), e.g. "text-generation"; free-form tags on top of it.
    task: str | None = None
    tags: list[str] = Field(default_factory=list)
    gpu: str
    fallback_gpus: list[str] = Field(default_factory=list)
    high_mem: bool = False
    quantization: str | None = None
    estimated_vram_gb: float | None = None
    estimated_disk_gb: float | None = None
    source: ModelSource
    runtime_args: dict[str, Any] = Field(default_factory=dict)
    gpu_runtime_overrides: dict[str, dict[str, Any]] = Field(default_factory=dict)
    defaults: dict[str, Any] = Field(default_factory=dict)
    capabilities: ModelCapabilities | None = None

    @field_validator("id")
    @classmethod
    def validate_id(cls, value: str) -> str:
        if not SLUG_PATTERN.match(value):
            raise ValueError("Model id must match ^[a-z0-9-]+$")
        return value

    @field_validator("task")
    @classmethod
    def validate_task(cls, value: str | None) -> str | None:
        return _normalize_task(value)

    @field_validator("tags")
    @classmethod
    def validate_tags(cls, value: list[str]) -> list[str]:
        return normalize_tags(value)

    @field_validator("gpu")
    @classmethod
    def normalize_gpu(cls, value: str) -> str:
        return value.strip().upper()

    @model_validator(mode="after")
    def task_models_need_a_category(self) -> "ModelCreateRequest":
        if self.modality == "task_pipeline" and not self.task:
            raise ValueError("task is required for transformers_pipeline models (e.g. automatic-speech-recognition).")
        return self

    @field_validator("fallback_gpus")
    @classmethod
    def normalize_fallback_gpus(cls, value: list[str]) -> list[str]:
        return _normalize_fallback_gpus_list(value) or []

    @field_validator("gpu_runtime_overrides")
    @classmethod
    def normalize_gpu_overrides(
        cls, value: dict[str, dict[str, Any]]
    ) -> dict[str, dict[str, Any]]:
        return _normalize_gpu_overrides_map(value) or {}


class ModelUpdateRequest(BaseModel):
    name: str | None = None
    description: str | None = None
    task: str | None = None
    tags: list[str] | None = None
    gpu: str | None = None
    fallback_gpus: list[str] | None = None
    high_mem: bool | None = None
    quantization: str | None = None
    source: ModelSource | None = None
    runtime_args: dict[str, Any] | None = None
    gpu_runtime_overrides: dict[str, dict[str, Any]] | None = None
    defaults: dict[str, Any] | None = None

    @field_validator("task")
    @classmethod
    def validate_task(cls, value: str | None) -> str | None:
        return _normalize_task(value)

    @field_validator("tags")
    @classmethod
    def validate_tags(cls, value: list[str] | None) -> list[str] | None:
        return normalize_tags(value) if value is not None else None

    @field_validator("gpu")
    @classmethod
    def normalize_gpu(cls, value: str | None) -> str | None:
        return value.strip().upper() if value is not None else None

    @field_validator("fallback_gpus")
    @classmethod
    def normalize_fallback_gpus(cls, value: list[str] | None) -> list[str] | None:
        return _normalize_fallback_gpus_list(value)

    @field_validator("gpu_runtime_overrides")
    @classmethod
    def normalize_gpu_overrides(
        cls, value: dict[str, dict[str, Any]] | None
    ) -> dict[str, dict[str, Any]] | None:
        return _normalize_gpu_overrides_map(value)


class ModelOut(ModelConfig):
    drive_cached: bool = False
    # `defaults` = registry defaults overlaid with the user's saved defaults.
    factory_defaults: dict[str, Any] = Field(default_factory=dict)
    has_user_defaults: bool = False


class ModelDefaultsRequest(BaseModel):
    params: dict[str, Any]


class ModelsListResponse(BaseModel):
    active_model_id: str | None = None
    active_model_ids: list[str] = Field(default_factory=list)
    policy: RegistryPolicy
    models: list[ModelOut]


class UsageInfo(BaseModel):
    balance_cu: float | None = None
    burn_rate_cu_per_hour: float | None = None
    active_assignments: int | None = None
    last_checked_at: str | None = None
    alert_triggered: bool = False


class ColabSessionInfo(BaseModel):
    name: str
    endpoint: str
    hardware: str
    shape: str | None = None
    variant: str | None = None
    status: str | None = None


class RuntimeSessionStatus(BaseModel):
    conversation_id: str
    state: RuntimeState = RuntimeState.STOPPED
    session_name: str | None = None
    gpu: str | None = None
    active_model_id: str | None = None
    local_port: int | None = None
    drive_mounted: bool = False
    drive_auth_url: str | None = None
    tunnel_connected: bool = False
    vram_used_mb: float | None = None
    vram_total_mb: float | None = None
    ram_used_mb: float | None = None
    ram_total_mb: float | None = None
    idle_timeout_minutes: int = 15
    idle_seconds_remaining: int | None = None
    stage_message: str | None = None
    stage_progress: float | None = None
    last_error: str | None = None


class RuntimeStatus(BaseModel):
    state: RuntimeState
    conversation_id: str | None = None
    session_name: str | None = None
    gpu: str | None = None
    active_model_id: str | None = None
    drive_mounted: bool = False
    drive_auth_url: str | None = None
    tunnel_connected: bool = False
    vram_used_mb: float | None = None
    vram_total_mb: float | None = None
    ram_used_mb: float | None = None
    ram_total_mb: float | None = None
    idle_timeout_minutes: int = 15
    idle_seconds_remaining: int | None = None
    stage_message: str | None = None
    stage_progress: float | None = None
    usage: UsageInfo = Field(default_factory=UsageInfo)
    last_error: str | None = None
    sessions: dict[str, RuntimeSessionStatus] = Field(default_factory=dict)
    active_vm_count: int = 0
    max_concurrent_vms: int = 3
    vm_mode: VMMode = "shared_vm"


class RuntimeStartRequest(BaseModel):
    model_id: str
    conversation_id: str = "default"
    use_drive_cache: bool = True


class RuntimeSwitchRequest(BaseModel):
    model_id: str
    conversation_id: str = "default"
    use_drive_cache: bool = True


class RuntimeStopRequest(BaseModel):
    conversation_id: str | None = None
    all: bool = False


class DriveAuthCompleteRequest(BaseModel):
    conversation_id: str | None = None
    skip_drive: bool = False


class MediaAssetOut(BaseModel):
    id: str
    role: Literal["input", "output"]
    mime_type: str
    url: str
    width: int | None = None
    height: int | None = None
    size_bytes: int
    created_at: str
    # Set on an image that is a frame grabbed from a video (models get the frame, not the video).
    source_video_id: str | None = None


class ArtifactOut(MediaAssetOut):
    """A media asset enriched with origin metadata for the Artifacts gallery."""

    category: Literal["uploaded", "generated"]
    conversation_id: str | None = None
    conversation_title: str | None = None
    conversation_exists: bool = False
    model_id: str | None = None
    prompt: str | None = None
    seed: int | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    linked_message_count: int = 0


class MessageOut(BaseModel):
    id: str
    conversation_id: str
    role: Literal["user", "assistant", "system"]
    model_id: str
    content: str
    params: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)
    media: list[MediaAssetOut] = Field(default_factory=list)
    created_at: str


class ConversationCreate(BaseModel):
    model_id: str
    title: str = "New Conversation"
    system_prompt: str | None = None


class ConversationUpdate(BaseModel):
    title: str | None = None
    model_id: str | None = None
    system_prompt: str | None = None


class ConversationOut(BaseModel):
    id: str
    title: str
    model_id: str
    system_prompt: str | None = None
    created_at: str
    updated_at: str
    messages: list[MessageOut] | None = None


class SendMessageRequest(BaseModel):
    model_id: str | None = None
    content: str = ""
    input_media_ids: list[str] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict)
    use_drive_cache: bool = True
    # When set, the referenced user message and everything after it are replaced
    # by this request (edit-and-rerun / regenerate).
    edit_message_id: str | None = None


class CachedModelEntry(BaseModel):
    model_id: str
    drive_bytes: int = 0
    nvme_bytes: int = 0
    drive_cached: bool = False
    nvme_staged: bool = False


class DriveCacheStatus(BaseModel):
    available: bool = False
    drive_mounted: bool = False
    drive_free_gb: float | None = None
    drive_total_gb: float | None = None
    nvme_free_gb: float | None = None
    models: list[CachedModelEntry] = Field(default_factory=list)
    wheelhouses: list[str] = Field(default_factory=list)
    binaries: list[str] = Field(default_factory=list)
    note: str | None = None


class SettingsOut(BaseModel):
    idle_timeout_minutes: int = 15
    cu_alert_threshold: float | None = None
    prefer_drive_cache: bool = True
    default_model_id: str | None = None
    max_concurrent_vms: int = 3
    vm_mode: VMMode = "shared_vm"
    allow_gpu_fallback: bool = True
    # Lets MCP-connected AI agents boot/stop Colab GPUs (which spend compute units). Off by default.
    agent_gpu_control: bool = False
    hf_token_configured: bool = False


class SettingsPatch(BaseModel):
    idle_timeout_minutes: int | None = Field(default=None, ge=1, le=240)
    cu_alert_threshold: float | None = Field(default=None, ge=0.0)
    prefer_drive_cache: bool | None = None
    default_model_id: str | None = None
    max_concurrent_vms: int | None = Field(default=None, ge=1, le=5)
    vm_mode: VMMode | None = None
    allow_gpu_fallback: bool | None = None
    agent_gpu_control: bool | None = None
