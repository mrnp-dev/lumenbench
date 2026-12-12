"""Declarative model registry loader, validator, and atomic YAML writer."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

from app.hf_tasks import PIPELINE_TASKS
from app.schemas import (
    ModelCapabilities,
    ModelConfig,
    ModelCreateRequest,
    ModelRegistryFile,
    ModelUpdateRequest,
    RegistryPolicy,
)


class RegistryValidationError(ValueError):
    """Raised when a model or policy violates registry or GPU guardrails."""


def default_capabilities_for_adapter(
    adapter: str, modality: str, task: str | None = None
) -> ModelCapabilities:
    if modality == "task_pipeline":
        io = PIPELINE_TASKS.get(task or "") or {"inputs": [], "outputs": ["text"]}
        return ModelCapabilities(
            supports_streaming=False,
            supports_progress_steps=False,
            supports_images_in="image" in io["inputs"],
            max_images_in=(4 if task == "image-text-to-text" else 1) if "image" in io["inputs"] else 0,
            supports_audio_in="audio" in io["inputs"],
            supports_images_out="image" in io["outputs"],
            supports_audio_out="audio" in io["outputs"],
            supports_system_prompt=False,
        )
    if adapter == "wan_i2v" or modality == "image_to_video":
        return ModelCapabilities(
            supports_streaming=False,
            supports_progress_steps=True,
            supports_images_in=True,
            max_images_in=1,
            supports_images_out=False,
            supports_video_out=True,
            supports_system_prompt=False,
        )
    if adapter == "qwen_image_edit" or modality == "image_edit":
        return ModelCapabilities(
            supports_streaming=False,
            supports_progress_steps=True,
            supports_images_in=True,
            max_images_in=4,
            supports_images_out=True,
            supports_system_prompt=False,
        )
    return ModelCapabilities(
        supports_streaming=True,
        supports_progress_steps=False,
        supports_images_in=(modality == "multimodal_chat"),
        max_images_in=4 if modality == "multimodal_chat" else 0,
        supports_images_out=False,
        supports_system_prompt=True,
    )


def validate_gpu_policy(gpu: str, policy: RegistryPolicy) -> str:
    """Validate GPU against policy allowlist and blocked list.

    Prevents silent fallback to A100 in `colab new` if an unknown GPU string is passed.
    """
    normalized = gpu.strip().upper()
    if normalized in policy.blocked_gpus:
        raise RegistryValidationError(
            f"GPU '{normalized}' is hard-blocked by registry policy ({policy.blocked_gpus})."
        )
    if normalized not in policy.allowed_gpus:
        raise RegistryValidationError(
            f"GPU '{normalized}' is not in allowed_gpus ({policy.allowed_gpus})."
        )
    return normalized


def ensure_registry_file(path: Path, template: Path, legacy: Path | None = None) -> str | None:
    """Create the user registry on first run. Returns how it was created, or None if it existed.

    Prefers an existing legacy registry (older checkouts kept it in models/), else the template.
    """
    if path.exists():
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    source = legacy if legacy is not None and legacy.exists() else template
    path.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    return "migrated" if source is legacy else "created"


class ModelRegistry:
    """Thread-safe / single-process manager for `models/registry.yaml`."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._data = ModelRegistryFile()
        self.reload()

    def reload(self) -> ModelRegistryFile:
        if not self.path.exists():
            raise FileNotFoundError(f"Model registry file not found: {self.path}")
        raw = yaml.safe_load(self.path.read_text(encoding="utf-8")) or {}
        registry = ModelRegistryFile.model_validate(raw)
        self._validate_all(registry)
        self._data = registry
        return self._data

    def _validate_all(self, registry: ModelRegistryFile) -> None:
        overlap = set(registry.policy.allowed_gpus) & set(registry.policy.blocked_gpus)
        if overlap:
            raise RegistryValidationError(
                f"GPUs cannot be both allowed and blocked: {sorted(overlap)}"
            )
        seen_ids: set[str] = set()
        for m in registry.models:
            if m.id in seen_ids:
                raise RegistryValidationError(f"Duplicate model id: '{m.id}'")
            seen_ids.add(m.id)
            validate_gpu_policy(m.gpu, registry.policy)
            for fg in m.fallback_gpus:
                validate_gpu_policy(fg, registry.policy)

    @property
    def policy(self) -> RegistryPolicy:
        return self._data.policy

    def list_models(self) -> list[ModelConfig]:
        return list(self._data.models)

    def get_model(self, model_id: str) -> ModelConfig | None:
        for m in self._data.models:
            if m.id == model_id:
                return m
        return None

    def require_model(self, model_id: str) -> ModelConfig:
        model = self.get_model(model_id)
        if model is None:
            raise KeyError(f"Unknown model_id: '{model_id}'")
        return model

    def _build_model(self, req: ModelCreateRequest) -> ModelConfig:
        gpu = validate_gpu_policy(req.gpu, self._data.policy)
        fallback_gpus = [validate_gpu_policy(fg, self._data.policy) for fg in req.fallback_gpus]
        caps = req.capabilities or default_capabilities_for_adapter(req.adapter, req.modality, req.task)
        data = req.model_dump(exclude={"capabilities"})
        data.update(gpu=gpu, fallback_gpus=fallback_gpus, capabilities=caps.model_dump())
        return ModelConfig.model_validate(data)

    def replace_model(self, model_id: str, req: ModelCreateRequest) -> ModelConfig:
        """Full edit of an existing model (the id stays the same)."""
        if req.id != model_id:
            raise RegistryValidationError("Changing a model's id isn't supported; duplicate it instead.")
        updated = self._data.model_copy(deep=True)
        idx = next((i for i, m in enumerate(updated.models) if m.id == model_id), None)
        if idx is None:
            raise KeyError(f"Unknown model_id: '{model_id}'")
        model = self._build_model(req)
        updated.models[idx] = model
        self._save(updated)
        self._data = updated
        return model

    def add_model(self, req: ModelCreateRequest) -> ModelConfig:
        if self.get_model(req.id) is not None:
            raise RegistryValidationError(f"Model id '{req.id}' already exists.")
        gpu = validate_gpu_policy(req.gpu, self._data.policy)
        fallback_gpus = [
            validate_gpu_policy(fg, self._data.policy) for fg in req.fallback_gpus
        ]
        caps = req.capabilities or default_capabilities_for_adapter(req.adapter, req.modality, req.task)
        model = ModelConfig(
            id=req.id,
            name=req.name,
            description=req.description,
            adapter=req.adapter,
            modality=req.modality,
            task=req.task,
            tags=req.tags,
            gpu=gpu,
            fallback_gpus=fallback_gpus,
            high_mem=req.high_mem,
            quantization=req.quantization,
            estimated_vram_gb=req.estimated_vram_gb,
            estimated_disk_gb=req.estimated_disk_gb,
            source=req.source,
            runtime_args=req.runtime_args,
            gpu_runtime_overrides=req.gpu_runtime_overrides,
            defaults=req.defaults,
            capabilities=caps,
        )
        updated = self._data.model_copy(deep=True)
        updated.models.append(model)
        self._save(updated)
        self._data = updated
        return model

    def update_model(self, model_id: str, patch: ModelUpdateRequest) -> ModelConfig:
        updated = self._data.model_copy(deep=True)
        target_idx = next((i for i, m in enumerate(updated.models) if m.id == model_id), None)
        if target_idx is None:
            raise KeyError(f"Unknown model_id: '{model_id}'")

        current = updated.models[target_idx].model_dump()
        patch_data = patch.model_dump(exclude_none=True)
        if "gpu" in patch_data:
            patch_data["gpu"] = validate_gpu_policy(patch_data["gpu"], updated.policy)
        if "fallback_gpus" in patch_data:
            patch_data["fallback_gpus"] = [
                validate_gpu_policy(fg, updated.policy) for fg in patch_data["fallback_gpus"]
            ]
        current.update(patch_data)
        new_model = ModelConfig.model_validate(current)
        updated.models[target_idx] = new_model
        self._save(updated)
        self._data = updated
        return new_model

    def delete_model(self, model_id: str) -> None:
        updated = self._data.model_copy(deep=True)
        remaining = [m for m in updated.models if m.id != model_id]
        if len(remaining) == len(updated.models):
            raise KeyError(f"Unknown model_id: '{model_id}'")
        updated.models = remaining
        self._save(updated)
        self._data = updated

    def _save(self, registry: ModelRegistryFile) -> None:
        self._validate_all(registry)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = registry.model_dump(mode="json")
        rendered = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
        tmp_path = self.path.with_suffix(".yaml.tmp")
        tmp_path.write_text(rendered, encoding="utf-8")
        os.replace(tmp_path, self.path)
