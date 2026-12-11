"""Tests for ModelRegistry validation, GPU policy guardrails, and CRUD persistence."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from app.model_registry import ModelRegistry, RegistryValidationError
from app.schemas import ModelCreateRequest, ModelSource, ModelUpdateRequest


def test_shipped_registry_template_is_empty_and_blocks_a100() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    reg = ModelRegistry(repo_root / "models" / "registry.example.yaml")

    assert reg.list_models() == []  # no prepackaged models: users add their own
    assert {"L4", "G4", "T4"} <= set(reg.policy.allowed_gpus)
    assert "A100" in reg.policy.blocked_gpus
    assert "H100" in reg.policy.blocked_gpus


def test_first_run_creates_user_registry_and_migrates_legacy(tmp_path: Path) -> None:
    from app.model_registry import ensure_registry_file

    repo_root = Path(__file__).resolve().parents[2]
    template = repo_root / "models" / "registry.example.yaml"
    target = tmp_path / "data" / "registry.yaml"
    assert ensure_registry_file(target, template, tmp_path / "missing.yaml") == "created"
    assert ModelRegistry(target).list_models() == []
    assert ensure_registry_file(target, template) is None  # never overwrites the user's file

    legacy = tmp_path / "old_registry.yaml"
    legacy.write_text(template.read_text().replace("models: []", "models: []\n# legacy marker"))
    target2 = tmp_path / "data2" / "registry.yaml"
    assert ensure_registry_file(target2, template, legacy) == "migrated"
    assert "legacy marker" in target2.read_text()


def test_registry_rejects_a100_h100_and_unknown_gpu(tmp_path: Path) -> None:
    reg_file = tmp_path / "registry.yaml"
    reg_file.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "policy": {
                    "allowed_gpus": ["L4", "T4"],
                    "blocked_gpus": ["A100", "H100"],
                },
                "models": [],
            }
        ),
        encoding="utf-8",
    )
    reg = ModelRegistry(reg_file)

    for bad_gpu in ("A100", "a100", "H100", "G4", "BOGUS_GPU"):
        with pytest.raises(RegistryValidationError):
            reg.add_model(
                ModelCreateRequest(
                    id=f"test-{bad_gpu.lower().replace('_', '-')}",
                    name="Bad GPU Model",
                    adapter="llama_server",
                    modality="text_chat",
                    gpu=bad_gpu,
                    source=ModelSource(repo_id="org/repo"),
                )
            )


def test_registry_crud_persistence(tmp_path: Path) -> None:
    reg_file = tmp_path / "registry.yaml"
    reg_file.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "policy": {
                    "allowed_gpus": ["L4", "T4"],
                    "blocked_gpus": ["A100", "H100"],
                },
                "models": [],
            }
        ),
        encoding="utf-8",
    )
    reg = ModelRegistry(reg_file)
    created = reg.add_model(
        ModelCreateRequest(
            id="t4-small-llm",
            name="Small T4 LLM",
            adapter="llama_server",
            modality="text_chat",
            gpu="t4",
            source=ModelSource(repo_id="org/small-gguf"),
            defaults={"temperature": 0.6},
        )
    )
    assert created.gpu == "T4"
    assert created.capabilities.supports_streaming is True

    updated = reg.update_model("t4-small-llm", ModelUpdateRequest(name="Renamed T4 LLM"))
    assert updated.name == "Renamed T4 LLM"

    reloaded = ModelRegistry(reg_file)
    assert reloaded.require_model("t4-small-llm").name == "Renamed T4 LLM"

    reloaded.delete_model("t4-small-llm")
    assert reloaded.get_model("t4-small-llm") is None

    with pytest.raises(RegistryValidationError):
        reloaded.add_model(
            ModelCreateRequest(
                id="bad-fallback-model",
                name="Bad Fallback",
                adapter="llama_server",
                modality="text_chat",
                gpu="L4",
                fallback_gpus=["A100"],
                source=ModelSource(repo_id="org/repo"),
            )
        )
