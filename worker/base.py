"""Base adapter interface contract for Lumen Bench."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel


ProgressCallback = Callable[[str, float | None], Awaitable[None]]


class SystemRequirements(BaseModel):
    python_packages: list[str]
    needs_llama_server_bin: bool = False
    wheelhouse_key: str


class AdapterVRAMInfo(BaseModel):
    loaded: bool
    vram_allocated_mb: float
    vram_reserved_mb: float
    process_pid: int | None = None


class BaseModelAdapter(ABC):
    """Unified interface for all Colab inference model adapters."""

    adapter_id: str

    @abstractmethod
    def system_requirements(self, model_cfg: dict[str, Any]) -> SystemRequirements:
        """Declare pip packages and binary dependencies needed on Colab VM."""

    @abstractmethod
    async def stage_assets(
        self,
        model_cfg: dict[str, Any],
        cache_mgr: Any,
        progress_cb: ProgressCallback,
        *,
        use_drive_cache: bool = True,
        hf_token: str | None = None,
    ) -> Path:
        """Ensure weights/LoRAs/GGUFs exist on Drive (if mounted) and are staged to VM NVMe."""

    @abstractmethod
    async def load(
        self,
        model_cfg: dict[str, Any],
        staged_dir: Path,
        progress_cb: ProgressCallback,
    ) -> None:
        """Load weights into GPU VRAM (and System RAM where applicable)."""

    @abstractmethod
    def infer(self, payload: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        """Yield structured events: progress, token, image, done, or error."""

    @abstractmethod
    async def cancel(self) -> None:
        """Abort active inference safely."""

    @abstractmethod
    async def unload(self) -> None:
        """Release all GPU VRAM, child processes, and pinned RAM."""

    @abstractmethod
    def vram_usage(self) -> AdapterVRAMInfo:
        """Return live memory telemetry."""

    def diagnostics(self) -> list[str]:
        """Human-readable notes from the last load (versions, warnings) for gateway logs."""
        return []
