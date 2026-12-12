"""Deterministic mock adapter for offline integration testing (0 GPU/CU)."""

from __future__ import annotations

import asyncio
import base64
import io
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from worker.base import AdapterVRAMInfo, BaseModelAdapter, ProgressCallback, SystemRequirements


class MockEchoAdapter(BaseModelAdapter):
    adapter_id = "mock_echo"

    def __init__(self) -> None:
        self._loaded = False
        self._model_id: str | None = None
        self._cancelled = False

    def system_requirements(self, model_cfg: dict[str, Any]) -> SystemRequirements:
        return SystemRequirements(
            python_packages=[],
            needs_llama_server_bin=False,
            wheelhouse_key="mock_echo",
        )

    async def stage_assets(
        self,
        model_cfg: dict[str, Any],
        cache_mgr: Any,
        progress_cb: ProgressCallback,
        *,
        use_drive_cache: bool = True,
        hf_token: str | None = None,
    ) -> Path:
        await progress_cb(f"Mock staged {model_cfg['id']}", 1.0)
        return cache_mgr.model_nvme_dir(model_cfg["id"])

    async def load(
        self,
        model_cfg: dict[str, Any],
        staged_dir: Path,
        progress_cb: ProgressCallback,
    ) -> None:
        await progress_cb(f"Mock loaded {model_cfg['id']}", 1.0)
        self._loaded = True
        self._model_id = model_cfg["id"]
        self._video = model_cfg.get("modality") == "image_to_video"
        self._task = model_cfg.get("task")

    async def infer(self, payload: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        self._cancelled = False
        if "inputs" in payload:  # /infer/task: a Hugging Face task model
            attachments = payload.get("inputs") or []
            yield {"type": "progress", "step": 1, "total_steps": 1, "percent": 100}
            if self._task in ("text-to-speech", "text-to-audio"):
                import struct
                import wave

                buf = io.BytesIO()
                with wave.open(buf, "wb") as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(8000)
                    w.writeframes(struct.pack("<800h", *([0] * 800)))
                yield {"type": "audio", "data_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
                       "mime_type": "audio/wav", "sampling_rate": 8000}
            reply = f"Mock {self._task} ({self._model_id}): {payload.get('prompt', '')} [{len(attachments)} attachment(s)]"
            yield {"type": "token", "text": reply}
            yield {"type": "done", "text": reply}
            return
        if "prompt" in payload:
            steps = int((payload.get("params") or {}).get("num_inference_steps", 4))
            steps = max(1, min(steps, 5))
            for s in range(1, steps + 1):
                if self._cancelled:
                    yield {"type": "error", "code": "CANCELLED", "message": "Cancelled", "recoverable": True}
                    return
                await asyncio.sleep(0.01)
                yield {
                    "type": "progress",
                    "step": s,
                    "total_steps": steps,
                    "percent": int(s * 100 / steps),
                }

            if getattr(self, "_video", False):
                # Minimal MP4-shaped payload (ftyp box) so the gateway's video path is exercised.
                fake_mp4 = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64
                yield {
                    "type": "video",
                    "data_b64": base64.b64encode(fake_mp4).decode("ascii"),
                    "mime_type": "video/mp4",
                    "width": 64,
                    "height": 64,
                    "num_frames": 17,
                    "fps": 16,
                    "seed": 7,
                }
                yield {"type": "done", "text": ""}
                return

            img = Image.new("RGB", (64, 64), color=(32, 80, 140))
            draw = ImageDraw.Draw(img)
            draw.rectangle([8, 8, 56, 56], outline=(240, 200, 80), width=3)
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            yield {
                "type": "image",
                "data_b64": b64,
                "mime_type": "image/png",
                "width": 64,
                "height": 64,
                "seed": 42,
            }
            yield {"type": "done", "text": f"Mock edited ({self._model_id}): {payload['prompt']}"}
            return

        messages = payload.get("messages") or []
        last_text = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                content = m.get("content")
                if isinstance(content, str):
                    last_text = content
                elif isinstance(content, list):
                    last_text = " ".join(
                        p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"
                    )
                break
        reply = f"Mock reply ({self._model_id}): {last_text}".strip()
        for word in reply.split(" "):
            if self._cancelled:
                return
            await asyncio.sleep(0.005)
            yield {"type": "token", "text": word + " "}
        yield {"type": "done", "text": reply}

    async def cancel(self) -> None:
        self._cancelled = True

    async def unload(self) -> None:
        self._loaded = False
        self._model_id = None

    def vram_usage(self) -> AdapterVRAMInfo:
        return AdapterVRAMInfo(
            loaded=self._loaded,
            vram_allocated_mb=128.0 if self._loaded else 0.0,
            vram_reserved_mb=256.0 if self._loaded else 0.0,
        )
