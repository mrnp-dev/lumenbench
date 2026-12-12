"""Generic adapter: runs a Hugging Face model through `transformers.pipeline(...)`.

One adapter covers most non-diffusers categories (speech recognition and synthesis, classification,
detection, segmentation, depth, captioning, summarisation, translation, embeddings, document and visual
question answering, safetensors text models, ...). The category comes from the model's `task`; what each one
needs and how its output is shown lives in `worker/pipeline_tasks.py`.
"""

from __future__ import annotations

import asyncio
import base64
import gc
import io
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from worker.base import AdapterVRAMInfo, BaseModelAdapter, ProgressCallback, SystemRequirements
from worker.pipeline_tasks import TASKS, TaskInputError, build_call, encode_wav, format_result


def _decode_inputs(items: list[dict[str, Any]]) -> tuple[list[Any], list[bytes]]:
    """Split attachments into PIL images and raw audio bytes."""
    from PIL import Image

    images: list[Any] = []
    audio: list[bytes] = []
    for item in items:
        raw = base64.b64decode(item["data_b64"])
        mime = str(item.get("mime_type", ""))
        if mime.startswith("image/"):
            images.append(Image.open(io.BytesIO(raw)).convert("RGB"))
        elif mime.startswith("audio/"):
            audio.append(raw)
        else:
            raise TaskInputError(f"This model can't use a {mime or 'unknown'} attachment; attach an image or audio file.")
    return images, audio


def _png_b64(image: Any) -> tuple[str, int, int]:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii"), image.width, image.height


class TransformersPipelineAdapter(BaseModelAdapter):
    adapter_id = "transformers_pipeline"

    def __init__(self) -> None:
        self._pipe: Any = None
        self._model_id: str | None = None
        self._task: str | None = None
        self._has_chat_template = False
        self._cancelled = False
        self._diagnostics: list[str] = []

    # ── Requirements and staging ──────────────────────────────────────────────

    def system_requirements(self, model_cfg: dict[str, Any]) -> SystemRequirements:
        return SystemRequirements(
            python_packages=[
                "transformers>=4.50.0",
                "accelerate>=1.0.0",
                "safetensors>=0.4.5",
                "sentencepiece>=0.2.0",
                "protobuf>=4.25.0",
                "timm>=1.0.0",  # backbones for detection / segmentation / depth models
                "pillow>=10.4.0",
            ],
            needs_llama_server_bin=False,
            wheelhouse_key="transformers_pipeline",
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
        reqs = self.system_requirements(model_cfg)
        await cache_mgr.ensure_python_deps(
            reqs.wheelhouse_key, reqs.python_packages, progress_cb, use_drive_cache=use_drive_cache
        )
        return await cache_mgr.stage_model(
            model_id=model_cfg["id"],
            source_cfg=model_cfg["source"],
            progress_cb=progress_cb,
            use_drive_cache=use_drive_cache,
            estimated_disk_gb=model_cfg.get("estimated_disk_gb"),
            hf_token=hf_token,
        )

    # ── Load / unload ─────────────────────────────────────────────────────────

    @staticmethod
    def resolve_task(model_cfg: dict[str, Any]) -> str:
        runtime_args = model_cfg.get("runtime_args") or {}
        task = str(runtime_args.get("pipeline_task") or model_cfg.get("task") or "")
        if task not in TASKS:
            known = ", ".join(sorted(TASKS))
            raise ValueError(
                f"The transformers pipeline runner doesn't support the category '{task or 'unset'}'. Supported: {known}."
            )
        return task

    def _make_pipeline(self, task: str, model_dir: Path, runtime_args: dict[str, Any]) -> Any:
        """Build the transformers pipeline. Separate from `load` so tests can replace it."""
        import torch
        from transformers import pipeline

        dtype_name = str(runtime_args.get("torch_dtype") or "auto")
        torch_dtype: Any = "auto" if dtype_name == "auto" else getattr(torch, dtype_name, "auto")
        has_cuda = torch.cuda.is_available()
        if torch_dtype is torch.bfloat16 and has_cuda and not torch.cuda.is_bf16_supported():
            torch_dtype = torch.float16  # T4
        kwargs: dict[str, Any] = {
            "model": str(model_dir),
            "torch_dtype": torch_dtype,
            "trust_remote_code": bool(runtime_args.get("trust_remote_code", False)),
        }
        if runtime_args.get("device_map"):
            kwargs["device_map"] = "auto"
        else:
            kwargs["device"] = 0 if has_cuda else -1
        if isinstance(runtime_args.get("model_kwargs"), dict):
            kwargs["model_kwargs"] = runtime_args["model_kwargs"]
        return pipeline(TASKS[task].pipeline, **kwargs)

    async def load(self, model_cfg: dict[str, Any], staged_dir: Path, progress_cb: ProgressCallback) -> None:
        await self.unload()
        task = self.resolve_task(model_cfg)
        await progress_cb(f"Loading {model_cfg.get('name', model_cfg['id'])} ({task})...", 0.3)
        model_dir = staged_dir / "base" if (staged_dir / "base").exists() else staged_dir
        runtime_args = model_cfg.get("runtime_args") or {}
        self._pipe = await asyncio.to_thread(self._make_pipeline, task, model_dir, runtime_args)
        self._task = task
        self._model_id = model_cfg["id"]
        tok = getattr(self._pipe, "tokenizer", None)
        self._has_chat_template = bool(getattr(tok, "chat_template", None))
        self._diagnostics = [f"pipeline `{TASKS[task].pipeline}` loaded from {model_dir.name}"]
        if runtime_args.get("trust_remote_code"):
            self._diagnostics.append("trust_remote_code is ON: this model's own Python code ran on the VM.")
        await progress_cb("Model loaded.", 1.0)

    async def unload(self) -> None:
        self._pipe = None
        self._model_id = None
        self._task = None
        self._diagnostics = []
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except ImportError:
            pass

    # ── Inference ─────────────────────────────────────────────────────────────

    async def infer(self, payload: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        self._cancelled = False
        if self._pipe is None or self._task is None:
            yield {"type": "error", "code": "NOT_LOADED", "message": "No model is loaded.", "recoverable": True}
            return
        task = self._task
        params = payload.get("params") or {}
        try:
            images, audio = _decode_inputs(payload.get("inputs") or [])
            args, kwargs = build_call(
                task,
                str(payload.get("prompt") or ""),
                images,
                audio,
                params,
                history=payload.get("history"),
                has_chat_template=self._has_chat_template,
            )
            yield {"type": "progress", "step": 0, "total_steps": 1, "percent": 0}
            raw = await asyncio.to_thread(self._pipe, *args, **kwargs)
            if self._cancelled:
                yield {"type": "error", "code": "CANCELLED", "message": "Cancelled", "recoverable": True}
                return
            result = format_result(task, raw, images)
        except TaskInputError as exc:
            yield {"type": "error", "code": "INVALID_INPUT", "message": str(exc), "recoverable": True}
            return
        except Exception as exc:
            message = str(exc)
            if exc.__class__.__name__ == "OutOfMemoryError":
                message = "Out of GPU memory. Try a smaller model, a shorter input, or CPU offload (device_map)."
                await self._free_cache()
            yield {"type": "error", "code": "INFERENCE_ERROR", "message": message, "recoverable": True}
            return

        yield {"type": "progress", "step": 1, "total_steps": 1, "percent": 100}
        for image in result.images:
            b64, w, h = _png_b64(image)
            yield {"type": "image", "data_b64": b64, "mime_type": "image/png", "width": w, "height": h, "seed": None}
        for samples, rate in result.audio:
            wav = encode_wav(samples, rate)
            yield {
                "type": "audio",
                "data_b64": base64.b64encode(wav).decode("ascii"),
                "mime_type": "audio/wav",
                "sampling_rate": rate,
            }
        if result.text:
            yield {"type": "token", "text": result.text}
        yield {"type": "done", "text": result.text}

    @staticmethod
    async def _free_cache() -> None:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    async def cancel(self) -> None:
        # A pipeline call can't be interrupted mid-flight; the result is dropped when it returns.
        self._cancelled = True

    def vram_usage(self) -> AdapterVRAMInfo:
        try:
            import torch

            if torch.cuda.is_available():
                return AdapterVRAMInfo(
                    loaded=self._pipe is not None,
                    vram_allocated_mb=round(torch.cuda.memory_allocated() / (1024 * 1024), 1),
                    vram_reserved_mb=round(torch.cuda.memory_reserved() / (1024 * 1024), 1),
                )
        except ImportError:
            pass
        return AdapterVRAMInfo(loaded=self._pipe is not None, vram_allocated_mb=0.0, vram_reserved_mb=0.0)

    def diagnostics(self) -> list[str]:
        return list(self._diagnostics)
