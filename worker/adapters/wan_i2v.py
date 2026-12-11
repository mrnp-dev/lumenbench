"""Diffusers adapter for Wan 2.2 I2V A14B (GGUF experts + LoRAs) -> MP4."""

from __future__ import annotations

import asyncio
import base64
import gc
import inspect
import io
import logging
import math
import random
import tempfile
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from PIL import Image

from worker.adapters.lora_controls import adapter_weights
from worker.base import AdapterVRAMInfo, BaseModelAdapter, ProgressCallback, SystemRequirements

logger = logging.getLogger(__name__)

# Wan 2.2 is a two-expert MoE: the high-noise expert handles early steps, the low-noise one the rest.
EXPERTS = {"transformer": "high", "transformer_2": "low"}


class WanI2VAdapter(BaseModelAdapter):
    adapter_id = "wan_i2v"

    def __init__(self) -> None:
        self._pipe: Any = None
        self._model_id: str | None = None
        self._cancelled = False
        self._lora_cfgs: list[tuple[str, dict[str, Any]]] = []
        self._diagnostics: list[str] = []

    def system_requirements(self, model_cfg: dict[str, Any]) -> SystemRequirements:
        return SystemRequirements(
            python_packages=[
                "diffusers>=0.37.0",  # Wan 2.2 MoE, GGUF single-file, load_into_transformer_2
                "transformers>=4.46.0",
                "accelerate>=1.0.0",
                "peft>=0.13.0",
                "gguf>=0.10.0",
                "ftfy>=6.1.0",  # Wan prompt cleaning
                "imageio>=2.34.0",
                "imageio-ffmpeg>=0.5.1",  # H.264 MP4 that browsers can play
                "safetensors>=0.4.5",
                "pillow>=10.4.0",
            ],
            needs_llama_server_bin=False,
            wheelhouse_key="wan_i2v",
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

    async def load(self, model_cfg: dict[str, Any], staged_dir: Path, progress_cb: ProgressCallback) -> None:
        await self.unload()
        await progress_cb("Initializing WanImageToVideoPipeline (GGUF experts)...", 0.3)

        def _load_sync() -> None:
            import torch
            from diffusers import GGUFQuantizationConfig, WanImageToVideoPipeline, WanTransformer3DModel

            runtime_args = model_cfg.get("runtime_args") or {}
            torch_dtype = getattr(torch, runtime_args.get("torch_dtype", "bfloat16"), torch.bfloat16)
            if torch_dtype == torch.bfloat16 and torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
                torch_dtype = torch.float16
            base_dir = staged_dir / "base"
            gguf_dir = staged_dir / "components" / "gguf"

            diagnostics: list[str] = [_package_versions_line()]
            experts: dict[str, Any] = {}
            for attr, tag in EXPERTS.items():
                path = _find_expert_gguf(gguf_dir, tag)
                experts[attr] = WanTransformer3DModel.from_single_file(
                    str(path),
                    quantization_config=GGUFQuantizationConfig(compute_dtype=torch_dtype),
                    config=str(base_dir),
                    subfolder=attr,
                    torch_dtype=torch_dtype,
                )
                diagnostics.append(f"{attr} ({tag}-noise expert): {path.name}")

            pipe = WanImageToVideoPipeline.from_pretrained(str(base_dir), torch_dtype=torch_dtype, **experts)

            loaded = self._load_loras(pipe, model_cfg, staged_dir)
            self._lora_cfgs = loaded
            diagnostics.append(f"loras={[name for name, _ in loaded] or 'none'}")

            # Two 14B experts + UMT5-XXL do not fit 22 GB together; offload keeps one on the GPU.
            if runtime_args.get("enable_cpu_offload", True):
                pipe.enable_model_cpu_offload()
            else:
                pipe.to("cuda")
            if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling") and runtime_args.get("enable_vae_tiling"):
                pipe.vae.enable_tiling()
            pipe.set_progress_bar_config(disable=True)
            diagnostics.append(
                f"dtype={str(torch_dtype).replace('torch.', '')} "
                f"cpu_offload={bool(runtime_args.get('enable_cpu_offload', True))} "
                f"boundary_ratio={getattr(pipe.config, 'boundary_ratio', None)}"
            )

            self._pipe = pipe
            self._model_id = model_cfg["id"]
            self._diagnostics = diagnostics

        await asyncio.to_thread(_load_sync)
        await progress_cb("WanImageToVideoPipeline loaded.", 1.0)

    @staticmethod
    def _load_loras(pipe: Any, model_cfg: dict[str, Any], staged_dir: Path) -> list[tuple[str, dict[str, Any]]]:
        loaded: list[tuple[str, dict[str, Any]]] = []
        for idx, lora in enumerate((model_cfg.get("source") or {}).get("loras") or []):
            lora_id = lora.get("id") or f"lora_{idx}"
            lora_dir = staged_dir / "loras" / lora_id
            if not lora_dir.exists():
                continue
            weight_name = lora.get("weight_name")
            if not weight_name:
                candidates = sorted(lora_dir.rglob("*.safetensors"))
                if not candidates:
                    continue
                weight_name = str(candidates[0].relative_to(lora_dir))
            target = lora.get("target") or "transformer"
            kwargs: dict[str, Any] = {"weight_name": weight_name, "adapter_name": lora_id}
            if target == "transformer_2":
                kwargs["load_into_transformer_2"] = True
            pipe.load_lora_weights(str(lora_dir), **kwargs)
            loaded.append((lora_id, lora))
        return loaded

    def diagnostics(self) -> list[str]:
        return list(self._diagnostics)

    async def infer(self, payload: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        if self._pipe is None:
            yield {"type": "error", "code": "NOT_LOADED", "message": "Pipeline not loaded.", "recoverable": True}
            return
        raw_images = payload.get("images") or []
        if not raw_images:
            yield {
                "type": "error",
                "code": "MISSING_INPUT_IMAGE",
                "message": "Wan image-to-video needs a start image.",
                "recoverable": True,
            }
            return

        self._cancelled = False
        params = payload.get("params") or {}
        first = raw_images[0]
        raw_b64 = first["data_b64"] if isinstance(first, dict) else first
        start_image = Image.open(io.BytesIO(base64.b64decode(raw_b64))).convert("RGB")

        steps = int(params.get("num_inference_steps", 4))
        guidance = float(params.get("guidance_scale", 1.0))
        guidance_2 = float(params.get("guidance_scale_2", guidance))
        num_frames = _valid_num_frames(int(params.get("num_frames", 81)))
        fps = max(1, int(params.get("fps", 16)))
        max_area = int(params.get("max_area", 480 * 832))
        negative_prompt = str(params.get("negative_prompt", ""))
        lora_scale = float(params.get("lora_scale", 1.0))
        seed = int(params.get("seed", -1))
        if seed < 0:
            seed = random.randint(0, 2**31 - 1)

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

        def _run_pipeline() -> None:
            import torch

            try:
                mod = _spatial_multiple(self._pipe)
                width, height = _fit_dimensions(start_image.width, start_image.height, max_area, mod)
                image = start_image.resize((width, height), Image.LANCZOS)

                def _step_cb(pipe_obj: Any, step: int, timestep: Any, cb_kwargs: dict[str, Any]) -> dict[str, Any]:
                    if self._cancelled:
                        pipe_obj._interrupt = True
                    loop.call_soon_threadsafe(
                        queue.put_nowait,
                        {
                            "type": "progress",
                            "step": step + 1,
                            "total_steps": steps,
                            "percent": int(((step + 1) / max(1, steps)) * 100),
                        },
                    )
                    return cb_kwargs

                per_lora = adapter_weights(self._lora_cfgs, params, lora_scale)
                if per_lora is not None:
                    names, weights = per_lora
                    self._pipe.set_adapters(names, adapter_weights=weights)

                sig = inspect.signature(self._pipe.__call__).parameters
                call_kwargs: dict[str, Any] = {
                    "image": image,
                    "prompt": payload.get("prompt", ""),
                    "negative_prompt": negative_prompt,
                    "height": height,
                    "width": width,
                    "num_frames": num_frames,
                    "num_inference_steps": steps,
                    "guidance_scale": guidance,
                    "generator": torch.Generator(device="cpu").manual_seed(seed),
                }
                if "guidance_scale_2" in sig:
                    call_kwargs["guidance_scale_2"] = guidance_2
                if "callback_on_step_end" in sig:
                    call_kwargs["callback_on_step_end"] = _step_cb

                # no_grad, not inference_mode: CPU-offload hooks move weights inside this
                # block, and under inference_mode they become inference tensors. The next
                # request's set_adapters() then fails with "Setting requires_grad=True on
                # inference tensor outside InferenceMode is not allowed."
                with torch.no_grad():
                    result = self._pipe(**call_kwargs)

                if self._cancelled:
                    loop.call_soon_threadsafe(
                        queue.put_nowait,
                        {"type": "error", "code": "CANCELLED", "message": "Generation cancelled.", "recoverable": True},
                    )
                    return

                loop.call_soon_threadsafe(
                    queue.put_nowait,
                    {"type": "progress", "step": steps, "total_steps": steps, "percent": 100, "message": "Encoding MP4..."},
                )
                mp4 = encode_mp4(result.frames[0], fps)
                loop.call_soon_threadsafe(
                    queue.put_nowait,
                    {
                        "type": "video",
                        "data_b64": base64.b64encode(mp4).decode("ascii"),
                        "mime_type": "video/mp4",
                        "width": width,
                        "height": height,
                        "num_frames": num_frames,
                        "fps": fps,
                        "seed": seed,
                    },
                )
                loop.call_soon_threadsafe(queue.put_nowait, {"type": "done", "seed": seed, "text": ""})
            except Exception as exc:
                msg = str(exc)
                is_oom = "out of memory" in msg.lower()
                if is_oom:
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                loop.call_soon_threadsafe(
                    queue.put_nowait,
                    {
                        "type": "error",
                        "code": "VRAM_OOM" if is_oom else "INFERENCE_ERROR",
                        "message": msg,
                        "recoverable": True,
                    },
                )
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        task = asyncio.create_task(asyncio.to_thread(_run_pipeline))
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield item
        finally:
            await task

    async def cancel(self) -> None:
        self._cancelled = True
        if self._pipe is not None:
            self._pipe._interrupt = True

    async def unload(self) -> None:
        if self._pipe is not None:
            try:
                if self._lora_cfgs and hasattr(self._pipe, "unload_lora_weights"):
                    self._pipe.unload_lora_weights()
            except Exception:
                pass
            self._pipe = None
        self._lora_cfgs = []
        self._model_id = None
        self._diagnostics = []
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except ImportError:
            pass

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


def _find_expert_gguf(gguf_dir: Path, tag: str) -> Path:
    """Pick the HighNoise/LowNoise GGUF file for an expert."""
    want = "highnoise" if tag == "high" else "lownoise"
    matches = sorted(p for p in gguf_dir.rglob("*.gguf") if want in p.name.lower().replace("_", "").replace("-", ""))
    if not matches:
        raise FileNotFoundError(f"No {tag}-noise GGUF found under {gguf_dir}")
    return matches[0]


def _valid_num_frames(n: int) -> int:
    """Wan needs 4k+1 frames (VAE compresses time by 4)."""
    n = max(5, min(n, 121))
    return ((n - 1) // 4) * 4 + 1


def _spatial_multiple(pipe: Any) -> int:
    vae_scale = int(getattr(pipe, "vae_scale_factor_spatial", 8) or 8)
    patch = getattr(getattr(getattr(pipe, "transformer", None), "config", None), "patch_size", (1, 2, 2))
    return vae_scale * int(patch[1] if isinstance(patch, (list, tuple)) else 2)


def _fit_dimensions(src_w: int, src_h: int, max_area: int, mod: int) -> tuple[int, int]:
    """Keep the start image's aspect ratio within `max_area` pixels, snapped to `mod`."""
    aspect = src_h / max(1, src_w)
    height = max(mod, int(round(math.sqrt(max_area * aspect))) // mod * mod)
    width = max(mod, int(round(math.sqrt(max_area / aspect))) // mod * mod)
    return width, height


def encode_mp4(frames: Any, fps: int) -> bytes:
    """Encode frames (PIL images or float/uint8 arrays) as browser-playable H.264 MP4."""
    import imageio.v2 as imageio
    import numpy as np

    arrays = []
    for frame in frames:
        arr = np.asarray(frame)
        if arr.dtype != np.uint8:
            arr = (np.clip(arr, 0.0, 1.0) * 255).round().astype(np.uint8)
        arrays.append(arr)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "out.mp4"
        imageio.mimsave(
            str(out),
            arrays,
            fps=fps,
            codec="libx264",
            quality=8,
            pixelformat="yuv420p",
            macro_block_size=16,
        )
        return out.read_bytes()


def _package_versions_line() -> str:
    import importlib.metadata as md

    parts = []
    for pkg in ("diffusers", "transformers", "peft", "gguf", "torch"):
        try:
            parts.append(f"{pkg}={md.version(pkg)}")
        except md.PackageNotFoundError:
            parts.append(f"{pkg}=missing")
    return "Runtime packages: " + " ".join(parts)
