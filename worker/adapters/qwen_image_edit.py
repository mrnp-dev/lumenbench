"""Diffusers adapter for Qwen Image Edit 2511 (NF4 / BF16 + LoRA)."""

from __future__ import annotations

import asyncio
import base64
import gc
import inspect
import io
import json
import logging
import random
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from PIL import Image

from worker.adapters.lora_controls import active_modes, adapter_weights
from worker.base import AdapterVRAMInfo, BaseModelAdapter, ProgressCallback, SystemRequirements


class QwenImageEditAdapter(BaseModelAdapter):
    adapter_id = "qwen_image_edit"

    def __init__(self) -> None:
        self._pipe: Any = None
        self._model_id: str | None = None
        self._cancelled = False
        self._has_lora = False
        self._diagnostics: list[str] = []
        self._lora_cfgs: list[tuple[str, dict[str, Any]]] = []
        self._base_scheduler_config: dict[str, Any] | None = None
        self._mode_scheduler_overrides: dict[str, dict[str, Any]] = {}
        self._scheduler_key: tuple[str, ...] = ()

    def system_requirements(self, model_cfg: dict[str, Any]) -> SystemRequirements:
        return SystemRequirements(
            python_packages=[
                # 0.37.0 adds `zero_cond_t`, which Qwen-Image-Edit-2511 checkpoints set.
                "diffusers>=0.37.0",
                "transformers>=4.46.0",
                "accelerate>=1.0.0",
                "bitsandbytes>=0.44.0",
                "peft>=0.13.0",
                "safetensors>=0.4.5",
                "pillow>=10.4.0",
            ],
            needs_llama_server_bin=False,
            wheelhouse_key="qwen_image_edit",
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
            reqs.wheelhouse_key,
            reqs.python_packages,
            progress_cb,
            use_drive_cache=use_drive_cache,
        )
        return await cache_mgr.stage_model(
            model_id=model_cfg["id"],
            source_cfg=model_cfg["source"],
            progress_cb=progress_cb,
            use_drive_cache=use_drive_cache,
            estimated_disk_gb=model_cfg.get("estimated_disk_gb"),
            hf_token=hf_token,
        )

    async def load(
        self,
        model_cfg: dict[str, Any],
        staged_dir: Path,
        progress_cb: ProgressCallback,
    ) -> None:
        await self.unload()
        await progress_cb("Initializing QwenImageEditPlusPipeline...", 0.3)

        def _load_sync() -> None:
            import torch
            from diffusers import BitsAndBytesConfig, QwenImageEditPlusPipeline

            runtime_args = model_cfg.get("runtime_args") or {}
            dtype_name = runtime_args.get("torch_dtype", "bfloat16")
            torch_dtype = getattr(torch, dtype_name, torch.bfloat16)

            has_cuda = torch.cuda.is_available()
            bf16_supported = bool(has_cuda and torch.cuda.is_bf16_supported())
            total_vram_gb = (
                torch.cuda.get_device_properties(0).total_memory / (1024**3)
                if has_cuda
                else 24.0
            )
            if torch_dtype == torch.bfloat16 and not bf16_supported:
                torch_dtype = torch.float16
            use_cpu_offload = bool(runtime_args.get("enable_cpu_offload")) or (
                has_cuda and total_vram_gb < 20.0
            )

            base_dir = staged_dir / "base"
            if not base_dir.exists():
                base_dir = staged_dir

            quant = (model_cfg.get("quantization") or "").lower()
            repo_id = (model_cfg.get("source") or {}).get("repo_id", "").lower()

            load_kwargs: dict[str, Any] = {
                "torch_dtype": torch_dtype,
            }
            # Pre-quantized bnb repos carry their own config; apply BitsAndBytesConfig only on raw BF16 repos
            if quant == "nf4" and "bnb" not in repo_id and "4bit" not in repo_id and "nf4" not in repo_id:
                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch_dtype,
                )

            diagnostics: list[str] = [_package_versions_line()]
            captured = _WarningCapture()
            watched = [logging.getLogger(n) for n in ("diffusers", "peft", "transformers")]
            for lg in watched:
                lg.addHandler(captured)

            try:
                transformer_src = staged_dir / "components" / "transformer"
                if transformer_src.exists():
                    load_kwargs["transformer"] = _load_component_transformer(
                        transformer_src,
                        staged_dir / "components" / "transformer-bf16",
                        torch_dtype=torch_dtype,
                        quantize_nf4=(quant == "nf4"),
                        skip_modules=runtime_args.get("quant_skip_modules") or [],
                        config_overrides=runtime_args.get("transformer_config_overrides") or {},
                        diagnostics=diagnostics,
                    )
                pipe = QwenImageEditPlusPipeline.from_pretrained(str(base_dir), **load_kwargs)
                sched_overrides = runtime_args.get("scheduler_overrides") or {}
                if sched_overrides:
                    pipe.scheduler = type(pipe.scheduler).from_config(
                        {**dict(pipe.scheduler.config), **sched_overrides}
                    )
                    diagnostics.append(f"scheduler overrides: {sched_overrides}")
                zero_cond_note = _check_zero_cond_t(base_dir, pipe)
                if zero_cond_note:
                    diagnostics.append(zero_cond_note)
                quant_note = _check_quant_skip_modules(base_dir)
                if quant_note:
                    diagnostics.append(quant_note)

                loaded_lora_names = self._load_loras(pipe, model_cfg, staged_dir)
                lora_cfgs_by_id = {
                    (lc.get("id") or f"lora_{i}"): lc
                    for i, lc in enumerate((model_cfg.get("source") or {}).get("loras") or [])
                }
                lora_cfgs = [(name, lora_cfgs_by_id.get(name, {})) for name in loaded_lora_names]
            finally:
                for lg in watched:
                    lg.removeHandler(captured)

            loaded_any_lora = bool(loaded_lora_names)
            tcfg = getattr(getattr(pipe, "transformer", None), "config", None)
            diagnostics.append(
                f"zero_cond_t={getattr(tcfg, 'zero_cond_t', None)} "
                f"dtype={str(torch_dtype).replace('torch.', '')} cpu_offload={use_cpu_offload} "
                f"vram_gb={total_vram_gb:.1f} loras={loaded_lora_names or 'none'}"
            )
            diagnostics.extend(captured.lines())

            if use_cpu_offload:
                pipe.enable_model_cpu_offload()
                if hasattr(pipe, "enable_vae_slicing"):
                    pipe.enable_vae_slicing()
            else:
                pipe.to("cuda")

            if runtime_args.get("enable_vae_tiling", True) and hasattr(pipe, "enable_vae_tiling"):
                pipe.enable_vae_tiling()

            pipe.set_progress_bar_config(disable=True)

            self._pipe = pipe
            self._has_lora = loaded_any_lora
            self._lora_cfgs = lora_cfgs
            self._base_scheduler_config = dict(pipe.scheduler.config) if hasattr(pipe, "scheduler") else None
            self._mode_scheduler_overrides = dict(runtime_args.get("mode_scheduler_overrides") or {})
            self._scheduler_key = ()
            self._model_id = model_cfg["id"]
            self._diagnostics = diagnostics

        await asyncio.to_thread(_load_sync)
        await progress_cb("QwenImageEditPlusPipeline loaded in VRAM.", 1.0)

    @staticmethod
    def _load_loras(pipe: Any, model_cfg: dict[str, Any], staged_dir: Path) -> list[str]:
        loaded: list[str] = []
        loras = (model_cfg.get("source") or {}).get("loras") or []
        for idx, lora in enumerate(loras):
            lora_id = lora.get("id") or f"lora_{idx}"
            lora_dir = staged_dir / "loras" / lora_id
            if not lora_dir.exists():
                continue
            weight_name = lora.get("weight_name")
            if not weight_name:
                candidates = sorted(lora_dir.glob("*.safetensors"))
                if candidates:
                    weight_name = candidates[0].name
            pipe.load_lora_weights(
                str(lora_dir),
                weight_name=weight_name,
                adapter_name=lora_id,
            )
            loaded.append(lora_id)
        return loaded

    def _adapter_weights(
        self, params: dict[str, Any], lora_scale: float
    ) -> tuple[list[str], list[float]] | None:
        """Per-LoRA weights when the registry declares controls; None keeps the legacy global scale."""
        return adapter_weights(self._lora_cfgs, params, lora_scale)

    def _apply_mode_scheduler(self, params: dict[str, Any]) -> None:
        """Swap scheduler config for active modes (e.g. Lightning needs shift = ln 3)."""
        if not self._mode_scheduler_overrides or self._base_scheduler_config is None:
            return
        active = active_modes(self._mode_scheduler_overrides, params)
        if active == self._scheduler_key:
            return
        cfg = dict(self._base_scheduler_config)
        for key in active:
            cfg.update(self._mode_scheduler_overrides[key])
        self._pipe.scheduler = type(self._pipe.scheduler).from_config(cfg)
        self._scheduler_key = active

    def diagnostics(self) -> list[str]:
        return list(self._diagnostics)

    async def infer(self, payload: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        if self._pipe is None:
            yield {"type": "error", "code": "NOT_LOADED", "message": "Pipeline not loaded.", "recoverable": True}
            return

        self._cancelled = False
        params = payload.get("params") or {}
        prompt = payload.get("prompt", "")
        raw_images = payload.get("images") or []
        pil_images: list[Image.Image] = []
        for item in raw_images:
            raw_b64 = item["data_b64"] if isinstance(item, dict) else item
            img_bytes = base64.b64decode(raw_b64)
            pil_images.append(Image.open(io.BytesIO(img_bytes)).convert("RGB"))

        if not pil_images:
            yield {
                "type": "error",
                "code": "MISSING_INPUT_IMAGE",
                "message": "Qwen Image Edit requires at least 1 input image.",
                "recoverable": True,
            }
            return

        steps = int(params.get("num_inference_steps", 40))
        true_cfg_scale = float(params.get("true_cfg_scale", 4.0))
        guidance_scale = float(params.get("guidance_scale", 1.0))
        negative_prompt = str(params.get("negative_prompt", " "))
        lora_scale = float(params.get("lora_scale", 1.0))
        seed = int(params.get("seed", -1))
        if seed < 0:
            seed = random.randint(0, 2**31 - 1)

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

        def _run_pipeline() -> None:
            import torch

            try:
                generator = torch.Generator(device="cpu").manual_seed(seed)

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
                    if step + 1 >= steps and torch.cuda.is_available():
                        # Last denoising step: hand cached blocks back before the VAE decode,
                        # which otherwise OOMs on an L4 with the whole pipeline resident.
                        torch.cuda.empty_cache()
                    return cb_kwargs

                sig_params = inspect.signature(self._pipe.__call__).parameters
                call_kwargs: dict[str, Any] = {
                    "image": pil_images if len(pil_images) > 1 else pil_images[0],
                    "prompt": prompt,
                    "negative_prompt": negative_prompt,
                    "num_inference_steps": steps,
                    "true_cfg_scale": true_cfg_scale,
                    "guidance_scale": guidance_scale,
                    "num_images_per_prompt": 1,
                    "generator": generator,
                }
                if "callback_on_step_end" in sig_params:
                    call_kwargs["callback_on_step_end"] = _step_cb
                self._apply_mode_scheduler(params)
                per_lora = self._adapter_weights(params, lora_scale)
                if per_lora is not None:
                    names, weights = per_lora
                    self._pipe.set_adapters(names, adapter_weights=weights)
                elif self._has_lora:
                    if "attention_kwargs" in sig_params:
                        call_kwargs["attention_kwargs"] = {"scale": lora_scale}
                    elif "joint_attention_kwargs" in sig_params:
                        call_kwargs["joint_attention_kwargs"] = {"scale": lora_scale}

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

                out_img: Image.Image = result.images[0]
                buf = io.BytesIO()
                out_img.save(buf, format="PNG")
                out_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                loop.call_soon_threadsafe(
                    queue.put_nowait,
                    {
                        "type": "image",
                        "data_b64": out_b64,
                        "mime_type": "image/png",
                        "width": out_img.width,
                        "height": out_img.height,
                        "seed": seed,
                    },
                )
                loop.call_soon_threadsafe(
                    queue.put_nowait,
                    {"type": "done", "seed": seed, "text": ""},
                )
            except Exception as exc:
                msg = str(exc)
                is_oom = "out of memory" in msg.lower()
                code = "VRAM_OOM" if is_oom else "INFERENCE_ERROR"
                if is_oom:
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                loop.call_soon_threadsafe(
                    queue.put_nowait,
                    {
                        "type": "error",
                        "code": code,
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
                if self._has_lora and hasattr(self._pipe, "unload_lora_weights"):
                    self._pipe.unload_lora_weights()
            except Exception:
                pass
            self._pipe = None
        self._has_lora = False
        self._model_id = None
        self._diagnostics = []
        self._lora_cfgs = []
        self._base_scheduler_config = None
        self._mode_scheduler_overrides = {}
        self._scheduler_key = ()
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
        return AdapterVRAMInfo(
            loaded=self._pipe is not None,
            vram_allocated_mb=0.0,
            vram_reserved_mb=0.0,
        )


class _WarningCapture(logging.Handler):
    """Collects WARNING+ records from diffusers/peft during load (e.g. ignored config
    keys or LoRA keys that did not match any module)."""

    def __init__(self, limit: int = 8) -> None:
        super().__init__(level=logging.WARNING)
        self._limit = limit
        self._lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        if len(self._lines) < self._limit:
            msg = record.getMessage().strip().replace("\n", " ")
            self._lines.append(f"WARNING ({record.name}): {msg[:400]}")

    def lines(self) -> list[str]:
        return list(self._lines)


def _package_versions_line() -> str:
    import importlib.metadata as md

    parts = []
    for pkg in ("diffusers", "transformers", "peft", "bitsandbytes", "torch"):
        try:
            parts.append(f"{pkg}={md.version(pkg)}")
        except md.PackageNotFoundError:
            parts.append(f"{pkg}=missing")
    return "Runtime packages: " + " ".join(parts)


def _check_zero_cond_t(base_dir: Path, pipe: Any) -> str | None:
    """Warn when the checkpoint needs `zero_cond_t` but the installed diffusers dropped it."""
    cfg_path = base_dir / "transformer" / "config.json"
    try:
        raw = json.loads(cfg_path.read_text())
    except (OSError, ValueError):
        return None
    if not raw.get("zero_cond_t"):
        return None
    transformer = getattr(pipe, "transformer", None)
    loaded_cfg = getattr(transformer, "config", None)
    supported = bool(getattr(loaded_cfg, "zero_cond_t", False)) if loaded_cfg is not None else None
    if supported is False:
        return (
            "WARNING: checkpoint sets zero_cond_t=true but the installed diffusers ignored it; "
            "outputs will be noisy. Upgrade to diffusers>=0.37.0."
        )
    if supported:
        return "zero_cond_t=true honoured by diffusers transformer."
    return None


def _check_quant_skip_modules(base_dir: Path) -> str | None:
    """Flag pre-quantized transformers that 4-bit-quantize every Linear layer.

    Qwen-Image's first block, timestep modulation (`img_mod`) and `proj_out` are
    precision-sensitive; quantizing them yields colourful mosaic noise at any step count.
    """
    cfg_path = base_dir / "transformer" / "config.json"
    try:
        qcfg = json.loads(cfg_path.read_text()).get("quantization_config") or {}
    except (OSError, ValueError):
        return None
    if not (qcfg.get("load_in_4bit") or qcfg.get("_load_in_4bit")):
        return None
    skipped = qcfg.get("llm_int8_skip_modules") or []
    if not skipped:
        return (
            "WARNING: transformer is 4-bit quantized with no llm_int8_skip_modules; sensitive "
            "layers (img_mod, proj_out) are quantized and outputs will be noisy. Use a checkpoint "
            "that keeps them in BF16 (e.g. ovedrive/Qwen-Image-Edit-2511-4bit)."
        )
    return f"transformer NF4 with {len(skipped)} module(s) kept in full precision."


def _load_component_transformer(
    src_dir: Path,
    bf16_dir: Path,
    *,
    torch_dtype: Any,
    quantize_nf4: bool,
    skip_modules: list[str],
    config_overrides: dict[str, Any],
    diagnostics: list[str],
) -> Any:
    """Load a standalone diffusers transformer (e.g. Rapid-AIO merges), NF4-quantizing on load.

    FP8 checkpoints are first upcast to `torch_dtype` on disk: diffusers deliberately skips the
    FP8 cast when a quantizer is active, which would hand raw FP8 tensors to bitsandbytes.
    """
    from diffusers import BitsAndBytesConfig, QwenImageTransformer2DModel

    load_dir = src_dir
    if _has_fp8_weights(src_dir):
        load_dir = _upcast_fp8_checkpoint(src_dir, bf16_dir, torch_dtype)
        diagnostics.append(f"Upcast FP8 transformer to {str(torch_dtype).replace('torch.', '')} for quantization.")

    kwargs: dict[str, Any] = {"torch_dtype": torch_dtype, **config_overrides}
    if quantize_nf4:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch_dtype,
            llm_int8_skip_modules=list(skip_modules) or None,
        )
        diagnostics.append(f"transformer NF4 on load with {len(skip_modules)} module(s) kept in full precision.")
    if config_overrides:
        diagnostics.append(f"transformer config overrides: {config_overrides}")
    return QwenImageTransformer2DModel.from_pretrained(str(load_dir), **kwargs)


def _safetensor_files(d: Path) -> list[Path]:
    return sorted(d.glob("*.safetensors"))


def _has_fp8_weights(d: Path) -> bool:
    from safetensors import safe_open

    files = _safetensor_files(d)
    if not files:
        return False
    with safe_open(str(files[0]), framework="pt") as sf:
        for key in list(sf.keys())[:8]:
            if str(sf.get_slice(key).get_dtype()).upper().startswith("F8"):  # e.g. "F8_E4M3"
                return True
    return False


def _upcast_fp8_checkpoint(src_dir: Path, dst_dir: Path, torch_dtype: Any) -> Path:
    """Write an upcast copy of every shard (one shard in RAM at a time). Reused while the marker matches."""
    import shutil

    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    marker = dst_dir / ".upcast_ok"
    tag = str(torch_dtype)
    if marker.exists() and marker.read_text().strip() == tag:
        return dst_dir
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True)
    for extra in src_dir.glob("*.json"):
        shutil.copy2(extra, dst_dir / extra.name)
    for shard in _safetensor_files(src_dir):
        out: dict[str, Any] = {}
        with safe_open(str(shard), framework="pt") as sf:
            for key in sf.keys():
                t = sf.get_tensor(key)
                out[key] = t.to(torch_dtype) if torch.is_floating_point(t) else t
        save_file(out, str(dst_dir / shard.name), metadata={"format": "pt"})
        del out
    marker.write_text(tag)
    return dst_dir
