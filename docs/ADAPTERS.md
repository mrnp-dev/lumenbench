# Model types (adapters) and how to add one

An **adapter** teaches the worker to run one family of models. Users add *models* (a repo, a quantization, LoRAs,
settings) of an existing family from the UI or an agent; adding a new *family* means writing an adapter.

## Supported families

| `adapter` | `modality` | Runs | Notes |
| --- | --- | --- | --- |
| `llama_server` | `text_chat`, `multimodal_chat` | Any GGUF chat model via llama.cpp's `llama-server` | `mmproj` enables images; `supports_video_in` sends videos as `input_video` (needs a video-capable build, built automatically) |
| `qwen_image_edit` | `image_edit` | Qwen-Image-Edit-style diffusers pipelines | 4-bit checkpoints that keep sensitive layers in BF16; LoRAs and a step-distillation toggle; optional replacement transformer component |
| `wan_i2v` | `image_to_video` | Wan 2.2 I2V A14B | Base diffusers repo for text encoder/VAE plus a `gguf` component with the two experts; per-expert LoRAs; MP4 output |
| `transformers_pipeline` | `task_pipeline` | Any Hugging Face transformers model in 24 categories via `transformers.pipeline` | The model's `task` selects the handler (`worker/pipeline_tasks.py`); takes image or audio attachments; returns text, images or audio. See [CATEGORIES.md](CATEGORIES.md) |

`GET /api/adapters` returns the exact fields each family reads (the web form and MCP server are built from it).

## Adding a family

1. **Worker adapter** (`worker/adapters/<name>.py`): subclass `BaseModelAdapter` (`worker/base.py`):
   - `system_requirements(model_cfg)`: Python packages to install on the VM (cached as wheels on Drive).
   - `stage_assets(...)`: usually `cache_mgr.ensure_python_deps(...)` then `cache_mgr.stage_model(...)`.
   - `load(model_cfg, staged_dir, progress_cb)` / `unload()`: put the model in VRAM / free it. Only one is ever loaded.
   - `infer(payload)`: async generator of events: `progress` (`step`, `total_steps`, `percent`), `token` (`text`),
     `image` or `video` (`data_b64`, `mime_type`, `width`, `height`, `seed`), then `done`, or `error` (`code`,
     `message`, `recoverable`).
   - `cancel()`, `vram_usage()`, and optionally `diagnostics()` (lines shown in the log after a load).
   - Run pipelines under `torch.no_grad()` (not `inference_mode`) and honour `lora_controls.adapter_weights`
     if your models use the LoRA toggles/sliders.
2. **Register it** in `worker/adapters/__init__.py` (`create_adapter`), and map the Hugging Face categories it
   runs to it in `RUNNERS` in `backend/app/hf_tasks.py` (see [CATEGORIES.md](CATEGORIES.md)).
3. **Describe it** in `backend/app/adapter_schemas.py` (`ADAPTERS`): label, modalities, source/runtime fields (keys must
   match what the adapter reads from `runtime_args`) and default params.
4. **Gateway wiring:** if it's a new modality, add it to the `modality` literals in `backend/app/schemas.py`, the
   default capabilities in `backend/app/model_registry.py`, and route its output in `backend/app/generation.py`.
5. **UI:** add modality-specific controls in `ParamsDrawer.tsx` / `Composer.tsx` if needed (`capabilities` already
   drives attachments, video input and the first-run screen).
6. **Tests and a template:** unit-test the adapter with a fake pipeline (see `worker/tests/test_worker_and_cache.py`),
   test through the gateway with the mock adapter, and add `models/templates/<name>.yaml` so users can start from it.

Keep tests free of real Colab, GPUs and downloads (`mock_echo` exists for that).
