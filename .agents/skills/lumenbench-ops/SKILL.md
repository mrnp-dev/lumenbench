---
name: lumenbench-ops
description: >-
  Operations and troubleshooting runbook for Lumen Bench: Colab CLI orchestration, SSH tunnels,
  worker bootstrap, model caching/staging, diffusers and llama.cpp adapters, LoRA controls, and
  how in-flight work survives tab reloads and gateway restarts. Use when debugging Colab/SSH
  problems, adding or fixing model adapters, or writing registry entries.
---

# Lumen Bench: Operations & Troubleshooting Runbook

## 1. Colab CLI and SSH
- **Use `colab ssh`, not `colab exec`, for remote work.** `colab exec` after `colab drivemount` can
  hang until timeout. The worker is bootstrapped by streaming a Python script over
  `colab ssh -s <session> -- /usr/bin/python3 -` (`ColabManager.exec_via_ssh`).
- **Colab allows one `colab ssh` per runtime.** The gateway's port-forward tunnel holds it, so any
  SSH exec (worker refresh, probes) must stop the tunnel first and reopen it after
  (`_bootstrap_worker_and_tunnel` does this). A second connection fails with HTTP 429.
- **Kill whole process groups.** `ssh -o ProxyCommand=...` and `colab ssh` fork children; killing
  only the leader leaves proxies connected to the VM until uploads stall. Spawn with
  `start_new_session=True`, stop with `app.proc_utils.terminate_process_group`.
- **Reconnects:** the reconcile loop reconnects a dropped tunnel only while a worker should be
  serving, and marks the session ERROR after 3 failed attempts in a row instead of looping.
- **Reuse before provisioning:** query `colab sessions` and reuse a matching
  `lumenbench-<slug>-<gpu>` VM; check `/content/drive/MyDrive` over SSH before starting a new
  interactive `drivemount`.

## 2. Gateway lifecycle
- `lumenbench start` runs without `--reload`; `lumenbench dev` adds `--reload --reload-dir app`, so
  any write under `backend/app` restarts the gateway. Do git/file work in a separate worktree while
  the user runs the app.
- **Re-attach on startup:** the orchestrator adopts this app's running VMs (read-only
  `colab sessions` + tunnel + worker `/health`). A loaded model goes straight to READY; a dead
  worker is re-bootstrapped on the same VM at the next load. A worker whose code hash differs is
  refreshed only when it is idle (no `op`, not `busy`).
- **In-flight work:** each chat request records a `pending_jobs` row and runs
  `app.generation.execute_generation` as a detached task (the HTTP stream only mirrors events), so a
  closed/reloaded tab never cancels it. The worker runs inference as buffered jobs keyed by
  `request_id` (`GET /jobs/{id}/events?after=N` replays; re-sending an id re-attaches). After a
  restart `resume_pending_generations` replays dispatched jobs, re-runs queued ones on re-attached
  VMs, and drops the rest without booting a VM. A stage/load in progress (`op` in `/health`) is
  resumed; `/models/load` of the already-loaded model is a no-op.
- **Stop** pre-empts a load in progress, cancels a running generation on the worker, never waits
  more than 30 s for the session, and skips unloading (the VM is destroyed anyway). A model switch
  pre-empts loads of other models but waits for a running generation.

## 3. Model staging and caches
- Staging downloads from Hugging Face first and falls back to the Google Drive copy; the VM keeps a
  local NVMe copy while it runs.
- Cache markers (`.staged_ok` on NVMe, `.cached_ok` on Drive) store a fingerprint of
  `repo_id`/`revision`/`allow_patterns`/LoRAs/components; changing any of them re-stages instead of
  serving stale weights. Copies go through a private temp dir and the marker is written last, so a
  half-copied model never looks staged; staging is serialized per model.
- Runtime Python packages are installed per adapter on demand. Libraries such as diffusers decide at
  import time whether optional packages (e.g. `gguf`) exist, so installing one after another
  adapter imported diffusers can leave it invisible; refresh those flags or load that model first
  on a fresh VM.

## 4. Diffusers adapters (image edit, image-to-video)
- **Quantized checkpoints:** 4-bit-quantizing *every* Linear (first/last transformer blocks,
  timestep modulation, `proj_out`) produces colourful mosaic noise at any step count. Prefer
  checkpoints whose `quantization_config.llm_int8_skip_modules` keeps those in BF16; the worker logs
  a warning when a 4-bit transformer has no skip modules.
- **Check config flags your diffusers version honours** (e.g. `zero_cond_t` for Qwen-Image-Edit
  2511 needs diffusers ≥ 0.37); the adapter logs package versions on every load.
- **FP8 checkpoints + bitsandbytes:** diffusers skips the FP8 cast when a quantizer is active, so
  FP8 transformers are upcast to BF16 on disk before NF4 quantization on load.
- **GGUF experts** (e.g. Wan 2.2's high/low-noise transformers) load with
  `WanTransformer3DModel.from_single_file(..., GGUFQuantizationConfig, config=<diffusers repo>,
  subfolder=transformer|transformer_2)`; always use model CPU offload on 24 GB GPUs.
- **Run pipelines under `torch.no_grad()`, not `torch.inference_mode()`:** with CPU offload,
  weights moved inside inference mode become inference tensors and the next `set_adapters()` fails.
- **Generator:** `torch.Generator(device="cpu")` works with quantized/offloaded pipelines.
- Video output is H.264 MP4 via imageio-ffmpeg (browser-playable), emitted as a `video` event.

## 5. LoRA controls and modes (registry)
- A LoRA may declare `scale_param` (request param for its weight, e.g. `lora_scale`),
  `toggle_param` (boolean switching between `scale` and 0, e.g. a step-distillation "Lightning"
  LoRA), `preset` / `preset_off` (params the UI applies when toggled on/off) and `target`
  (`transformer` or `transformer_2` for two-expert pipelines). When any LoRA declares controls the
  adapter calls `pipe.set_adapters(...)` per request instead of a global `attention_kwargs` scale.
- `runtime_args.mode_scheduler_overrides.<param>` swaps scheduler settings while that param is on
  (step-distilled LoRAs usually need their own scheduler shift).
- Step-distilled/merged checkpoints run at CFG 1; they ignore the negative prompt and follow
  instructions less strictly than the base model at CFG ~4.

## 6. llama.cpp chat models
- `llama-server` is built once per VM with CUDA (and cached on Drive). Models with
  `capabilities.supports_video_in` need a build with video input: the worker checks `--help` for
  `--video-fps` and rebuilds with `-DMTMD_VIDEO=ON -DLLAMA_SUBPROCESS=ON` when missing. Videos are
  sent as `{"type": "input_video", "input_video": {"data": <base64>}}`; ffmpeg on the VM decodes.
- Reasoning models spend `max_tokens` on hidden thinking; raise it if replies get cut off.

## 7. Safe verification and cleanup
- Offline (no compute units): `lumenbench test`, `cd frontend && npm run build`.
- Read-only live inspection: `lumenbench status` or `colab sessions`.
- Stop all VMs only when the user asks: UI **Stop All** or `lumenbench stop`.

## 8. MCP server (agent-driven setup)
- `backend/app/mcp_server.py` is a stdio MCP server built on the SDK's `MCPServer`; it is a thin client of the
  running gateway (`LUMENBENCH_URL`, default `http://127.0.0.1:8100`) and adds no policy of its own.
- `start_gpu` / `stop_gpu` check the `agent_gpu_control` setting (off by default) on every call; the other
  tools never touch Colab. `add_model` / `update_model` / `add_from_template` validate first and default to
  `dry_run=true`; `delete_model` needs `confirm=true`.
- Models carry a Hugging Face `task` (category) and free-form `tags`; `backend/app/hf_tasks.py` holds the catalog and
  `RUNNERS` (which categories have a worker adapter). `inspect_hf_repo` reports a repo's category; don't force a
  repo whose category has no runner into another model type; tell the user it isn't supported yet.
- Test with `mcp.Client(build_server(Gateway(..., transport=httpx.ASGITransport(app=app))))` (see
  `backend/tests/test_mcp_server.py`); never start a real GPU from tests.
