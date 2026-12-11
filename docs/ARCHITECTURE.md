# Architecture

```
 Browser (React UI, :5174)
        │  HTTP + SSE
        ▼
 Gateway (FastAPI, :8100)  ── SQLite + media files in data/
        │  `colab` CLI (provision, upload, ssh)        MCP server ──► Gateway API
        ▼
 SSH port-forward (127.0.0.1:8288–8337 ⇄ VM 127.0.0.1:8188), via `colab ssh --proxy-mode`
        ▼
 Worker (FastAPI, on the Colab VM)  ──►  adapter: diffusers pipeline | llama-server (llama.cpp)
        │
        └─ model cache: Hugging Face → VM disk (NVMe), with a copy on Google Drive
```

Nothing is exposed publicly: the gateway and UI bind to `127.0.0.1`, and the worker is reachable only through
the SSH tunnel.

## Components

| Part | Where | Role |
| --- | --- | --- |
| Web UI | `frontend/` | Chat, artifacts gallery, model editor, parameters, runtime bar |
| Gateway | `backend/app/` | REST/SSE API, SQLite, media store, Colab orchestration |
| Orchestrator | `backend/app/runtime_orchestrator.py` | VM lifecycle, tunnels, model load, re-attach, Stop |
| Generation runner | `backend/app/generation.py` | Runs one chat/image/video request; survives tab and gateway restarts |
| Model setup | `adapter_schemas.py`, `hf_inspect.py`, `templates_store.py`, `model_registry.py` | Schemas, Hugging Face inspection, validation, templates, registry file |
| MCP server | `backend/app/mcp_server.py` | Lets AI agents use the model setup API (see `docs/MCP.md`) |
| Worker | `worker/` | Runs on the VM: stages model files, loads one model, runs inference jobs |
| Adapters | `worker/adapters/` | `qwen_image_edit`, `wan_i2v`, `llama_server`, plus a mock for tests |

## VM sessions

Colab VMs are named `lumenbench-<slug>-<gpu>`; the app only ever adopts or stops VMs with that prefix.

- **Shared mode (default):** one VM (`lumenbench-default-<gpu>`) serves every chat; switching models hot-swaps
  inside it.
- **Multi-VM mode:** each conversation lazily owns its own VM, a local tunnel port, an idle watchdog and a
  transition lock (`ManagedSession`).
- **GPU policy** comes from the registry: only `allowed_gpus` can be requested; `A100`/`H100` are blocked.
  If the preferred GPU has no capacity (HTTP 503) the app retries, then falls back to the next GPU.
- **Idle watchdog** stops a VM after `default_idle_timeout_minutes` without activity.

States: `STOPPED → PROVISIONING → (AWAITING_DRIVE_AUTH) → BOOTSTRAPPING → IDLE_NO_MODEL → STAGING_MODEL →
LOADING_MODEL → READY ⇄ GENERATING`, plus `UNLOADING`, `STOPPING` and `ERROR`.

## Loading a model

`ensure_model_ready` (one at a time per session, under a transition lock):

1. Reuse a healthy VM, or `colab new` one (retry on 503, optional GPU fallback).
2. Mount Google Drive (interactive approval the first time; may be skipped).
3. Upload the worker as a tarball and start it over `colab ssh`. Colab allows **one `colab ssh` per VM**, so the
   gateway stops its tunnel around the bootstrap and reopens it afterwards.
4. Open the SSH tunnel and wait for the worker's `/health`.
5. `POST /models/stage`: install the adapter's Python packages, then fetch model files.
6. `POST /models/load`: build the pipeline / start `llama-server`. Only one model is ever in VRAM.

A model switch cancels a load of a different model that is still in progress, and waits for a running
generation. A worker whose code hash differs is refreshed only when idle.

## Model files and caches

- Files come from Hugging Face first, with the Google Drive copy as a fallback, onto the VM's local disk.
- A marker (`.staged_ok` / `.cached_ok`) stores a **fingerprint** of the source (repo, revision, patterns, LoRAs,
  components). Changing any of them re-stages instead of serving stale files.
- Copies go to a private temp directory and the marker is written last, so a half-copied model never looks
  staged; staging is serialized per model.
- Python wheels and the CUDA `llama-server` build are cached on Drive too.

## Surviving tab reloads and gateway restarts

- **Tabs:** `POST /api/conversations/{id}/messages` records a `pending_jobs` row and runs the request as a
  **detached task**; the HTTP stream only mirrors its events, so closing the tab never cancels work. Other tabs
  follow it through `/api/runtime/events` (`generation*` events).
- **Worker jobs:** inference runs on the VM as buffered jobs keyed by a request id. Re-sending the id re-attaches;
  `GET /jobs/{id}/events?after=N` replays. `/health` reports the stage/load in progress.
- **Restart:** on startup the gateway **re-attaches** to running `lumenbench-*` VMs (read-only `colab sessions`,
  a tunnel, `/health`), then `resume_pending_generations` replays finished or running jobs, re-runs jobs that
  hadn't reached the worker, and drops the rest *without booting a VM*. A load in progress is resumed.
- `lumenbench start` doesn't auto-reload; `lumenbench dev` does (and interrupts in-flight work on each edit).

## Stop

Stop cancels a load in progress, asks the worker to cancel a running generation, waits at most 30 s for the
session, then destroys the VM. SSH subprocesses run in their own process group and are killed as a group, so
proxy children never pile up.

## Data on disk (`data/`, gitignored)

`app.db` (conversations, messages, media index, settings, saved defaults, runtime log, pending jobs),
`media/` (uploads and generated images/videos), `registry.yaml` (your models), `templates/` (your templates),
`logs/`.
