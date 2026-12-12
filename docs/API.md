# HTTP API

The gateway listens on `http://127.0.0.1:8100` (FastAPI also serves interactive docs at `/docs`). Everything
below is JSON unless noted. This is what the web UI and the MCP server use.

## Models and setup

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/models` | Configured models (saved defaults merged in; `factory_defaults`, `has_user_defaults`, `drive_cached`) |
| POST | `/api/models` | Add a model (body: model config) |
| PUT | `/api/models/{id}` | Replace a model's config (id can't change; 409 while it is loaded) |
| PATCH | `/api/models/{id}` | Partial update |
| DELETE | `/api/models/{id}` | Remove (409 while loaded) |
| PUT / DELETE | `/api/models/{id}/defaults` | Save / clear your default parameters for a model |
| GET | `/api/models/{id}/export` | Model config as YAML (text) |
| POST | `/api/models/import` | `{yaml, id?}` import a model or template file |
| POST | `/api/models/validate` | `{config, editing_id?, check_remote?}` → `{ok, errors, warnings, files, download_gb}` |
| GET | `/api/adapters` | Model types and the fields each accepts |
| GET | `/api/categories` | Hugging Face categories by domain, and which can run (`runner`) |
| POST | `/api/hf/inspect` | `{repo_id}` → the repo's Hub category (`hf_task`, `runnable`) and a suggested config with `task`/`tags` (no download) |
| GET / POST | `/api/templates` | List / save templates (`models/templates` built-ins, `data/templates` yours) |
| DELETE | `/api/templates/{id}` | Delete one of your templates |

## Runtime

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/runtime/status` | VM sessions, state, usage |
| POST | `/api/runtime/start` | `{model_id, conversation_id?, use_drive_cache?}` boot a VM and load a model (202) |
| POST | `/api/runtime/switch` | Switch the model on the running VM |
| POST | `/api/runtime/stop` | `{conversation_id?, all?}` stop VM(s) |
| POST | `/api/runtime/drive-auth/start`, `/complete` | Google Drive mount approval |
| GET | `/api/runtime/usage`, `/logs` | Compute-unit balance; recent log lines |
| GET | `/api/runtime/events` | **SSE**: `runtime_state`, `usage_update`, `worker_log`, `generations`, `generation`, `generation_done` |

## Conversations and media

| Method | Path | Purpose |
| --- | --- | --- |
| GET / POST | `/api/conversations` | List / create |
| GET / PATCH / DELETE | `/api/conversations/{id}` | Read (with messages) / rename or change model / delete |
| POST | `/api/conversations/{id}/messages` | Send a message → **SSE** stream (below) |
| POST | `/api/conversations/{id}/cancel` | Cancel the running generation |
| POST | `/api/media/upload` | Multipart image (PNG/JPEG/WEBP), video (MP4/MOV/WebM) or audio (WAV/MP3/FLAC/OGG/M4A/WebM, up to 100 MB); optional `width`, `height`, `source_video_id` |
| GET | `/api/media` | Artifacts with origin metadata (`role`, `conversation_id`, `model_id` filters) |
| GET / DELETE | `/api/media/{id}` | File / delete |

`messages` body: `{content, model_id?, input_media_ids?, params?, use_drive_cache?, edit_message_id?}`.
Stream events: `status`, `progress` (`step`, `total_steps`, `percent`), `token` (`text`), `image` (`media_id`, `url`,
`mime_type`, … also used for videos), `done` (`message_id`, `elapsed_ms`), `error` (`code`, `message`).
The request keeps running if the client disconnects.

## Settings and cache

`GET` / `PATCH /api/settings` (idle timeout, VM mode, max VMs, GPU fallback, Drive cache preference,
`agent_gpu_control`, default model, compute-unit alert threshold). `GET /api/cache/drive` and
`DELETE /api/cache/drive/{model_id}` inspect and clear the Google Drive model cache.

## OpenAI-compatible (`/v1`)

`GET /v1/models`, `POST /v1/chat/completions` (streaming supported) and `POST /v1/images/edits`
(multipart: `prompt`, `model`, `image`, optional `num_inference_steps`, `true_cfg_scale`, `guidance_scale`,
`lora_scale`, `seed`). They start the VM on demand like the UI does.

## Worker (on the VM, not for direct use)

`GET /health` (loaded model, `busy`, `op`, `jobs`, `code_hash`), `GET /system/gpu`, `POST /models/stage`
(streamed progress), `POST /models/load`, `POST /models/unload`, `POST /infer/chat`, `POST /infer/image-edit`, `POST /infer/task` (Hugging Face task models: `{prompt, inputs, history, params}`; events `progress`, `image`, `audio`, `token`, `done`)
(both take a `request_id`; NDJSON events `progress`, `token`, `image`, `video`, `done`, `error`),
`GET /jobs`, `GET /jobs/{id}/events?after=N`, `POST /infer/cancel`, `GET /cache/status`,
`DELETE /cache/drive/{model_id}`.
