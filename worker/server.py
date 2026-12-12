"""Remote Colab Inference Worker FastAPI Server (bound to 127.0.0.1:8188 on the VM; reached only via the SSH tunnel)."""

from __future__ import annotations

import asyncio
import os
import json
import subprocess
import time
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

# Must be set before torch initialises CUDA. Large pipelines (Qwen image edit fully on an L4)
# otherwise OOM on the VAE decode with ~2 GiB "reserved but unallocated" (fragmentation).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import StreamingResponse  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from worker.adapters import create_adapter  # noqa: E402
from worker.base import BaseModelAdapter  # noqa: E402
from worker.cache_manager import CacheManager, CacheSecurityError  # noqa: E402


class StageModelRequest(BaseModel):
    model_cfg: dict[str, Any]
    use_drive_cache: bool = True
    hf_token: str | None = None


class LoadModelRequest(BaseModel):
    model_id: str
    model_cfg: dict[str, Any]


class ImageEditRequest(BaseModel):
    model_id: str
    request_id: str | None = None
    prompt: str
    images: list[dict[str, str]] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict)


class TaskRequest(BaseModel):
    model_id: str
    request_id: str | None = None
    prompt: str = ""
    inputs: list[dict[str, str]] = Field(default_factory=list)  # attachments: {data_b64, mime_type}
    history: list[dict[str, Any]] = Field(default_factory=list)  # prior chat turns, text only
    params: dict[str, Any] = Field(default_factory=dict)


class ChatRequest(BaseModel):
    model_id: str
    request_id: str | None = None
    messages: list[dict[str, Any]]
    params: dict[str, Any] = Field(default_factory=dict)


def _read_nvidia_smi() -> tuple[str | None, float | None, float | None]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3.0,
        ).strip()
        if not out:
            return None, None, None
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return parts[0], float(parts[1]), float(parts[2])
    except Exception:
        return None, None, None


def _read_system_ram_mb() -> tuple[float | None, float | None]:
    try:
        info: dict[str, int] = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            key, val = line.split(":", 1)
            info[key.strip()] = int(val.strip().split()[0])
        total_mb = round(info["MemTotal"] / 1024.0, 1)
        avail_mb = round(info.get("MemAvailable", 0) / 1024.0, 1)
        return round(total_mb - avail_mb, 1), total_mb
    except Exception:
        return None, None


class InferJob:
    """One inference run, decoupled from the HTTP stream that started it.

    The gateway may disconnect (restart, reload) mid-run; the job keeps going and buffers its
    events so a reconnecting gateway can replay them via GET /jobs/{id}/events.
    """

    def __init__(self, job_id: str, kind: str, model_id: str) -> None:
        self.id = job_id
        self.kind = kind
        self.model_id = model_id
        self.events: list[dict[str, Any]] = []
        self.done = False
        self.created_at = time.time()
        self.changed = asyncio.Event()

    def push(self, evt: dict[str, Any]) -> None:
        self.events.append(evt)
        self.changed.set()

    def finish(self) -> None:
        self.done = True
        self.changed.set()

    def summary(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "model_id": self.model_id,
            "done": self.done,
            "events": len(self.events),
            "created_at": self.created_at,
        }

    async def follow(self, after: int = 0) -> AsyncIterator[dict[str, Any]]:
        idx = max(0, after)
        while True:
            self.changed.clear()
            while idx < len(self.events):
                yield self.events[idx]
                idx += 1
            if self.done:
                return
            await self.changed.wait()


class WorkerState:
    """Holds strictly one loaded adapter in VRAM at any point in time."""

    MAX_JOBS = 8

    def __init__(self, cache_mgr: CacheManager | None = None) -> None:
        self.cache = cache_mgr or CacheManager()
        self.lock = asyncio.Lock()
        self.infer_lock = asyncio.Lock()
        self.active_adapter: BaseModelAdapter | None = None
        self.active_model_id: str | None = None
        self.staged_dirs: dict[str, Path] = {}
        self.busy: bool = False
        # Stage/load in progress, reported by /health so a restarted gateway can resume it.
        self.op: dict[str, Any] | None = None
        self.jobs: OrderedDict[str, InferJob] = OrderedDict()
        self._job_tasks: set[asyncio.Task[None]] = set()

    def remember(self, job: InferJob) -> None:
        self.jobs[job.id] = job
        while len(self.jobs) > self.MAX_JOBS:
            oldest_id, oldest = next(iter(self.jobs.items()))
            if not oldest.done:
                break
            self.jobs.pop(oldest_id)

    def start_job(self, kind: str, model_id: str, request_id: str | None, payload: dict[str, Any]) -> InferJob:
        """Start (or re-attach to) an inference job. The same request_id never runs twice."""
        if request_id and request_id in self.jobs:
            return self.jobs[request_id]
        job = InferJob(request_id or f"job_{uuid.uuid4().hex[:16]}", kind, model_id)
        self.remember(job)

        async def _run() -> None:
            async with self.infer_lock:
                adapter = self.active_adapter
                if adapter is None or self.active_model_id != model_id:
                    job.push({"type": "error", "code": "NOT_LOADED", "message": "Requested model is not loaded.", "recoverable": True})
                    job.finish()
                    return
                self.busy = True
                try:
                    async for evt in adapter.infer(payload):
                        job.push(evt)
                except Exception as exc:  # adapter bug: still end the job cleanly
                    job.push({"type": "error", "code": "INFERENCE_ERROR", "message": str(exc), "recoverable": True})
                finally:
                    self.busy = False
                    job.finish()

        task = asyncio.create_task(_run())
        self._job_tasks.add(task)
        task.add_done_callback(self._job_tasks.discard)
        return job


def create_worker_app(cache_mgr: CacheManager | None = None) -> FastAPI:
    app = FastAPI(title="Colab Inference Worker", version="0.1.0")
    state = WorkerState(cache_mgr=cache_mgr)
    app.state.worker_state = state

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "ok": True,
            "loaded_model_id": state.active_model_id,
            "busy": state.busy,
            "drive_mounted": state.cache.is_drive_mounted(),
            "code_hash": os.environ.get("WORKER_CODE_HASH"),
            "op": state.op,
            "jobs": [j.summary() for j in state.jobs.values()],
        }

    @app.get("/system/gpu")
    async def system_gpu() -> dict[str, Any]:
        gpu_name, vram_used, vram_total = await asyncio.to_thread(_read_nvidia_smi)
        ram_used, ram_total = _read_system_ram_mb()
        adapter_vram = state.active_adapter.vram_usage().model_dump() if state.active_adapter else None
        if vram_used is None and adapter_vram is not None:
            vram_used = adapter_vram["vram_allocated_mb"]
        return {
            "gpu_name": gpu_name,
            "vram_used_mb": vram_used,
            "vram_total_mb": vram_total,
            "ram_used_mb": ram_used,
            "ram_total_mb": ram_total,
            "adapter_vram": adapter_vram,
        }

    @app.get("/cache/status")
    async def cache_status() -> dict[str, Any]:
        return await asyncio.to_thread(state.cache.get_cache_status)

    @app.delete("/cache/drive/{model_id}")
    async def delete_drive_cache(model_id: str) -> dict[str, Any]:
        if state.active_model_id == model_id:
            raise HTTPException(status_code=409, detail="Cannot delete cache for active model.")
        try:
            deleted = await asyncio.to_thread(state.cache.delete_drive_model, model_id)
            return {"deleted": deleted, "model_id": model_id}
        except CacheSecurityError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/models/stage")
    async def stage_model(req: StageModelRequest) -> StreamingResponse:
        async def _stream() -> AsyncIterator[str]:
            queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

            model_id = req.model_cfg.get("id")

            async def _cb(msg: str, progress: float | None = None) -> None:
                if state.op is not None and state.op.get("model_id") == model_id:
                    state.op.update(message=msg, progress=progress)
                await queue.put({"type": "progress", "message": msg, "progress": progress})

            async def _run() -> None:
                state.op = {"kind": "stage", "model_id": model_id, "message": "Staging...", "progress": None}
                try:
                    adapter_id = req.model_cfg["adapter"]
                    adapter = create_adapter(adapter_id)
                    staged = await adapter.stage_assets(
                        req.model_cfg,
                        state.cache,
                        _cb,
                        use_drive_cache=req.use_drive_cache,
                        hf_token=req.hf_token,
                    )
                    state.staged_dirs[req.model_cfg["id"]] = staged
                    await queue.put({"type": "done", "staged_dir": str(staged)})
                except Exception as exc:
                    await queue.put({"type": "error", "message": str(exc)})
                finally:
                    if state.op is not None and state.op.get("kind") == "stage" and state.op.get("model_id") == model_id:
                        state.op = None
                    await queue.put(None)

            # Staging (e.g. an 18 GB Drive copy) must survive the gateway disconnecting.
            task = asyncio.create_task(_run())
            state._job_tasks.add(task)  # keep a strong reference
            task.add_done_callback(state._job_tasks.discard)
            try:
                while True:
                    evt = await queue.get()
                    if evt is None:
                        break
                    yield json.dumps(evt) + "\n"
            finally:
                if not task.done():
                    await asyncio.shield(task)

        return StreamingResponse(_stream(), media_type="application/x-ndjson")

    @app.post("/models/load")
    async def load_model(req: LoadModelRequest) -> dict[str, Any]:
        async with state.lock:
            if state.active_adapter is not None and state.active_model_id == req.model_id:
                # Re-issued by a restarted gateway after this load already finished: keep it.
                return {
                    "loaded": True,
                    "model_id": req.model_id,
                    "already_loaded": True,
                    "diagnostics": state.active_adapter.diagnostics(),
                    **state.active_adapter.vram_usage().model_dump(),
                }
            state.op = {"kind": "load", "model_id": req.model_id, "message": f"Loading {req.model_id} into VRAM..."}
            try:
                return await _load_locked(req)
            finally:
                state.op = None

    async def _load_locked(req: LoadModelRequest) -> dict[str, Any]:
        # Enforce strictly 1 model loaded in VRAM at all times
        if state.active_adapter is not None:
            await state.active_adapter.unload()
            state.active_adapter = None
            state.active_model_id = None

        adapter = create_adapter(req.model_cfg["adapter"])
        staged_dir = state.staged_dirs.get(req.model_id) or state.cache.model_nvme_dir(req.model_id)

        async def _noop_cb(msg: str, progress: float | None = None) -> None:
            return None

        try:
            await adapter.load(req.model_cfg, staged_dir, _noop_cb)
        except Exception as exc:
            await adapter.unload()
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        state.active_adapter = adapter
        state.active_model_id = req.model_id
        vram = adapter.vram_usage().model_dump()
        return {
            "loaded": True,
            "model_id": req.model_id,
            "diagnostics": adapter.diagnostics(),
            **vram,
        }

    @app.post("/models/unload")
    async def unload_model() -> dict[str, Any]:
        async with state.lock:
            if state.active_adapter is not None:
                await state.active_adapter.unload()
                state.active_adapter = None
            state.active_model_id = None
            _, vram_used, _ = await asyncio.to_thread(_read_nvidia_smi)
            return {"unloaded": True, "vram_used_mb": vram_used or 0.0}

    @app.post("/infer/image-edit")
    async def infer_image_edit(req: ImageEditRequest) -> StreamingResponse:
        if state.active_adapter is None or state.active_model_id != req.model_id:
            raise HTTPException(status_code=409, detail="Requested model is not loaded.")

        job = state.start_job(
            "image",
            req.model_id,
            req.request_id,
            {"prompt": req.prompt, "images": req.images, "params": req.params},
        )
        return _job_stream(job)

    @app.post("/infer/task")
    async def infer_task(req: TaskRequest) -> StreamingResponse:
        if state.active_adapter is None or state.active_model_id != req.model_id:
            raise HTTPException(status_code=409, detail="Requested model is not loaded.")

        job = state.start_job(
            "task",
            req.model_id,
            req.request_id,
            {"prompt": req.prompt, "inputs": req.inputs, "history": req.history, "params": req.params},
        )
        return _job_stream(job)

    @app.post("/infer/chat")
    async def infer_chat(req: ChatRequest) -> StreamingResponse:
        if state.active_adapter is None or state.active_model_id != req.model_id:
            raise HTTPException(status_code=409, detail="Requested model is not loaded.")

        job = state.start_job(
            "chat",
            req.model_id,
            req.request_id,
            {"messages": req.messages, "params": req.params},
        )
        return _job_stream(job)

    def _job_stream(job: InferJob, after: int = 0) -> StreamingResponse:
        async def _stream() -> AsyncIterator[str]:
            async for evt in job.follow(after):
                yield json.dumps(evt) + "\n"

        return StreamingResponse(
            _stream(), media_type="application/x-ndjson", headers={"X-Job-Id": job.id}
        )

    @app.get("/jobs")
    async def list_jobs() -> list[dict[str, Any]]:
        return [j.summary() for j in state.jobs.values()]

    @app.get("/jobs/{job_id}/events")
    async def job_events(job_id: str, after: int = 0) -> StreamingResponse:
        """Replay (and keep following) a job's events, e.g. after a gateway restart."""
        job = state.jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Unknown job (finished long ago or worker restarted).")
        return _job_stream(job, after)

    @app.post("/infer/cancel")
    async def cancel_infer() -> dict[str, Any]:
        if state.active_adapter is not None:
            await state.active_adapter.cancel()
        return {"cancelled": True}

    return app


app = create_worker_app()
