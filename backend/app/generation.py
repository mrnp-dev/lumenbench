"""Runs one chat/image/video generation end to end, independent of any browser connection.

A generation is recorded in `pending_jobs` before it starts and removed once its reply is saved,
so it survives both a closed/reloaded tab (it runs as a detached task) and a gateway restart
(`resume_pending_generations` replays the worker's buffered job or runs it again).
"""

from __future__ import annotations

import asyncio
import base64
import time
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta, timezone
from typing import Any

from app.runtime_orchestrator import WorkerJobLostError
from app.schemas import ModelConfig, RuntimeState

Emit = Callable[[str, dict[str, Any]], Awaitable[None]]

# Strong references for detached generation tasks (asyncio only keeps weak ones).
_BACKGROUND: set[asyncio.Task[Any]] = set()

# Queued (never dispatched) jobs older than this are dropped on restart instead of re-run.
MAX_RESUME_AGE = timedelta(hours=2)


async def _noop_emit(_event: str, _data: dict[str, Any]) -> None:
    return None


def spawn(coro: Awaitable[Any]) -> asyncio.Task[Any]:
    task = asyncio.ensure_future(coro)
    _BACKGROUND.add(task)
    task.add_done_callback(_BACKGROUND.discard)
    return task


async def cancel_background(timeout: float = 5.0) -> None:
    """On gateway shutdown: stop detached generations before the DB closes.

    A cancelled generation (no pre-empt reason) keeps its pending_jobs row, so the next gateway
    start resumes it.
    """
    tasks = [t for t in _BACKGROUND if not t.done()]
    for t in tasks:
        t.cancel()
    if tasks:
        await asyncio.wait(tasks, timeout=timeout)


async def _encode_image_inputs(media_store: Any, model: ModelConfig, media_ids: list[str]) -> list[dict[str, str]]:
    encoded: list[dict[str, str]] = []
    for mid in media_ids:
        found = await media_store.read_media_bytes(mid)
        if found is None:
            raise ValueError(f"Referenced input media not found: {mid}")
        raw, mime = found
        if not mime.startswith("image/"):
            raise ValueError(f"{model.name} takes image inputs only; attach a frame instead of a video.")
        encoded.append({"data_b64": base64.b64encode(raw).decode("ascii"), "mime_type": mime})
    return encoded


async def _encode_task_inputs(media_store: Any, model: ModelConfig, media_ids: list[str]) -> list[dict[str, str]]:
    """Attachments for a task model: images and audio only, checked against what the task accepts."""
    allow_image = model.capabilities.supports_images_in
    allow_audio = model.capabilities.supports_audio_in
    encoded: list[dict[str, str]] = []
    for mid in media_ids:
        found = await media_store.read_media_bytes(mid)
        if found is None:
            raise ValueError(f"Referenced input media not found: {mid}")
        raw, mime = found
        if mime.startswith("image/") and allow_image or mime.startswith("audio/") and allow_audio:
            encoded.append({"data_b64": base64.b64encode(raw).decode("ascii"), "mime_type": mime})
            continue
        accepts = " or ".join(k for k, ok in (("an image", allow_image), ("an audio file", allow_audio)) if ok) or "no attachments"
        raise ValueError(f"{model.name} takes {accepts}; this attachment is {mime}.")
    return encoded


async def _task_history(db: Any, conv_id: str) -> list[dict[str, Any]]:
    """Prior turns as plain chat messages (text only), for task models that can continue a conversation."""
    history = await db.list_messages(conv_id)
    return [{"role": h.role, "content": h.content} for h in history if h.content]


async def _chat_messages(db: Any, media_store: Any, conv: Any, model: ModelConfig, params: dict[str, Any]) -> list[dict[str, Any]]:
    history = await db.list_messages(conv.id)
    system_prompt = params.get("system_prompt") or conv.system_prompt or model.defaults.get("system_prompt")
    out: list[dict[str, Any]] = []
    if system_prompt:
        out.append({"role": "system", "content": str(system_prompt)})
    for h in history:
        if not (h.media and model.capabilities.supports_images_in):
            out.append({"role": h.role, "content": h.content})
            continue
        parts: list[dict[str, Any]] = []
        if h.content:
            parts.append({"type": "text", "text": h.content})
        for m in h.media:
            found = await media_store.read_media_bytes(m.id)
            if found is None:
                continue
            raw, mime = found
            b64 = base64.b64encode(raw).decode("ascii")
            if mime.startswith("video/"):
                if model.capabilities.supports_video_in:
                    # llama.cpp decodes this with ffmpeg and samples frames.
                    parts.append({"type": "input_video", "input_video": {"data": b64}})
                else:
                    parts.append({"type": "text", "text": "[A video was attached, but this model cannot watch videos.]"})
                continue
            parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
        out.append({"role": h.role, "content": parts})
    return out


async def execute_generation(state: Any, job: dict[str, Any], emit: Emit = _noop_emit) -> None:
    """Run (or resume) one pending job and save its reply. `state` is the FastAPI app.state."""
    db = state.db
    orchestrator = state.orchestrator
    media_store = state.media_store
    conv_id: str = job["conversation_id"]
    job_id: str = job["id"]
    params: dict[str, Any] = job.get("params") or {}
    content: str = job.get("content") or ""
    resume_dispatched = job.get("status") == "dispatched"
    outcome: dict[str, str | None] = {"message_id": None, "error": None}
    keep_row = False  # only when the gateway itself is shutting down mid-run

    try:
        model = state.registry.require_model(job["model_id"])
    except KeyError as exc:
        await db.delete_pending_job(job_id)
        await emit("error", {"code": "UNKNOWN_MODEL", "message": str(exc), "recoverable": False})
        return

    await orchestrator.generation_started(conv_id, model.id, kind=model.modality)

    async def _on_status(st: RuntimeState, msg: str | None, prog: float | None) -> None:
        sess = orchestrator.get_session(conv_id)
        if msg:
            await orchestrator.generation_update(conv_id, status=msg)
        await emit(
            "status",
            {"state": st.value, "message": msg or "", "progress": prog, "drive_auth_url": sess.drive_auth_url},
        )

    async def _fail(evt: dict[str, Any]) -> None:
        outcome["error"] = str(evt.get("message") or "Generation failed.")
        await emit("error", evt)

    t0 = time.monotonic()
    try:
        async with orchestrator.acquire_session_slot(conv_id, on_status=_on_status) as sess:
            ready_model = await orchestrator.ensure_model_ready(
                model.id,
                conversation_id=conv_id,
                use_drive_cache=job.get("use_drive_cache", True),
                on_status=_on_status,
            )

            if resume_dispatched:
                events = orchestrator.follow_job(conversation_id=conv_id, model=ready_model, request_id=job_id)
            elif ready_model.modality == "task_pipeline":
                task_inputs = await _encode_task_inputs(media_store, ready_model, job.get("input_media_ids") or [])
                history = await _task_history(db, conv_id)
                await db.mark_pending_job(job_id, "dispatched")
                events = orchestrator.run_task(
                    conversation_id=conv_id,
                    model=ready_model,
                    prompt=content,
                    inputs=task_inputs,
                    history=history,
                    params=params,
                    request_id=job_id,
                )
            elif ready_model.modality in ("image_edit", "image_to_video"):
                inputs = await _encode_image_inputs(media_store, ready_model, job.get("input_media_ids") or [])
                await db.mark_pending_job(job_id, "dispatched")
                events = orchestrator.run_image_edit(
                    conversation_id=conv_id,
                    model=ready_model,
                    prompt=content,
                    input_images_b64=inputs,
                    params=params,
                    request_id=job_id,
                )
            else:
                conv = await db.get_conversation(conv_id, include_messages=False)
                messages = await _chat_messages(db, media_store, conv, ready_model, params)
                await db.mark_pending_job(job_id, "dispatched")
                events = orchestrator.run_chat(
                    conversation_id=conv_id,
                    model=ready_model,
                    messages=messages,
                    params=params,
                    request_id=job_id,
                )

            out_media_ids: list[str] = []
            chunks: list[str] = []
            done_text = ""
            used_seed: int | None = None
            had_error = False
            async for evt in events:
                etype = evt.get("type")
                if etype == "progress":
                    await emit("progress", evt)
                    await orchestrator.generation_update(
                        conv_id, progress={k: evt.get(k) for k in ("step", "total_steps", "percent")}
                    )
                elif etype == "token":
                    txt = evt.get("text", "")
                    chunks.append(txt)
                    await orchestrator.generation_update(conv_id, text_delta=txt)
                    await emit("token", {"text": txt})
                elif etype in ("image", "video", "audio"):
                    raw = base64.b64decode(evt["data_b64"])
                    if etype == "audio":
                        saved = await media_store.save_audio_bytes(
                            raw,
                            declared_mime=evt.get("mime_type", "audio/wav"),
                            role="output",
                            conversation_id=conv_id,
                            model_id=ready_model.id,
                            prompt=content,
                            meta={"params": params, "sampling_rate": evt.get("sampling_rate")},
                        )
                    elif etype == "image":
                        saved = await media_store.save_image_bytes(
                            raw,
                            role="output",
                            mime_type=evt.get("mime_type", "image/png"),
                            conversation_id=conv_id,
                            model_id=ready_model.id,
                            prompt=content,
                            meta={"seed": evt.get("seed"), "params": params},
                        )
                    else:
                        saved = await media_store.save_video_bytes(
                            raw,
                            width=evt.get("width"),
                            height=evt.get("height"),
                            conversation_id=conv_id,
                            model_id=ready_model.id,
                            prompt=content,
                            meta={
                                "seed": evt.get("seed"),
                                "params": params,
                                "num_frames": evt.get("num_frames"),
                                "fps": evt.get("fps"),
                            },
                        )
                    out_media_ids.append(saved.id)
                    used_seed = evt.get("seed")
                    await emit(
                        "image",
                        {
                            "media_id": saved.id,
                            "url": saved.url,
                            "mime_type": saved.mime_type,
                            "width": saved.width,
                            "height": saved.height,
                            "seed": used_seed,
                        },
                    )
                elif etype == "done":
                    done_text = evt.get("text") or ""
                elif etype == "error":
                    had_error = True
                    await _fail(evt)

            if not had_error:
                elapsed_ms = int((time.monotonic() - t0) * 1000)
                if ready_model.modality in ("image_edit", "image_to_video"):
                    kind = "video" if ready_model.modality == "image_to_video" else "image"
                    reply = done_text or (
                        f"Generated {kind} (seed: {used_seed})" if used_seed is not None else f"Generated {kind}."
                    )
                    metrics = {"elapsed_ms": elapsed_ms, "seed": used_seed, "vram_used_mb": sess.vram_used_mb}
                else:
                    reply = "".join(chunks).strip()
                    if not reply and ready_model.modality == "task_pipeline":
                        reply = done_text or ("Done." if out_media_ids else "")
                    metrics = {"elapsed_ms": elapsed_ms, "vram_used_mb": sess.vram_used_mb}
                if resume_dispatched:
                    metrics["resumed_after_restart"] = True
                msg = await db.add_message(
                    conversation_id=conv_id,
                    role="assistant",
                    model_id=ready_model.id,
                    content=reply,
                    params=params,
                    metrics=metrics,
                    media_ids=out_media_ids,
                )
                outcome["message_id"] = msg.id
                await emit("done", {"message_id": msg.id, "elapsed_ms": elapsed_ms, "vram_used_mb": sess.vram_used_mb})
    except asyncio.CancelledError:
        # Pre-empted by a model switch / Stop: report it and finish normally.
        reason = orchestrator.take_preempt_reason(conv_id)
        current = asyncio.current_task()
        if reason is None or current is None:
            keep_row = True  # gateway shutdown: leave the job for the next start to resume
            raise
        current.uncancel()
        await _fail({"code": "PREEMPTED", "message": reason, "recoverable": True})
    except WorkerJobLostError as exc:
        await _fail({"code": "JOB_LOST", "message": str(exc), "recoverable": True})
    except Exception as exc:
        await _fail({"code": "INFERENCE_FAILED", "message": str(exc), "recoverable": True})
    finally:
        if not keep_row:
            await db.delete_pending_job(job_id)
        await orchestrator.generation_finished(conv_id, **outcome)


async def resume_pending_generations(state: Any) -> list[str]:
    """After a gateway restart: finish generations that were in flight. Returns resumed job ids.

    - 'dispatched' jobs the worker still holds are replayed from its buffer (no second run).
    - 'queued' jobs (the model was still loading) run again if their VM was re-attached.
    Anything else is dropped with a log line, so a restart never boots a new VM by itself.
    """
    orchestrator = state.orchestrator
    db = state.db
    await orchestrator.adoption_done.wait()
    resumed: list[str] = []
    now = datetime.now(timezone.utc)
    for job in await db.list_pending_jobs():
        cid = job["conversation_id"]
        sess = orchestrator.get_session(cid)
        attached = sess.session_name is not None and sess.state != RuntimeState.STOPPED
        reason: str | None = None
        if not attached:
            reason = "its Colab VM is no longer running"
        elif job["status"] == "dispatched":
            held = await orchestrator.worker_job_ids(cid)
            if held is None or job["id"] not in held:
                reason = "the worker no longer has it (the VM's worker restarted)"
        elif now - datetime.fromisoformat(job["created_at"]) > MAX_RESUME_AGE:
            reason = "it is too old"
        if reason:
            await db.delete_pending_job(job["id"])
            await orchestrator.append_log(
                f"[{cid}] Dropped an unfinished generation from before the restart: {reason}.", level="warn"
            )
            continue
        verb = "Replaying" if job["status"] == "dispatched" else "Re-running"
        await orchestrator.append_log(f"[{cid}] {verb} a generation interrupted by the gateway restart.")
        spawn(execute_generation(state, job))
        resumed.append(job["id"])
    return resumed
