"""Conversations and multimodal SSE inference endpoints (`/api/conversations`)."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import StreamingResponse

from app.generation import execute_generation, spawn
from app.hf_tasks import PIPELINE_TASKS
from app.schemas import (
    ConversationCreate,
    ConversationOut,
    ConversationUpdate,
    SendMessageRequest,
)
from app.sse import format_sse


router = APIRouter(prefix="/api/conversations", tags=["conversations"])


async def _check_task_request(db: Any, model: Any, req: Any) -> None:
    """Refuse a task-model message that can't work, before any GPU is booted for it."""
    io = PIPELINE_TASKS.get(model.task or "")
    if io is None:
        return
    kinds: set[str] = set()
    for mid in req.input_media_ids:
        row = await db.get_media_row(mid)
        if row is not None:
            kinds.add(str(row["mime_type"]).split("/")[0])
    for needed in io["inputs"]:
        if needed not in kinds:
            raise HTTPException(status_code=422, detail=f"{model.name} needs an {needed} attached ({io['hint']}).")
    if io["needs_prompt"] and not req.content.strip():
        raise HTTPException(status_code=422, detail=f"{model.name} needs some text: {io['hint']}.")


@router.get("", response_model=list[ConversationOut])
async def list_conversations(request: Request) -> list[ConversationOut]:
    return await request.app.state.db.list_conversations()


@router.post("", response_model=ConversationOut, status_code=status.HTTP_201_CREATED)
async def create_conversation(
    req: ConversationCreate, request: Request
) -> ConversationOut:
    registry = request.app.state.registry
    try:
        model = registry.require_model(req.model_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return await request.app.state.db.create_conversation(
        model_id=model.id,
        title=req.title,
        system_prompt=req.system_prompt,
    )


@router.get("/{conv_id}", response_model=ConversationOut)
async def get_conversation(conv_id: str, request: Request) -> ConversationOut:
    conv = await request.app.state.db.get_conversation(conv_id, include_messages=True)
    if conv is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return conv


@router.patch("/{conv_id}", response_model=ConversationOut)
async def update_conversation(
    conv_id: str, patch: ConversationUpdate, request: Request
) -> ConversationOut:
    if patch.model_id is not None:
        try:
            request.app.state.registry.require_model(patch.model_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
    conv = await request.app.state.db.update_conversation(
        conv_id,
        title=patch.title,
        model_id=patch.model_id,
        system_prompt=patch.system_prompt,
    )
    if conv is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return conv


@router.delete("/{conv_id}")
async def delete_conversation(conv_id: str, request: Request) -> dict[str, bool]:
    deleted = await request.app.state.db.delete_conversation(conv_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    await request.app.state.orchestrator.on_conversation_deleted(conv_id)
    return {"deleted": True}


@router.post("/{conv_id}/cancel")
async def cancel_generation(conv_id: str, request: Request) -> dict[str, bool]:
    cancelled = await request.app.state.orchestrator.cancel_generation(conv_id)
    return {"cancelled": cancelled}


@router.post("/{conv_id}/messages")
async def send_message(
    conv_id: str, req: SendMessageRequest, request: Request
) -> StreamingResponse:
    db = request.app.state.db
    registry = request.app.state.registry

    conv = await db.get_conversation(conv_id, include_messages=False)
    if conv is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")

    target_model_id = req.model_id or conv.model_id
    try:
        model = registry.require_model(target_model_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if model.modality == "task_pipeline":
        await _check_task_request(db, model, req)

    if req.edit_message_id:
        target_msg = await db.get_message(req.edit_message_id)
        if target_msg is None or target_msg.conversation_id != conv_id:
            raise HTTPException(status_code=404, detail="Message to edit not found in this conversation.")
        if target_msg.role != "user":
            raise HTTPException(status_code=400, detail="Only user messages can be edited and re-run.")
        await db.truncate_messages_from(conv_id, req.edit_message_id)

    # Auto-title new conversations from first prompt
    if conv.title == "New Conversation" and req.content.strip():
        short = req.content.strip().splitlines()[0][:48]
        await db.update_conversation(conv_id, title=short, model_id=model.id)

    await db.add_message(
        conversation_id=conv_id,
        role="user",
        model_id=model.id,
        content=req.content,
        params=req.params,
        media_ids=req.input_media_ids,
    )
    job_id = f"job_{uuid.uuid4().hex[:16]}"
    await db.add_pending_job(
        job_id=job_id,
        conversation_id=conv_id,
        model_id=model.id,
        content=req.content,
        params=req.params,
        input_media_ids=req.input_media_ids,
        use_drive_cache=req.use_drive_cache,
    )
    job = {
        "id": job_id,
        "conversation_id": conv_id,
        "model_id": model.id,
        "content": req.content,
        "params": req.params,
        "input_media_ids": req.input_media_ids,
        "use_drive_cache": req.use_drive_cache,
        "status": "queued",
    }

    queue: asyncio.Queue[str | None] = asyncio.Queue()

    async def _emit(event: str, data: dict[str, Any]) -> None:
        await queue.put(format_sse(event, data))

    async def _run() -> None:
        try:
            await execute_generation(request.app.state, job, _emit)
        finally:
            await queue.put(None)

    # Detached on purpose: closing or reloading the tab ends this HTTP stream, but must never
    # cancel the load/generation (other tabs follow it via /api/runtime/events).
    spawn(_run())

    async def _sse_stream() -> AsyncIterator[str]:
        while True:
            item = await queue.get()
            if item is None:
                break
            yield item

    return StreamingResponse(
        _sse_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
