"""OpenAI-compatible local provider endpoints (`/v1/*`)."""

from __future__ import annotations

import base64
import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel


router = APIRouter(prefix="/v1", tags=["openai-compatible"])


class OpenAIChatRequest(BaseModel):
    model: str
    messages: list[dict[str, Any]]
    stream: bool = False
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None


@router.get("/models")
async def v1_models(request: Request) -> dict[str, Any]:
    registry = request.app.state.registry
    now = int(time.time())
    return {
        "object": "list",
        "data": [
            {
                "id": m.id,
                "object": "model",
                "created": now,
                "owned_by": f"colab-{m.gpu.lower()}",
                "adapter": m.adapter,
                "modality": m.modality,
            }
            for m in registry.list_models()
        ],
    }


@router.post("/chat/completions", response_model=None)
async def v1_chat_completions(req: OpenAIChatRequest, request: Request) -> Any:
    registry = request.app.state.registry
    orchestrator = request.app.state.orchestrator
    try:
        model = registry.require_model(req.model)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    params: dict[str, Any] = {}
    if req.temperature is not None:
        params["temperature"] = req.temperature
    if req.top_p is not None:
        params["top_p"] = req.top_p
    if req.max_tokens is not None:
        params["max_tokens"] = req.max_tokens

    completion_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
    created = int(time.time())

    if req.stream:
        async def _stream() -> AsyncIterator[str]:
            async with orchestrator.acquire_session_slot("default"):
                ready_model = await orchestrator.ensure_model_ready(
                    model.id, conversation_id="default"
                )
                async for evt in orchestrator.run_chat(
                    conversation_id="default",
                    model=ready_model,
                    messages=req.messages,
                    params=params,
                ):
                    if evt.get("type") == "token":
                        chunk = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": ready_model.id,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"content": evt.get("text", "")},
                                    "finish_reason": None,
                                }
                            ],
                        }
                        yield f"data: {json.dumps(chunk)}\n\n"
                    elif evt.get("type") == "error":
                        yield f"data: {json.dumps({'error': evt})}\n\n"
                final_chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": ready_model.id,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                yield f"data: {json.dumps(final_chunk)}\n\n"
                yield "data: [DONE]\n\n"

        return StreamingResponse(_stream(), media_type="text/event-stream")

    parts: list[str] = []
    async with orchestrator.acquire_session_slot("default"):
        ready_model = await orchestrator.ensure_model_ready(
            model.id, conversation_id="default"
        )
        async for evt in orchestrator.run_chat(
            conversation_id="default",
            model=ready_model,
            messages=req.messages,
            params=params,
        ):
            if evt.get("type") == "token":
                parts.append(evt.get("text", ""))
            elif evt.get("type") == "error":
                raise HTTPException(status_code=500, detail=evt.get("message", "Inference error"))

    return JSONResponse(
        {
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": ready_model.id,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "".join(parts).strip()},
                    "finish_reason": "stop",
                }
            ],
        }
    )


@router.post("/images/edits")
async def v1_images_edits(
    request: Request,
    prompt: str = Form(...),
    model: str = Form(...),
    image: UploadFile = File(...),
    num_inference_steps: int | None = Form(None),
    true_cfg_scale: float | None = Form(None),
    guidance_scale: float | None = Form(None),
    lora_scale: float | None = Form(None),
    seed: int | None = Form(None),
) -> dict[str, Any]:
    registry = request.app.state.registry
    orchestrator = request.app.state.orchestrator
    try:
        model_cfg = registry.require_model(model)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    raw = await image.read()
    params: dict[str, Any] = {}
    if num_inference_steps is not None:
        params["num_inference_steps"] = num_inference_steps
    if true_cfg_scale is not None:
        params["true_cfg_scale"] = true_cfg_scale
    if guidance_scale is not None:
        params["guidance_scale"] = guidance_scale
    if lora_scale is not None:
        params["lora_scale"] = lora_scale
    if seed is not None:
        params["seed"] = seed

    images_out: list[dict[str, Any]] = []
    async with orchestrator.acquire_session_slot("default"):
        ready_model = await orchestrator.ensure_model_ready(
            model_cfg.id, conversation_id="default"
        )
        async for evt in orchestrator.run_image_edit(
            conversation_id="default",
            model=ready_model,
            prompt=prompt,
            input_images_b64=[
                {
                    "data_b64": base64.b64encode(raw).decode("ascii"),
                    "mime_type": image.content_type or "image/png",
                }
            ],
            params=params,
        ):
            if evt.get("type") == "image":
                images_out.append({"b64_json": evt["data_b64"], "seed": evt.get("seed")})
            elif evt.get("type") == "error":
                raise HTTPException(status_code=500, detail=evt.get("message", "Image edit error"))

    return {"created": int(time.time()), "data": images_out}
