"""Runtime lifecycle, Drive OAuth, usage, and SSE telemetry endpoints (`/api/runtime`)."""

from __future__ import annotations

from collections.abc import AsyncIterator

from fastapi import APIRouter, Body, HTTPException, Query, Request, status
from fastapi.responses import StreamingResponse

from app.model_registry import RegistryValidationError
from app.runtime_orchestrator import session_name_for
from app.schemas import (
    DriveAuthCompleteRequest,
    RuntimeStartRequest,
    RuntimeStatus,
    RuntimeStopRequest,
    RuntimeSwitchRequest,
    UsageInfo,
)
from app.sse import format_sse


router = APIRouter(prefix="/api/runtime", tags=["runtime"])


@router.get("/status", response_model=RuntimeStatus)
async def runtime_status(
    request: Request,
    conversation_id: str | None = Query(default=None),
) -> RuntimeStatus:
    return request.app.state.orchestrator.snapshot(conversation_id)


@router.post("/start", status_code=status.HTTP_202_ACCEPTED)
async def start_runtime(req: RuntimeStartRequest, request: Request) -> dict[str, str]:
    orchestrator = request.app.state.orchestrator
    registry = request.app.state.registry
    try:
        model = registry.require_model(req.model_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RegistryValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    await orchestrator.start_in_background(
        model.id,
        conversation_id=req.conversation_id,
        use_drive_cache=req.use_drive_cache,
    )
    return {
        "state": "PROVISIONING",
        "conversation_id": req.conversation_id,
        "session_name": session_name_for(req.conversation_id, model.gpu),
        "model_id": model.id,
    }


@router.post("/switch", status_code=status.HTTP_202_ACCEPTED)
async def switch_runtime(req: RuntimeSwitchRequest, request: Request) -> dict[str, str | None]:
    orchestrator = request.app.state.orchestrator
    registry = request.app.state.registry
    try:
        target = registry.require_model(req.model_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    sess = orchestrator.get_session(req.conversation_id)
    prev_model = sess.active_model_id
    mode = "hot_swap" if sess.gpu == target.gpu and sess.tunnel_connected else "provision"
    await orchestrator.start_in_background(
        target.id,
        conversation_id=req.conversation_id,
        use_drive_cache=req.use_drive_cache,
    )
    return {
        "mode": mode,
        "conversation_id": req.conversation_id,
        "from_model": prev_model,
        "to_model": target.id,
    }


@router.post("/stop", response_model=RuntimeStatus)
async def stop_runtime(
    request: Request,
    req: RuntimeStopRequest | None = Body(default=None),
) -> RuntimeStatus:
    orchestrator = request.app.state.orchestrator
    if req is not None and req.conversation_id and not req.all:
        return await orchestrator.stop_runtime(
            conversation_id=req.conversation_id,
            all_sessions=False,
            reason="manual",
        )
    return await orchestrator.stop_runtime(
        conversation_id=None,
        all_sessions=True,
        reason="manual",
    )


@router.post("/drive-auth/start")
async def drive_auth_start(
    request: Request,
    conversation_id: str | None = Query(default=None),
) -> dict[str, str | None]:
    snap = request.app.state.orchestrator.snapshot(conversation_id)
    return {
        "state": snap.state.value,
        "conversation_id": snap.conversation_id,
        "drive_auth_url": snap.drive_auth_url,
    }


@router.post("/drive-auth/complete")
async def drive_auth_complete(
    req: DriveAuthCompleteRequest, request: Request
) -> dict[str, object]:
    await request.app.state.orchestrator.complete_drive_auth(
        conversation_id=req.conversation_id,
        skip_drive=req.skip_drive,
    )
    return {
        "accepted": True,
        "conversation_id": req.conversation_id,
        "skip_drive": req.skip_drive,
    }


@router.get("/usage", response_model=UsageInfo)
async def runtime_usage(request: Request) -> UsageInfo:
    orchestrator = request.app.state.orchestrator
    try:
        return await orchestrator.refresh_usage()
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Failed to query colab usage: {exc}") from exc


@router.get("/logs")
async def runtime_logs(request: Request) -> dict[str, list[dict[str, str]]]:
    return {"logs": request.app.state.orchestrator.get_logs()}


@router.get("/events")
async def runtime_events(request: Request) -> StreamingResponse:
    orchestrator = request.app.state.orchestrator

    async def _gen() -> AsyncIterator[str]:
        async for item in orchestrator.subscribe_events():
            if await request.is_disconnected():
                break
            yield format_sse(item["event"], item["data"])

    return StreamingResponse(
        _gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
