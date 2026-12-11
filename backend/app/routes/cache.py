"""Google Drive cache inspection & eviction endpoints (`/api/cache`)."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from app.schemas import DriveCacheStatus


router = APIRouter(prefix="/api/cache", tags=["cache"])


@router.get("/drive", response_model=DriveCacheStatus)
async def get_drive_cache(request: Request) -> DriveCacheStatus:
    return await request.app.state.orchestrator.get_drive_cache_status()


@router.delete("/drive/{model_id}")
async def delete_drive_cache(model_id: str, request: Request) -> dict[str, object]:
    try:
        return await request.app.state.orchestrator.delete_drive_cache_model(model_id)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
