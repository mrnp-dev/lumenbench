"""Local image upload & retrieval endpoints (`/api/media`)."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import Response

from app.media_store import MediaValidationError, detect_audio_mime, detect_video_mime
from app.schemas import ArtifactOut, MediaAssetOut


router = APIRouter(prefix="/api/media", tags=["media"])


@router.get("", response_model=list[ArtifactOut])
async def list_media(
    request: Request,
    role: Literal["input", "output"] | None = Query(default=None),
    conversation_id: str | None = Query(default=None),
    model_id: str | None = Query(default=None),
) -> list[ArtifactOut]:
    """List all uploaded & generated media with origin metadata (Artifacts gallery)."""
    return await request.app.state.db.list_artifacts(
        role=role,
        conversation_id=conversation_id,
        model_id=model_id,
    )


@router.post("/upload", response_model=MediaAssetOut)
async def upload_media(
    request: Request,
    file: UploadFile = File(...),
    width: int | None = Form(default=None),
    height: int | None = Form(default=None),
    source_video_id: str | None = Form(default=None),
) -> MediaAssetOut:
    """Upload an image (PNG/JPEG/WEBP), a video (MP4/MOV/WebM) or audio (WAV/MP3/FLAC/OGG/M4A). Videos can't be decoded
    server-side, so the browser may pass their dimensions."""
    raw = await file.read()
    store = request.app.state.media_store
    try:
        if (file.content_type or "").startswith("audio/") or detect_audio_mime(raw):
            return await store.save_audio_bytes(raw, declared_mime=file.content_type, role="input")
        if (file.content_type or "").startswith("video/") or detect_video_mime(raw):
            return await store.save_video_bytes(raw, role="input", width=width, height=height)
        meta = None
        if source_video_id:
            # Only link frames to videos that really exist, so the badge never lies.
            src = await request.app.state.db.get_media_row(source_video_id)
            if src is None or not str(src["mime_type"]).startswith("video/"):
                raise HTTPException(status_code=400, detail="source_video_id is not a stored video.")
            meta = {"source_video_id": source_video_id}
        return await store.save_image_bytes(
            raw,
            role="input",
            mime_type=file.content_type,
            meta=meta,
        )
    except MediaValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/{media_id}")
async def get_media(media_id: str, request: Request) -> Response:
    found = await request.app.state.media_store.read_media_bytes(media_id)
    if found is None:
        raise HTTPException(status_code=404, detail="Media asset not found.")
    raw, mime = found
    return Response(
        content=raw,
        media_type=mime,
        headers={"Cache-Control": "public, max-age=31536000"},
    )


@router.delete("/{media_id}")
async def delete_media(media_id: str, request: Request) -> dict[str, bool]:
    deleted = await request.app.state.media_store.delete_media(media_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Media asset not found.")
    return {"deleted": True}
