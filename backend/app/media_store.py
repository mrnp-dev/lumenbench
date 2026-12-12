"""Local filesystem media validation and storage."""

from __future__ import annotations

import hashlib
import io
import uuid
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from app.db import Database
from app.schemas import MediaAssetOut


ALLOWED_MIME_TYPES: dict[str, str] = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/webp": "webp",
}
MAX_IMAGE_BYTES = 25 * 1024 * 1024  # 25 MB
VIDEO_MIME_TYPES: dict[str, str] = {"video/mp4": "mp4", "video/webm": "webm", "video/quicktime": "mov"}


def detect_video_mime(raw: bytes) -> str | None:
    """Identify MP4/MOV (ISO-BMFF `ftyp` box) or WebM (EBML header) from the first bytes."""
    if len(raw) >= 12 and raw[4:8] == b"ftyp":
        return "video/quicktime" if raw[8:12] == b"qt  " else "video/mp4"
    if raw[:4] == b"\x1a\x45\xdf\xa3":
        return "video/webm"
    return None
MAX_VIDEO_BYTES = 300 * 1024 * 1024  # 300 MB

AUDIO_MIME_TYPES: dict[str, str] = {
    "audio/wav": "wav",
    "audio/mpeg": "mp3",
    "audio/flac": "flac",
    "audio/ogg": "ogg",
    "audio/mp4": "m4a",
    "audio/webm": "webm",
}
MAX_AUDIO_BYTES = 100 * 1024 * 1024  # 100 MB
# Browsers and tools label the same formats differently.
_AUDIO_ALIASES = {
    "audio/x-wav": "audio/wav", "audio/wave": "audio/wav", "audio/vnd.wave": "audio/wav",
    "audio/mp3": "audio/mpeg", "audio/x-flac": "audio/flac", "audio/x-m4a": "audio/mp4", "audio/m4a": "audio/mp4",
    "application/ogg": "audio/ogg",
}


def detect_audio_mime(raw: bytes, declared: str | None = None) -> str | None:
    """Identify WAV/MP3/FLAC/OGG from magic bytes. MP4/M4A and WebM share headers with video, so those
    are only accepted when the upload is declared as audio."""
    if raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        return "audio/wav"
    if raw[:3] == b"ID3" or (len(raw) > 2 and raw[0] == 0xFF and raw[1] & 0xE0 == 0xE0):
        return "audio/mpeg"
    if raw[:4] == b"fLaC":
        return "audio/flac"
    if raw[:4] == b"OggS":
        return "audio/ogg"
    declared = _AUDIO_ALIASES.get((declared or "").lower(), (declared or "").lower())
    if declared in ("audio/mp4", "audio/webm") and (detect_video_mime(raw) is not None):
        return declared
    return None


class MediaValidationError(ValueError):
    """Raised when uploaded or generated media fails validation."""


class MediaStore:
    """Stores input and generated images locally under `data/media/`."""

    def __init__(self, media_dir: Path, db: Database) -> None:
        self.media_dir = media_dir.resolve()
        self.db = db
        self.media_dir.mkdir(parents=True, exist_ok=True)

    def _safe_path(self, rel_name: str) -> Path:
        target = (self.media_dir / rel_name).resolve()
        if target.parent != self.media_dir:
            raise MediaValidationError("Invalid media path traversal detected.")
        return target

    async def save_image_bytes(
        self,
        raw_bytes: bytes,
        *,
        role: str = "input",
        mime_type: str | None = None,
        conversation_id: str | None = None,
        model_id: str | None = None,
        prompt: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> MediaAssetOut:
        if not raw_bytes:
            raise MediaValidationError("Empty media upload.")
        if len(raw_bytes) > MAX_IMAGE_BYTES:
            raise MediaValidationError(
                f"Image exceeds max size of {MAX_IMAGE_BYTES // (1024 * 1024)} MB."
            )

        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                img.verify()
            with Image.open(io.BytesIO(raw_bytes)) as img2:
                width, height = img2.size
                detected_format = (img2.format or "").upper()
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
            # Pillow raises SyntaxError for corrupt PNG chunks (e.g. a bad CRC).
            raise MediaValidationError(f"Invalid image file: {exc}") from exc

        format_to_mime = {
            "PNG": "image/png",
            "JPEG": "image/jpeg",
            "WEBP": "image/webp",
        }
        resolved_mime = format_to_mime.get(detected_format) or mime_type or ""
        if resolved_mime not in ALLOWED_MIME_TYPES:
            raise MediaValidationError(
                f"Unsupported image format '{detected_format or resolved_mime}'. Allowed: PNG, JPEG, WEBP."
            )

        ext = ALLOWED_MIME_TYPES[resolved_mime]
        media_id = f"med_{uuid.uuid4().hex[:16]}"
        filename = f"{media_id}.{ext}"
        dest = self._safe_path(filename)
        dest.write_bytes(raw_bytes)

        digest = hashlib.sha256(raw_bytes).hexdigest()
        return await self.db.insert_media_asset(
            media_id=media_id,
            role=role,
            mime_type=resolved_mime,
            file_path=filename,
            width=width,
            height=height,
            size_bytes=len(raw_bytes),
            sha256=digest,
            conversation_id=conversation_id,
            model_id=model_id,
            prompt=prompt,
            meta=meta,
        )

    async def save_video_bytes(
        self,
        raw_bytes: bytes,
        *,
        width: int | None = None,
        height: int | None = None,
        role: str = "output",
        conversation_id: str | None = None,
        model_id: str | None = None,
        prompt: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> MediaAssetOut:
        """Store an MP4, MOV or WebM video (format detected from its header bytes)."""
        if not raw_bytes:
            raise MediaValidationError("Empty video.")
        if len(raw_bytes) > MAX_VIDEO_BYTES:
            raise MediaValidationError(f"Video exceeds max size of {MAX_VIDEO_BYTES // (1024 * 1024)} MB.")
        mime = detect_video_mime(raw_bytes)
        if mime is None:
            raise MediaValidationError("Unsupported video: use MP4, MOV or WebM.")
        media_id = f"med_{uuid.uuid4().hex[:16]}"
        filename = f"{media_id}.{VIDEO_MIME_TYPES[mime]}"
        self._safe_path(filename).write_bytes(raw_bytes)
        return await self.db.insert_media_asset(
            media_id=media_id,
            role=role,
            mime_type=mime,
            file_path=filename,
            width=width,
            height=height,
            size_bytes=len(raw_bytes),
            sha256=hashlib.sha256(raw_bytes).hexdigest(),
            conversation_id=conversation_id,
            model_id=model_id,
            prompt=prompt,
            meta=meta,
        )

    async def save_audio_bytes(
        self,
        raw_bytes: bytes,
        *,
        declared_mime: str | None = None,
        role: str = "input",
        conversation_id: str | None = None,
        model_id: str | None = None,
        prompt: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> MediaAssetOut:
        """Store WAV, MP3, FLAC, OGG, M4A or WebM audio (format detected from its header bytes)."""
        if not raw_bytes:
            raise MediaValidationError("Empty audio.")
        if len(raw_bytes) > MAX_AUDIO_BYTES:
            raise MediaValidationError(f"Audio exceeds max size of {MAX_AUDIO_BYTES // (1024 * 1024)} MB.")
        mime = detect_audio_mime(raw_bytes, declared_mime)
        if mime is None:
            raise MediaValidationError("Unsupported audio: use WAV, MP3, FLAC, OGG, M4A or WebM.")
        media_id = f"med_{uuid.uuid4().hex[:16]}"
        filename = f"{media_id}.{AUDIO_MIME_TYPES[mime]}"
        self._safe_path(filename).write_bytes(raw_bytes)
        return await self.db.insert_media_asset(
            media_id=media_id,
            role=role,
            mime_type=mime,
            file_path=filename,
            width=None,
            height=None,
            size_bytes=len(raw_bytes),
            sha256=hashlib.sha256(raw_bytes).hexdigest(),
            conversation_id=conversation_id,
            model_id=model_id,
            prompt=prompt,
            meta=meta,
        )

    async def read_media_bytes(self, media_id: str) -> tuple[bytes, str] | None:
        row = await self.db.get_media_row(media_id)
        if row is None:
            return None
        path = self._safe_path(row["file_path"])
        if not path.exists():
            return None
        return path.read_bytes(), row["mime_type"]

    async def delete_media(self, media_id: str) -> bool:
        rel = await self.db.delete_media_asset(media_id)
        if rel is None:
            return False
        try:
            self._safe_path(rel).unlink(missing_ok=True)
        except MediaValidationError:
            pass
        return True
