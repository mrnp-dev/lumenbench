"""Async SQLite persistence layer for conversations, messages, media, logs, and settings."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import aiosqlite

from app.schemas import ArtifactOut, ConversationOut, MediaAssetOut, MessageOut


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    model_id TEXT NOT NULL,
    system_prompt TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
    model_id TEXT NOT NULL,
    content TEXT NOT NULL DEFAULT '',
    params_json TEXT,
    metrics_json TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_conv_created
    ON messages(conversation_id, created_at);

CREATE TABLE IF NOT EXISTS media_assets (
    id TEXT PRIMARY KEY,
    role TEXT NOT NULL CHECK (role IN ('input', 'output')),
    mime_type TEXT NOT NULL,
    file_path TEXT NOT NULL,
    width INTEGER,
    height INTEGER,
    size_bytes INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS message_media (
    message_id TEXT NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
    media_id TEXT NOT NULL REFERENCES media_assets(id) ON DELETE CASCADE,
    position INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (message_id, media_id, position)
);

CREATE TABLE IF NOT EXISTS runtime_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_name TEXT,
    event_type TEXT NOT NULL,
    model_id TEXT,
    gpu TEXT,
    cu_balance REAL,
    details_json TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

-- Generations in flight. A row outlives a gateway restart, so the restarted gateway can resume
-- it: replay the worker's buffered job ('dispatched') or run it again ('queued').
CREATE TABLE IF NOT EXISTS pending_jobs (
    id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    content TEXT NOT NULL,
    params_json TEXT NOT NULL,
    input_media_ids_json TEXT NOT NULL,
    use_drive_cache INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL DEFAULT 'queued',
    created_at TEXT NOT NULL
);
"""


def _source_video_id(meta_json: str | None) -> str | None:
    if not meta_json:
        return None
    try:
        meta = json.loads(meta_json)
    except ValueError:
        return None
    value = meta.get("source_video_id") if isinstance(meta, dict) else None
    return value if isinstance(value, str) else None


class Database:
    """Async SQLite repository."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._conn: aiosqlite.Connection | None = None

    async def connect(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(str(self.db_path))
        self._conn.row_factory = aiosqlite.Row
        await self._conn.executescript(SCHEMA_SQL)
        await self._migrate_media_origin_columns()
        await self._conn.commit()

    # ── Pending generation jobs ──────────────────────────────────────────────

    async def add_pending_job(
        self,
        *,
        job_id: str,
        conversation_id: str,
        model_id: str,
        content: str,
        params: dict[str, Any],
        input_media_ids: list[str],
        use_drive_cache: bool,
    ) -> None:
        await self.conn.execute(
            """
            INSERT INTO pending_jobs (id, conversation_id, model_id, content, params_json,
                                      input_media_ids_json, use_drive_cache, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, 'queued', ?)
            """,
            (
                job_id, conversation_id, model_id, content, json.dumps(params),
                json.dumps(input_media_ids), 1 if use_drive_cache else 0, utc_now_iso(),
            ),
        )
        await self.conn.commit()

    async def mark_pending_job(self, job_id: str, status: str) -> None:
        await self.conn.execute("UPDATE pending_jobs SET status = ? WHERE id = ?", (status, job_id))
        await self.conn.commit()

    async def delete_pending_job(self, job_id: str) -> None:
        await self.conn.execute("DELETE FROM pending_jobs WHERE id = ?", (job_id,))
        await self.conn.commit()

    async def list_pending_jobs(self) -> list[dict[str, Any]]:
        async with self.conn.execute("SELECT * FROM pending_jobs ORDER BY created_at ASC") as cur:
            rows = await cur.fetchall()
        return [
            {
                "id": r["id"],
                "conversation_id": r["conversation_id"],
                "model_id": r["model_id"],
                "content": r["content"],
                "params": json.loads(r["params_json"] or "{}"),
                "input_media_ids": json.loads(r["input_media_ids_json"] or "[]"),
                "use_drive_cache": bool(r["use_drive_cache"]),
                "status": r["status"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    # Additive, idempotent migration: origin metadata lets the Artifacts gallery keep
    # prompt/model/chat context even after messages are replaced by an edit-and-rerun.
    _MEDIA_ORIGIN_COLUMNS: tuple[tuple[str, str], ...] = (
        ("conversation_id", "TEXT"),
        ("model_id", "TEXT"),
        ("prompt", "TEXT"),
        ("meta_json", "TEXT"),
    )

    async def _migrate_media_origin_columns(self) -> None:
        async with self.conn.execute("PRAGMA table_info(media_assets)") as cur:
            existing = {r["name"] for r in await cur.fetchall()}
        added = False
        for name, col_type in self._MEDIA_ORIGIN_COLUMNS:
            if name not in existing:
                await self.conn.execute(f"ALTER TABLE media_assets ADD COLUMN {name} {col_type}")
                added = True
        if added:
            await self._backfill_media_origins()

    async def _backfill_media_origins(self) -> None:
        """Derive origin metadata for assets created before the origin columns existed."""
        async with self.conn.execute(
            """
            SELECT ma.id AS media_id, ma.role AS media_role,
                   m.id AS message_id, m.rowid AS msg_rowid, m.conversation_id, m.model_id,
                   m.content, m.params_json, m.metrics_json
            FROM media_assets ma
            JOIN message_media mm ON mm.media_id = ma.id
            JOIN messages m ON m.id = mm.message_id
            WHERE ma.conversation_id IS NULL
            ORDER BY m.created_at ASC, m.rowid ASC
            """
        ) as cur:
            rows = await cur.fetchall()
        seen: set[str] = set()
        for r in rows:
            if r["media_id"] in seen:
                continue
            seen.add(r["media_id"])
            prompt = r["content"]
            params = json.loads(r["params_json"] or "{}")
            metrics = json.loads(r["metrics_json"] or "{}")
            if r["media_role"] == "output":
                async with self.conn.execute(
                    """
                    SELECT content FROM messages
                    WHERE conversation_id = ? AND role = 'user' AND rowid < ?
                    ORDER BY rowid DESC LIMIT 1
                    """,
                    (r["conversation_id"], r["msg_rowid"]),
                ) as cur2:
                    prev = await cur2.fetchone()
                prompt = prev["content"] if prev is not None else None
            await self.conn.execute(
                """
                UPDATE media_assets
                SET conversation_id = ?, model_id = ?, prompt = ?, meta_json = ?
                WHERE id = ?
                """,
                (
                    r["conversation_id"],
                    r["model_id"],
                    prompt,
                    json.dumps({"seed": metrics.get("seed"), "params": params}),
                    r["media_id"],
                ),
            )

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    @property
    def conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("Database is not connected")
        return self._conn

    # ── Conversations ────────────────────────────────────────────────────────

    async def create_conversation(
        self, model_id: str, title: str = "New Conversation", system_prompt: str | None = None
    ) -> ConversationOut:
        conv_id = f"conv_{uuid.uuid4().hex[:16]}"
        now = utc_now_iso()
        await self.conn.execute(
            """
            INSERT INTO conversations (id, title, model_id, system_prompt, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (conv_id, title, model_id, system_prompt, now, now),
        )
        await self.conn.commit()
        return ConversationOut(
            id=conv_id,
            title=title,
            model_id=model_id,
            system_prompt=system_prompt,
            created_at=now,
            updated_at=now,
            messages=[],
        )

    async def list_conversations(self) -> list[ConversationOut]:
        async with self.conn.execute(
            "SELECT * FROM conversations ORDER BY updated_at DESC"
        ) as cur:
            rows = await cur.fetchall()
        return [
            ConversationOut(
                id=r["id"],
                title=r["title"],
                model_id=r["model_id"],
                system_prompt=r["system_prompt"],
                created_at=r["created_at"],
                updated_at=r["updated_at"],
            )
            for r in rows
        ]

    async def get_conversation(
        self, conv_id: str, include_messages: bool = True
    ) -> ConversationOut | None:
        async with self.conn.execute(
            "SELECT * FROM conversations WHERE id = ?", (conv_id,)
        ) as cur:
            row = await cur.fetchone()
        if row is None:
            return None
        messages = await self.list_messages(conv_id) if include_messages else None
        return ConversationOut(
            id=row["id"],
            title=row["title"],
            model_id=row["model_id"],
            system_prompt=row["system_prompt"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            messages=messages,
        )

    async def update_conversation(
        self,
        conv_id: str,
        *,
        title: str | None = None,
        model_id: str | None = None,
        system_prompt: str | None = None,
    ) -> ConversationOut | None:
        existing = await self.get_conversation(conv_id, include_messages=False)
        if existing is None:
            return None
        new_title = title if title is not None else existing.title
        new_model = model_id if model_id is not None else existing.model_id
        new_sys = system_prompt if system_prompt is not None else existing.system_prompt
        now = utc_now_iso()
        await self.conn.execute(
            """
            UPDATE conversations
            SET title = ?, model_id = ?, system_prompt = ?, updated_at = ?
            WHERE id = ?
            """,
            (new_title, new_model, new_sys, now, conv_id),
        )
        await self.conn.commit()
        return await self.get_conversation(conv_id, include_messages=True)

    async def delete_conversation(self, conv_id: str) -> bool:
        cur = await self.conn.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))
        await self.conn.commit()
        return cur.rowcount > 0

    # ── Messages ─────────────────────────────────────────────────────────────

    async def add_message(
        self,
        conversation_id: str,
        role: str,
        model_id: str,
        content: str,
        *,
        params: dict[str, Any] | None = None,
        metrics: dict[str, Any] | None = None,
        media_ids: list[str] | None = None,
    ) -> MessageOut:
        msg_id = f"msg_{uuid.uuid4().hex[:16]}"
        now = utc_now_iso()
        await self.conn.execute(
            """
            INSERT INTO messages (id, conversation_id, role, model_id, content, params_json, metrics_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                msg_id,
                conversation_id,
                role,
                model_id,
                content,
                json.dumps(params or {}),
                json.dumps(metrics or {}),
                now,
            ),
        )
        for pos, media_id in enumerate(media_ids or []):
            await self.conn.execute(
                """
                INSERT INTO message_media (message_id, media_id, position)
                VALUES (?, ?, ?)
                """,
                (msg_id, media_id, pos),
            )
            if role == "user":
                await self.conn.execute(
                    """
                    UPDATE media_assets
                    SET conversation_id = ?, model_id = ?, prompt = ?
                    WHERE id = ? AND conversation_id IS NULL
                    """,
                    (conversation_id, model_id, content, media_id),
                )
        await self.conn.execute(
            "UPDATE conversations SET updated_at = ?, model_id = ? WHERE id = ?",
            (now, model_id, conversation_id),
        )
        await self.conn.commit()
        media = await self._get_media_for_message(msg_id)
        return MessageOut(
            id=msg_id,
            conversation_id=conversation_id,
            role=role,  # type: ignore[arg-type]
            model_id=model_id,
            content=content,
            params=params or {},
            metrics=metrics or {},
            media=media,
            created_at=now,
        )

    async def list_messages(self, conversation_id: str) -> list[MessageOut]:
        async with self.conn.execute(
            """
            SELECT * FROM messages
            WHERE conversation_id = ?
            ORDER BY created_at ASC, rowid ASC
            """,
            (conversation_id,),
        ) as cur:
            rows = await cur.fetchall()
        out: list[MessageOut] = []
        for r in rows:
            media = await self._get_media_for_message(r["id"])
            out.append(
                MessageOut(
                    id=r["id"],
                    conversation_id=r["conversation_id"],
                    role=r["role"],
                    model_id=r["model_id"],
                    content=r["content"],
                    params=json.loads(r["params_json"] or "{}"),
                    metrics=json.loads(r["metrics_json"] or "{}"),
                    media=media,
                    created_at=r["created_at"],
                )
            )
        return out

    async def get_message(self, message_id: str) -> MessageOut | None:
        async with self.conn.execute(
            "SELECT conversation_id FROM messages WHERE id = ?", (message_id,)
        ) as cur:
            row = await cur.fetchone()
        if row is None:
            return None
        for msg in await self.list_messages(row["conversation_id"]):
            if msg.id == message_id:
                return msg
        return None

    async def truncate_messages_from(self, conversation_id: str, message_id: str) -> int:
        """Delete `message_id` and every later message in the conversation.

        Media assets are kept (they stay visible in the Artifacts gallery); only the
        message links are removed. Returns the number of deleted messages.
        """
        async with self.conn.execute(
            "SELECT rowid, created_at FROM messages WHERE id = ? AND conversation_id = ?",
            (message_id, conversation_id),
        ) as cur:
            anchor = await cur.fetchone()
        if anchor is None:
            return 0
        cur = await self.conn.execute(
            """
            DELETE FROM messages
            WHERE conversation_id = ?
              AND (created_at > ? OR (created_at = ? AND rowid >= ?))
            """,
            (conversation_id, anchor["created_at"], anchor["created_at"], anchor["rowid"]),
        )
        await self.conn.commit()
        return cur.rowcount

    async def _get_media_for_message(self, message_id: str) -> list[MediaAssetOut]:
        async with self.conn.execute(
            """
            SELECT ma.* FROM media_assets ma
            JOIN message_media mm ON mm.media_id = ma.id
            WHERE mm.message_id = ?
            ORDER BY mm.position ASC
            """,
            (message_id,),
        ) as cur:
            rows = await cur.fetchall()
        return [
            MediaAssetOut(
                id=r["id"],
                role=r["role"],
                mime_type=r["mime_type"],
                url=f"/api/media/{r['id']}",
                width=r["width"],
                height=r["height"],
                size_bytes=r["size_bytes"],
                created_at=r["created_at"],
                source_video_id=_source_video_id(r["meta_json"] if "meta_json" in r.keys() else None),
            )
            for r in rows
        ]

    # ── Media Assets ─────────────────────────────────────────────────────────

    async def insert_media_asset(
        self,
        *,
        media_id: str,
        role: str,
        mime_type: str,
        file_path: str,
        width: int | None,
        height: int | None,
        size_bytes: int,
        sha256: str,
        conversation_id: str | None = None,
        model_id: str | None = None,
        prompt: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> MediaAssetOut:
        now = utc_now_iso()
        await self.conn.execute(
            """
            INSERT INTO media_assets (
                id, role, mime_type, file_path, width, height, size_bytes, sha256, created_at,
                conversation_id, model_id, prompt, meta_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                media_id, role, mime_type, file_path, width, height, size_bytes, sha256, now,
                conversation_id, model_id, prompt, json.dumps(meta) if meta is not None else None,
            ),
        )
        await self.conn.commit()
        return MediaAssetOut(
            id=media_id,
            role=role,  # type: ignore[arg-type]
            mime_type=mime_type,
            url=f"/api/media/{media_id}",
            width=width,
            height=height,
            size_bytes=size_bytes,
            created_at=now,
            source_video_id=(meta or {}).get("source_video_id"),
        )

    async def get_media_row(self, media_id: str) -> dict[str, Any] | None:
        async with self.conn.execute(
            "SELECT * FROM media_assets WHERE id = ?", (media_id,)
        ) as cur:
            row = await cur.fetchone()
        return dict(row) if row is not None else None

    async def list_artifacts(
        self,
        *,
        role: str | None = None,
        conversation_id: str | None = None,
        model_id: str | None = None,
    ) -> list[ArtifactOut]:
        clauses: list[str] = []
        args: list[Any] = []
        if role:
            clauses.append("ma.role = ?")
            args.append(role)
        if conversation_id:
            clauses.append("ma.conversation_id = ?")
            args.append(conversation_id)
        if model_id:
            clauses.append("ma.model_id = ?")
            args.append(model_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        async with self.conn.execute(
            f"""
            SELECT ma.*, c.title AS conversation_title, c.id AS conv_exists,
                   (SELECT COUNT(*) FROM message_media mm WHERE mm.media_id = ma.id) AS link_count
            FROM media_assets ma
            LEFT JOIN conversations c ON c.id = ma.conversation_id
            {where}
            ORDER BY ma.created_at DESC
            """,
            args,
        ) as cur:
            rows = await cur.fetchall()
        out: list[ArtifactOut] = []
        for r in rows:
            meta = json.loads(r["meta_json"] or "{}")
            seed = meta.get("seed")
            out.append(
                ArtifactOut(
                    id=r["id"],
                    role=r["role"],
                    mime_type=r["mime_type"],
                    url=f"/api/media/{r['id']}",
                    width=r["width"],
                    height=r["height"],
                    size_bytes=r["size_bytes"],
                    created_at=r["created_at"],
                    category="generated" if r["role"] == "output" else "uploaded",
                    conversation_id=r["conversation_id"],
                    conversation_title=r["conversation_title"],
                    conversation_exists=r["conv_exists"] is not None,
                    model_id=r["model_id"],
                    prompt=r["prompt"],
                    seed=int(seed) if isinstance(seed, (int, float)) else None,
                    params=meta.get("params") or {},
                    linked_message_count=int(r["link_count"] or 0),
                    source_video_id=meta.get("source_video_id") if isinstance(meta.get("source_video_id"), str) else None,
                )
            )
        return out

    async def delete_media_asset(self, media_id: str) -> str | None:
        """Delete a media row (and its message links). Returns its file path, if found."""
        row = await self.get_media_row(media_id)
        if row is None:
            return None
        await self.conn.execute("DELETE FROM message_media WHERE media_id = ?", (media_id,))
        await self.conn.execute("DELETE FROM media_assets WHERE id = ?", (media_id,))
        await self.conn.commit()
        return str(row["file_path"])

    # ── Runtime Logs & Settings ──────────────────────────────────────────────

    async def add_runtime_log(
        self,
        *,
        event_type: str,
        session_name: str | None = None,
        model_id: str | None = None,
        gpu: str | None = None,
        cu_balance: float | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        now = utc_now_iso()
        await self.conn.execute(
            """
            INSERT INTO runtime_logs (session_name, event_type, model_id, gpu, cu_balance, details_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_name,
                event_type,
                model_id,
                gpu,
                cu_balance,
                json.dumps(details or {}),
                now,
            ),
        )
        await self.conn.commit()

    async def list_runtime_logs(self, limit: int = 100) -> list[dict[str, Any]]:
        async with self.conn.execute(
            "SELECT * FROM runtime_logs ORDER BY id DESC LIMIT ?", (limit,)
        ) as cur:
            rows = await cur.fetchall()
        return [
            {
                "id": r["id"],
                "session_name": r["session_name"],
                "event_type": r["event_type"],
                "model_id": r["model_id"],
                "gpu": r["gpu"],
                "cu_balance": r["cu_balance"],
                "details": json.loads(r["details_json"] or "{}"),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    async def get_all_settings(self) -> dict[str, Any]:
        async with self.conn.execute("SELECT key, value_json FROM settings") as cur:
            rows = await cur.fetchall()
        return {r["key"]: json.loads(r["value_json"]) for r in rows}

    async def set_setting(self, key: str, value: Any) -> None:
        now = utc_now_iso()
        await self.conn.execute(
            """
            INSERT INTO settings (key, value_json, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET
                value_json = excluded.value_json,
                updated_at = excluded.updated_at
            """,
            (key, json.dumps(value), now),
        )
        await self.conn.commit()
