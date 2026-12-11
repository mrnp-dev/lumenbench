"""Tests for SQLite Database and local MediaStore validation."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image

from app.db import Database
from app.media_store import MediaStore, MediaValidationError


def _make_png_bytes(width: int = 32, height: int = 24) -> bytes:
    img = Image.new("RGB", (width, height), color=(12, 90, 200))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


async def test_db_conversations_messages_and_cascade(tmp_path: Path) -> None:
    db = Database(tmp_path / "test.db")
    await db.connect()
    try:
        conv = await db.create_conversation("example-chat-gguf", title="Test Chat")
        media = await db.insert_media_asset(
            media_id="med_abc123",
            role="input",
            mime_type="image/png",
            file_path="med_abc123.png",
            width=32,
            height=24,
            size_bytes=123,
            sha256="deadbeef",
        )
        msg = await db.add_message(
            conv.id,
            "user",
            "example-chat-gguf",
            "Hello world",
            media_ids=[media.id],
        )
        assert len(msg.media) == 1
        assert msg.media[0].url == "/api/media/med_abc123"

        fetched = await db.get_conversation(conv.id, include_messages=True)
        assert fetched is not None
        assert len(fetched.messages or []) == 1

        await db.set_setting("idle_timeout_minutes", 25)
        settings = await db.get_all_settings()
        assert settings["idle_timeout_minutes"] == 25

        assert await db.delete_conversation(conv.id) is True
        assert await db.list_messages(conv.id) == []
    finally:
        await db.close()


async def test_media_store_validates_images_and_blocks_traversal(tmp_path: Path) -> None:
    db = Database(tmp_path / "media.db")
    await db.connect()
    try:
        store = MediaStore(tmp_path / "media", db)
        asset = await store.save_image_bytes(_make_png_bytes(40, 30), role="input")
        assert asset.width == 40
        assert asset.height == 30
        assert asset.mime_type == "image/png"

        loaded = await store.read_media_bytes(asset.id)
        assert loaded is not None
        raw, mime = loaded
        assert mime == "image/png"
        assert len(raw) == asset.size_bytes

        with pytest.raises(MediaValidationError):
            await store.save_image_bytes(b"not an image", role="input")

        with pytest.raises(MediaValidationError):
            store._safe_path("../../etc/passwd")
    finally:
        await db.close()


async def test_truncate_messages_from_keeps_earlier_history_and_media(tmp_path: Path) -> None:
    db = Database(tmp_path / "trunc.db")
    await db.connect()
    try:
        store = MediaStore(tmp_path / "media", db)
        conv = await db.create_conversation("mock-image-edit-l4", title="Edits")
        inp = await store.save_image_bytes(_make_png_bytes(), role="input")
        m1 = await db.add_message(conv.id, "user", "mock-image-edit-l4", "first", media_ids=[inp.id])
        out1 = await store.save_image_bytes(
            _make_png_bytes(),
            role="output",
            conversation_id=conv.id,
            model_id="mock-image-edit-l4",
            prompt="first",
            meta={"seed": 7, "params": {"num_inference_steps": 30}},
        )
        await db.add_message(conv.id, "assistant", "mock-image-edit-l4", "done", media_ids=[out1.id])
        m3 = await db.add_message(conv.id, "user", "mock-image-edit-l4", "second")
        await db.add_message(conv.id, "assistant", "mock-image-edit-l4", "reply 2")

        # Unknown / foreign message ids are a no-op
        assert await db.truncate_messages_from(conv.id, "msg_missing") == 0

        assert await db.truncate_messages_from(conv.id, m3.id) == 2
        remaining = await db.list_messages(conv.id)
        assert [m.content for m in remaining] == ["first", "done"]

        assert await db.truncate_messages_from(conv.id, m1.id) == 2
        assert await db.list_messages(conv.id) == []

        # Media survive truncation with their origin metadata intact
        arts = {a.id: a for a in await db.list_artifacts()}
        assert arts[out1.id].category == "generated"
        assert arts[out1.id].prompt == "first"
        assert arts[out1.id].seed == 7
        assert arts[out1.id].params == {"num_inference_steps": 30}
        assert arts[out1.id].linked_message_count == 0
        assert arts[inp.id].category == "uploaded"
        assert arts[inp.id].conversation_id == conv.id
        assert arts[inp.id].prompt == "first"
        assert arts[inp.id].conversation_title == "Edits"
        assert arts[inp.id].conversation_exists is True
    finally:
        await db.close()


async def test_list_artifacts_filters_and_delete(tmp_path: Path) -> None:
    db = Database(tmp_path / "arts.db")
    await db.connect()
    try:
        store = MediaStore(tmp_path / "media", db)
        conv = await db.create_conversation("model-a", title="A")
        up = await store.save_image_bytes(_make_png_bytes(), role="input")
        gen = await store.save_image_bytes(
            _make_png_bytes(), role="output", conversation_id=conv.id, model_id="model-a", prompt="p"
        )
        stray = await store.save_image_bytes(_make_png_bytes(), role="input")

        assert {a.id for a in await db.list_artifacts()} == {up.id, gen.id, stray.id}
        assert [a.id for a in await db.list_artifacts(role="output")] == [gen.id]
        assert [a.id for a in await db.list_artifacts(model_id="model-a")] == [gen.id]
        assert [a.id for a in await db.list_artifacts(conversation_id=conv.id)] == [gen.id]

        # Deleting the conversation keeps the artifact but marks the chat as gone
        await db.delete_conversation(conv.id)
        gone = (await db.list_artifacts(role="output"))[0]
        assert gone.conversation_id == conv.id
        assert gone.conversation_exists is False

        path = store._safe_path(f"{gen.id}.png")
        assert path.exists()
        assert await store.delete_media(gen.id) is True
        assert not path.exists()
        assert await store.read_media_bytes(gen.id) is None
        assert await store.delete_media(gen.id) is False
    finally:
        await db.close()


async def test_media_origin_migration_backfills_legacy_rows(tmp_path: Path) -> None:
    import aiosqlite

    db_path = tmp_path / "legacy.db"
    # Simulate a pre-migration database (no origin columns on media_assets).
    legacy_sql = SCHEMA_SQL_LEGACY
    async with aiosqlite.connect(str(db_path)) as conn:
        await conn.executescript(legacy_sql)
        now = "2026-12-10T00:00:00+00:00"
        later = "2026-12-10T00:00:01+00:00"
        await conn.execute(
            "INSERT INTO conversations VALUES ('conv_1', 'Legacy', 'm', NULL, ?, ?)", (now, now)
        )
        await conn.execute(
            "INSERT INTO messages VALUES ('msg_u', 'conv_1', 'user', 'm', 'make it blue', '{}', '{}', ?)",
            (now,),
        )
        await conn.execute(
            "INSERT INTO messages VALUES ('msg_a', 'conv_1', 'assistant', 'm', 'ok', '{\"steps\": 30}', '{\"seed\": 42}', ?)",
            (later,),
        )
        for mid, role in (("med_in", "input"), ("med_out", "output")):
            await conn.execute(
                "INSERT INTO media_assets VALUES (?, ?, 'image/png', ?, 1, 1, 1, 'x', ?)",
                (mid, role, f"{mid}.png", now),
            )
        await conn.execute("INSERT INTO message_media VALUES ('msg_u', 'med_in', 0)")
        await conn.execute("INSERT INTO message_media VALUES ('msg_a', 'med_out', 0)")
        await conn.commit()

    db = Database(db_path)
    await db.connect()
    try:
        arts = {a.id: a for a in await db.list_artifacts()}
        assert arts["med_in"].prompt == "make it blue"
        assert arts["med_out"].prompt == "make it blue"
        assert arts["med_out"].seed == 42
        assert arts["med_out"].params == {"steps": 30}
        assert arts["med_out"].conversation_title == "Legacy"
    finally:
        await db.close()
    # Re-connecting is idempotent
    db2 = Database(db_path)
    await db2.connect()
    await db2.close()


SCHEMA_SQL_LEGACY = """
CREATE TABLE conversations (
    id TEXT PRIMARY KEY, title TEXT NOT NULL, model_id TEXT NOT NULL,
    system_prompt TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE messages (
    id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL, model_id TEXT NOT NULL, content TEXT NOT NULL DEFAULT '',
    params_json TEXT, metrics_json TEXT, created_at TEXT NOT NULL
);
CREATE TABLE media_assets (
    id TEXT PRIMARY KEY, role TEXT NOT NULL, mime_type TEXT NOT NULL, file_path TEXT NOT NULL,
    width INTEGER, height INTEGER, size_bytes INTEGER NOT NULL, sha256 TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE message_media (
    message_id TEXT NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
    media_id TEXT NOT NULL REFERENCES media_assets(id) ON DELETE CASCADE,
    position INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (message_id, media_id, position)
);
"""
