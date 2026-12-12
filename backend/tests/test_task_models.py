"""Task models (Hugging Face pipelines): registry, capabilities, upload, and the full gateway -> worker path with the mock adapter."""

from __future__ import annotations

import io
import json
import struct
import wave
from pathlib import Path

import httpx
import pytest
import yaml

from app.config import Settings
from app.hf_tasks import PIPELINE_TASKS, RUNNERS
from app.main import create_app
from worker.cache_manager import CacheManager
from worker.pipeline_tasks import TASKS
from worker.server import create_worker_app

from test_orchestrator_and_api import FakeColabManager, FakeTunnelManager  # noqa: E402


def _wav(samples: int = 400, rate: int = 8000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(struct.pack(f"<{samples}h", *([100] * samples)))
    return buf.getvalue()


@pytest.fixture
def stack(tmp_path: Path):
    reg = tmp_path / "registry.yaml"
    reg.write_text(yaml.safe_dump({"version": 1, "policy": {"allowed_gpus": ["L4", "T4"], "blocked_gpus": ["A100"]}, "models": []}))
    cache = CacheManager(
        drive_cache_root=tmp_path / "drive" / "LumenBench",
        nvme_cache_root=tmp_path / "nvme",
        drive_mount_probe=tmp_path / "drive_missing",
        bin_nvme_root=tmp_path / "bin",
    )
    worker_app = create_worker_app(cache_mgr=cache)
    colab, tunnel = FakeColabManager(), FakeTunnelManager()

    def worker_client(timeout: float) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=worker_app), base_url="http://127.0.0.1:8288", timeout=timeout)

    app = create_app(
        settings=Settings(registry_path_override=reg, data_dir_override=tmp_path / "data"),
        colab_manager=colab,  # type: ignore[arg-type]
        tunnel_manager=tunnel,  # type: ignore[arg-type]
        tunnel_factory=lambda port: tunnel if port == 8288 else FakeTunnelManager(port),  # type: ignore[arg-type]
        worker_client_factory=worker_client,
        start_background=False,
    )
    return app, colab


def _model(model_id: str, task: str, **extra) -> dict:
    return {"id": model_id, "name": model_id.upper(), "adapter": "mock_echo", "modality": "task_pipeline", "task": task,
            "gpu": "T4", "source": {"repo_id": f"mock/{model_id}"}, **extra}


def test_backend_and_worker_agree_on_which_categories_the_pipeline_runner_handles() -> None:
    assert set(TASKS) == set(PIPELINE_TASKS), "update backend/app/hf_tasks.py PIPELINE_TASKS and worker/pipeline_tasks.py together"
    for task, spec in TASKS.items():
        io_ = PIPELINE_TASKS[task]
        assert (list(spec.inputs), spec.needs_prompt, list(spec.outputs), spec.hint) == (
            io_["inputs"], io_["needs_prompt"], io_["outputs"], io_["hint"],
        ), task
        assert ("transformers_pipeline", "task_pipeline") in RUNNERS[task]


async def test_task_models_get_capabilities_from_their_category(stack) -> None:
    app, _ = stack
    async with app.router.lifespan_context(app), httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        asr = (await c.post("/api/models", json=_model("asr", "automatic-speech-recognition"))).json()
        tts = (await c.post("/api/models", json=_model("tts", "text-to-speech"))).json()
        det = (await c.post("/api/models", json=_model("det", "object-detection"))).json()
        vlm = (await c.post("/api/models", json=_model("vlm", "image-text-to-text"))).json()
        assert asr["capabilities"]["supports_audio_in"] and not asr["capabilities"]["supports_images_in"]
        assert tts["capabilities"]["supports_audio_out"] and not tts["capabilities"]["supports_audio_in"]
        assert det["capabilities"]["supports_images_in"] and det["capabilities"]["supports_images_out"]
        assert det["capabilities"]["max_images_in"] == 1 and vlm["capabilities"]["max_images_in"] == 4
        # a task model has no sensible default category, so it must be chosen
        body = _model("nothing", "x")
        del body["task"]
        assert (await c.post("/api/models", json=body)).status_code == 422


async def test_audio_upload_accepts_audio_and_rejects_everything_else(stack) -> None:
    app, _ = stack
    async with app.router.lifespan_context(app), httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        wav = await c.post("/api/media/upload", files={"file": ("a.wav", _wav(), "audio/x-wav")})
        assert wav.status_code == 200 and wav.json()["mime_type"] == "audio/wav"
        got = await c.get(wav.json()["url"])
        assert got.headers["content-type"] == "audio/wav" and got.content[:4] == b"RIFF"
        mp3 = await c.post("/api/media/upload", files={"file": ("a.mp3", b"ID3\x04" + b"\0" * 64, "audio/mpeg")})
        assert mp3.json()["mime_type"] == "audio/mpeg"
        # M4A shares its header with video, so it is only trusted when declared as audio
        m4a = await c.post("/api/media/upload", files={"file": ("a.m4a", b"\0\0\0\x20ftypM4A " + b"\0" * 32, "audio/x-m4a")})
        assert m4a.json()["mime_type"] == "audio/mp4"
        mp4 = await c.post("/api/media/upload", files={"file": ("v.mp4", b"\0\0\0\x20ftypisom" + b"\0" * 32, "video/mp4")})
        assert mp4.json()["mime_type"] == "video/mp4"
        junk = await c.post("/api/media/upload", files={"file": ("a.wav", b"not audio at all", "audio/wav")})
        assert junk.status_code == 400 and "Unsupported audio" in junk.json()["detail"]
        empty = await c.post("/api/media/upload", files={"file": ("a.wav", b"", "audio/wav")})
        assert empty.status_code == 400


async def test_speech_to_text_round_trip_and_early_validation(stack) -> None:
    app, colab = stack
    async with app.router.lifespan_context(app), httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        assert (await c.post("/api/models", json=_model("asr", "automatic-speech-recognition"))).status_code == 201
        conv = (await c.post("/api/conversations", json={"model_id": "asr"})).json()
        url = f"/api/conversations/{conv['id']}/messages"

        # no attachment: refused up front, before any VM is requested
        missing = await c.post(url, json={"model_id": "asr", "content": "", "input_media_ids": []})
        assert missing.status_code == 422 and "audio" in missing.json()["detail"]
        assert colab.new_calls == []

        img = await c.post("/api/media/upload", files={"file": ("p.png", _png(), "image/png")})
        wrong = await c.post(url, json={"model_id": "asr", "content": "", "input_media_ids": [img.json()["id"]]})
        assert wrong.status_code == 422 and colab.new_calls == []

        up = (await c.post("/api/media/upload", files={"file": ("a.wav", _wav(), "audio/wav")})).json()
        ok = await c.post(url, json={"model_id": "asr", "content": "", "input_media_ids": [up["id"]]})
        assert ok.status_code == 200 and "event: done" in ok.text and "event: error" not in ok.text
        assert "[1 attachment(s)]" in ok.text
        convo = (await c.get(f"/api/conversations/{conv['id']}")).json()
        reply = convo["messages"][-1]
        assert reply["role"] == "assistant" and "automatic-speech-recognition" in reply["content"]
        assert convo["messages"][-2]["media"][0]["mime_type"] == "audio/wav"  # the attached audio shows in the chat


async def test_text_to_speech_saves_the_generated_audio(stack) -> None:
    app, _ = stack
    async with app.router.lifespan_context(app), httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        await c.post("/api/models", json=_model("tts", "text-to-speech"))
        conv = (await c.post("/api/conversations", json={"model_id": "tts"})).json()
        url = f"/api/conversations/{conv['id']}/messages"
        empty = await c.post(url, json={"model_id": "tts", "content": "  ", "input_media_ids": []})
        assert empty.status_code == 422  # text is required
        res = await c.post(url, json={"model_id": "tts", "content": "Hello there", "input_media_ids": []})
        assert res.status_code == 200 and "event: image" in res.text and "event: done" in res.text
        events = [json.loads(line[6:]) for line in res.text.splitlines() if line.startswith("data: ")]
        media = next(e for e in events if "media_id" in e)
        assert media["mime_type"] == "audio/wav"
        reply = (await c.get(f"/api/conversations/{conv['id']}")).json()["messages"][-1]
        assert reply["media"][0]["mime_type"] == "audio/wav" and reply["media"][0]["role"] == "output"
        audio = await c.get(media["url"])
        assert audio.content[:4] == b"RIFF"
        arts = (await c.get("/api/media", params={"role": "output"})).json()
        assert any(a["mime_type"] == "audio/wav" for a in arts)


def _png() -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (1, 2, 3)).save(buf, format="PNG")
    return buf.getvalue()
