"""End-to-end mocked Gateway + real in-process Worker integration tests (0 CU spent)."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml
from PIL import Image

from app.main import create_app
from app.config import Settings
from app.runtime_orchestrator import session_name_for
from app.schemas import ColabSessionInfo, RegistryPolicy, RuntimeState, UsageInfo
from worker.cache_manager import CacheManager
from worker.server import create_worker_app


class FakeDriveHandle:
    def __init__(
        self, needs_approval: bool = True, session_name: str = "lumenbench-default-l4"
    ) -> None:
        self.session_name = session_name
        self.auth_url = "https://accounts.google.com/o/oauth2/auth?mock=1" if needs_approval else None
        self.needs_user_approval = needs_approval
        self.completed = not needs_approval
        self.success = True
        self.error: str | None = None
        self.done_event = asyncio.Event()
        if not needs_approval:
            self.done_event.set()

    async def send_enter(self) -> None:
        self.completed = True
        self.success = True
        self.done_event.set()

    async def cancel(self) -> None:
        self.completed = True
        self.success = False
        self.done_event.set()


@dataclass
class FakeColabManager:
    new_calls: list[tuple[str, str]] = field(default_factory=list)
    stop_calls: list[str] = field(default_factory=list)
    active_sessions: dict[str, str] = field(default_factory=dict)
    require_drive_approval: bool = False
    drive_already_mounted: bool = False
    usage_balance: float = 88.5

    @staticmethod
    def validate_gpu(gpu: str, policy: RegistryPolicy) -> str:
        from app.model_registry import validate_gpu_policy

        return validate_gpu_policy(gpu, policy)

    async def new_session(
        self, session_name: str, gpu: str, policy: RegistryPolicy, *, high_mem: bool = False
    ) -> None:
        self.validate_gpu(gpu, policy)
        self.new_calls.append((session_name, gpu))
        self.active_sessions[session_name] = gpu

    async def stop_session(self, session_name: str) -> None:
        self.stop_calls.append(session_name)
        self.active_sessions.pop(session_name, None)

    async def list_sessions(self) -> list[ColabSessionInfo]:
        return [
            ColabSessionInfo(name=name, endpoint=f"ep-{name}", hardware=gpu)
            for name, gpu in self.active_sessions.items()
        ]

    async def get_usage(self) -> UsageInfo:
        return UsageInfo(
            balance_cu=self.usage_balance,
            burn_rate_cu_per_hour=3.4 if self.active_sessions else 0.0,
            active_assignments=len(self.active_sessions),
            last_checked_at="2026-12-10T15:30:00Z",
        )

    async def upload_file(self, session_name: str, local_path: Path, remote_path: str) -> None:
        assert local_path.exists()

    async def exec_code(
        self, session_name: str, code: str, *, env: dict[str, str] | None = None, timeout: float = 180.0
    ) -> str:
        return "WORKER_READY"

    async def exec_via_ssh(
        self,
        session_name: str,
        python_code: str,
        *,
        timeout: float = 300.0,
        on_log: Any = None,
    ) -> str:
        if on_log is not None:
            await on_log("[ssh-bootstrap] WORKER_READY")
        return "WORKER_READY"

    async def is_drive_mounted_via_ssh(self, session_name: str) -> bool:
        return self.drive_already_mounted

    async def start_drive_mount(
        self,
        session_name: str,
        *,
        mount_path: str = "/content/drive",
        on_auth_url: Any = None,
        on_log: Any = None,
    ) -> FakeDriveHandle:
        handle = FakeDriveHandle(
            needs_approval=self.require_drive_approval,
            session_name=session_name,
        )
        if self.require_drive_approval and on_auth_url and handle.auth_url:
            await on_auth_url(handle.auth_url)
        return handle


class FakeTunnelManager:
    def __init__(self, local_port: int = 8288) -> None:
        self.local_port = local_port
        self.session_name: str | None = None
        self.is_running = False
        self.stop_calls = 0

    async def start(
        self, session_name: str, *, ready_timeout: float = 35.0, force: bool = False
    ) -> None:
        self.session_name = session_name
        self.is_running = True

    async def probe_health(self) -> bool:
        return self.is_running

    async def reconnect(self, *, max_attempts: int = 3) -> bool:
        return self.is_running

    async def stop(self) -> None:
        self.is_running = False
        self.session_name = None
        self.stop_calls += 1


def _build_test_registry(path: Path) -> None:
    path.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "policy": {
                    "allowed_gpus": ["L4", "T4"],
                    "blocked_gpus": ["A100", "H100"],
                    "default_idle_timeout_minutes": 15,
                },
                "models": [
                    {
                        "id": "mock-image-edit-l4",
                        "name": "Mock Image Edit (L4)",
                        "adapter": "mock_echo",
                        "modality": "image_edit",
                        "gpu": "L4",
                        "source": {"repo_id": "mock/edit"},
                        "defaults": {"num_inference_steps": 3},
                        "capabilities": {
                            "supports_streaming": False,
                            "supports_progress_steps": True,
                            "supports_images_in": True,
                            "max_images_in": 4,
                            "supports_images_out": True,
                            "supports_system_prompt": False,
                        },
                    },
                    {
                        "id": "mock-chat-l4",
                        "name": "Mock Chat (L4)",
                        "adapter": "mock_echo",
                        "modality": "multimodal_chat",
                        "gpu": "L4",
                        "source": {"repo_id": "mock/chat"},
                        "defaults": {"temperature": 0.7},
                        "capabilities": {
                            "supports_streaming": True,
                            "supports_progress_steps": False,
                            "supports_images_in": True,
                            "max_images_in": 4,
                            "supports_images_out": False,
                            "supports_system_prompt": True,
                        },
                    },
                    {
                        "id": "mock-i2v-l4",
                        "name": "Mock Image to Video (L4)",
                        "adapter": "mock_echo",
                        "modality": "image_to_video",
                        "gpu": "L4",
                        "source": {"repo_id": "mock/i2v"},
                        "defaults": {"num_inference_steps": 2, "num_frames": 17},
                        "capabilities": {
                            "supports_streaming": False,
                            "supports_progress_steps": True,
                            "supports_images_in": True,
                            "max_images_in": 1,
                            "supports_images_out": False,
                            "supports_video_out": True,
                            "supports_system_prompt": False,
                        },
                    },
                    {
                        "id": "mock-chat-t4",
                        "name": "Mock Chat (T4)",
                        "adapter": "mock_echo",
                        "modality": "text_chat",
                        "gpu": "T4",
                        "source": {"repo_id": "mock/t4"},
                        "defaults": {"temperature": 0.7},
                        "capabilities": {
                            "supports_streaming": True,
                            "supports_progress_steps": False,
                            "supports_images_in": False,
                            "max_images_in": 0,
                            "supports_images_out": False,
                            "supports_system_prompt": True,
                        },
                    },
                ],
            }
        ),
        encoding="utf-8",
    )


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), color=(200, 30, 50)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def env_apps(tmp_path: Path):
    reg_path = tmp_path / "registry.yaml"
    _build_test_registry(reg_path)
    data_dir = tmp_path / "data"
    worker_cache = CacheManager(
        drive_cache_root=tmp_path / "drive" / "LumenBench",
        nvme_cache_root=tmp_path / "nvme",
        drive_mount_probe=tmp_path / "drive_missing",
        bin_nvme_root=tmp_path / "bin",
    )
    worker_app = create_worker_app(cache_mgr=worker_cache)
    fake_colab = FakeColabManager()
    fake_tunnel = FakeTunnelManager()

    settings = Settings(
        registry_path_override=reg_path,
        data_dir_override=data_dir,
    )

    def _worker_client_factory(timeout_sec: float) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=worker_app),
            base_url="http://127.0.0.1:8288",
            timeout=timeout_sec,
        )

    gw_app = create_app(
        settings=settings,
        colab_manager=fake_colab,  # type: ignore[arg-type]
        tunnel_manager=fake_tunnel,  # type: ignore[arg-type]
        tunnel_factory=lambda port: fake_tunnel if port == 8288 else FakeTunnelManager(port),  # type: ignore[arg-type]
        worker_client_factory=_worker_client_factory,
        start_background=False,
    )
    return gw_app, worker_app, fake_colab, fake_tunnel


async def test_lazy_boot_same_gpu_hotswap_and_cross_gpu_recycle(env_apps) -> None:
    gw_app, worker_app, fake_colab, fake_tunnel = env_apps

    async with gw_app.router.lifespan_context(gw_app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=gw_app),
            base_url="http://127.0.0.1:8100",
        ) as client:
            # 1. Cold start: zero Colab VM booted
            st = (await client.get("/api/runtime/status")).json()
            assert st["state"] == "STOPPED"
            assert fake_colab.new_calls == []

            # 2. Upload input image & send image-edit message
            up = await client.post(
                "/api/media/upload",
                files={"file": ("test.png", _png_bytes(), "image/png")},
            )
            assert up.status_code == 200
            input_media_id = up.json()["id"]

            conv = (
                await client.post(
                    "/api/conversations",
                    json={"model_id": "mock-image-edit-l4"},
                )
            ).json()

            resp = await client.post(
                f"/api/conversations/{conv['id']}/messages",
                json={
                    "model_id": "mock-image-edit-l4",
                    "content": "Make it cyberpunk",
                    "input_media_ids": [input_media_id],
                },
            )
            assert resp.status_code == 200
            body = resp.text
            assert "event: image" in body
            assert "event: done" in body
            assert fake_colab.new_calls == [("lumenbench-default-l4", "L4")]
            assert worker_app.state.worker_state.active_model_id == "mock-image-edit-l4"

            # 3. Switch to mock-chat-l4 (SAME GPU L4 -> hot-swap without new VM!)
            chat_resp = await client.post(
                f"/api/conversations/{conv['id']}/messages",
                json={
                    "model_id": "mock-chat-l4",
                    "content": "Describe what happened",
                },
            )
            assert chat_resp.status_code == 200
            assert "event: token" in chat_resp.text
            streamed_tokens = "".join(
                json.loads(line[5:].strip())["text"]
                for block in chat_resp.text.split("\n\n")
                if "event: token" in block
                for line in block.splitlines()
                if line.startswith("data:")
            )
            assert "Mock reply (mock-chat-l4):" in streamed_tokens
            assert len(fake_colab.new_calls) == 1
            assert fake_colab.stop_calls == []
            assert worker_app.state.worker_state.active_model_id == "mock-chat-l4"

            # 4. Switch to mock-chat-t4 (DIFFERENT GPU T4 -> stops L4 VM and boots T4!)
            t4_resp = await client.post(
                f"/api/conversations/{conv['id']}/messages",
                json={
                    "model_id": "mock-chat-t4",
                    "content": "Hello T4",
                },
            )
            assert t4_resp.status_code == 200
            assert fake_colab.stop_calls == ["lumenbench-default-l4"]
            assert fake_colab.new_calls == [
                ("lumenbench-default-l4", "L4"),
                ("lumenbench-default-t4", "T4"),
            ]
            assert worker_app.state.worker_state.active_model_id == "mock-chat-t4"

            st_after_switch = (await client.get("/api/runtime/status")).json()
            assert st_after_switch["vm_mode"] == "shared_vm"
            assert st_after_switch["active_vm_count"] == 1
            assert st_after_switch["sessions"]["default"]["gpu"] == "T4"

            # 5. OpenAI-compatible facade works (reuses shared T4 VM in shared_vm mode)
            v1_models = (await client.get("/v1/models")).json()
            assert len(v1_models["data"]) == 4
            v1_chat = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "mock-chat-t4",
                    "messages": [{"role": "user", "content": "OpenAI test"}],
                    "stream": False,
                },
            )
            assert v1_chat.status_code == 200
            assert "OpenAI test" in v1_chat.json()["choices"][0]["message"]["content"]
            assert len(fake_colab.new_calls) == 2
            st_after_v1 = (await client.get("/api/runtime/status")).json()
            assert st_after_v1["active_vm_count"] == 1

            # 6. Manual stop releases shared VM
            stop_res = (await client.post("/api/runtime/stop")).json()
            assert stop_res["state"] == "STOPPED"
            assert stop_res["active_vm_count"] == 0
            assert "lumenbench-default-t4" in fake_colab.stop_calls


async def test_drive_auth_pause_resume_and_watchdog_and_preemption(env_apps) -> None:
    gw_app, _, fake_colab, _ = env_apps
    fake_colab.require_drive_approval = True

    async with gw_app.router.lifespan_context(gw_app):
        orchestrator = gw_app.state.orchestrator
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=gw_app),
            base_url="http://127.0.0.1:8100",
        ) as client:
            # Start runtime -> pauses in AWAITING_DRIVE_AUTH
            res = await client.post(
                "/api/runtime/start",
                json={"model_id": "mock-chat-l4", "use_drive_cache": True},
            )
            assert res.status_code == 202

            for _ in range(50):
                if orchestrator.state == RuntimeState.AWAITING_DRIVE_AUTH:
                    break
                await asyncio.sleep(0.02)
            assert orchestrator.state == RuntimeState.AWAITING_DRIVE_AUTH
            assert orchestrator.drive_auth_url is not None

            # Watchdog MUST NOT kill while AWAITING_DRIVE_AUTH
            orchestrator.watchdog._last_activity = time.monotonic() - 10_000  # long idle, regardless of host uptime
            assert await orchestrator.watchdog.check_once() is False

            # Complete Drive Auth -> finishes boot to READY
            await client.post("/api/runtime/drive-auth/complete", json={"skip_drive": False})
            for _ in range(50):
                if orchestrator.state == RuntimeState.READY:
                    break
                await asyncio.sleep(0.02)
            assert orchestrator.state == RuntimeState.READY

            # Watchdog DOES stop when READY & idle expires
            orchestrator.watchdog._last_activity = time.monotonic() - 10_000  # long idle, regardless of host uptime
            assert await orchestrator.watchdog.check_once() is True
            assert orchestrator.state == RuntimeState.STOPPED

            # Boot again and simulate remote Colab preemption
            fake_colab.require_drive_approval = False
            await orchestrator.ensure_model_ready("mock-chat-l4")
            assert orchestrator.state == RuntimeState.READY
            fake_colab.active_sessions.clear()  # VM vanished remotely
            await orchestrator.reconcile_sessions()
            assert orchestrator.state == RuntimeState.STOPPED


async def test_reconcile_caps_failed_tunnel_reconnects(env_apps) -> None:
    """A hung worker must not cause an endless `--force` reconnect loop."""
    gw_app, _, _, _ = env_apps

    async with gw_app.router.lifespan_context(gw_app):
        orchestrator = gw_app.state.orchestrator
        await orchestrator.ensure_model_ready("mock-chat-l4")
        assert orchestrator.state == RuntimeState.READY
        sess = orchestrator._sessions["default"]
        tunnel = sess.tunnel
        reconnects = 0

        async def _failing_reconnect(*, max_attempts: int = 3) -> bool:
            nonlocal reconnects
            reconnects += 1
            return False

        tunnel.reconnect = _failing_reconnect  # type: ignore[method-assign]
        tunnel.is_running = False  # tunnel dropped; session_name still set

        await orchestrator.reconcile_sessions()
        await orchestrator.reconcile_sessions()
        assert sess.state == RuntimeState.READY
        await orchestrator.reconcile_sessions()
        assert sess.state == RuntimeState.ERROR
        assert reconnects == 3

        # ERROR is outside the worker-up states: no further reconnect attempts.
        await orchestrator.reconcile_sessions()
        assert reconnects == 3

        sess.state = RuntimeState.BOOTSTRAPPING
        await orchestrator.reconcile_sessions()
        assert reconnects == 3


async def test_background_boot_failure_transitions_to_error_cleanly(env_apps) -> None:
    gw_app, _, _, _ = env_apps

    async with gw_app.router.lifespan_context(gw_app):
        orchestrator = gw_app.state.orchestrator

        async def _fail_load(_sess: Any, _model: Any) -> None:
            raise RuntimeError("Simulated load failure (CUDA OOM)")

        orchestrator._load_model = _fail_load  # type: ignore[method-assign]
        await orchestrator.start_in_background("mock-chat-l4", use_drive_cache=False)
        assert orchestrator._boot_task is not None
        await orchestrator._boot_task

        assert orchestrator._boot_task.exception() is None
        assert orchestrator.state == RuntimeState.ERROR
        assert orchestrator.session_name == "lumenbench-default-l4"
        assert orchestrator.last_error is not None
        assert "Simulated load failure" in orchestrator.last_error


async def test_reuses_existing_live_session_and_drive_mount(env_apps) -> None:
    gw_app, _, fake_colab, _ = env_apps
    fake_colab.active_sessions["lumenbench-default-l4"] = "L4"
    fake_colab.drive_already_mounted = True
    fake_colab.require_drive_approval = True  # Should be skipped since Drive is already mounted!

    async with gw_app.router.lifespan_context(gw_app):
        orchestrator = gw_app.state.orchestrator
        model = await orchestrator.ensure_model_ready("mock-chat-l4", use_drive_cache=True)
        assert model.id == "mock-chat-l4"
        assert orchestrator.state == RuntimeState.READY
        assert orchestrator.drive_mounted is True
        assert fake_colab.new_calls == []


async def test_duplicate_boot_coalesces_without_reprovisioning(env_apps) -> None:
    gw_app, _, fake_colab, _ = env_apps
    boot_gate = asyncio.Event()
    orig_new = fake_colab.new_session

    async def _slow_new_session(
        session_name: str, gpu: str, policy: RegistryPolicy, *, high_mem: bool = False
    ) -> None:
        await orig_new(session_name, gpu, policy, high_mem=high_mem)
        await boot_gate.wait()

    fake_colab.new_session = _slow_new_session  # type: ignore[method-assign]

    async with gw_app.router.lifespan_context(gw_app):
        orchestrator = gw_app.state.orchestrator
        await orchestrator.start_in_background("mock-chat-l4", use_drive_cache=False)
        await asyncio.sleep(0.02)
        # Second background boot for the same model must coalesce
        await orchestrator.start_in_background("mock-chat-l4", use_drive_cache=False)
        # Concurrent ensure_model_ready for the same model must coalesce too
        ready_task = asyncio.create_task(
            orchestrator.ensure_model_ready("mock-chat-l4", use_drive_cache=False)
        )
        await asyncio.sleep(0.02)
        boot_gate.set()

        model = await ready_task
        assert model.id == "mock-chat-l4"
        assert orchestrator.state == RuntimeState.READY
        assert fake_colab.new_calls == [("lumenbench-default-l4", "L4")]


def _build_multi_vm_env(tmp_path: Path):
    reg_path = tmp_path / "registry.yaml"
    _build_test_registry(reg_path)
    data_dir = tmp_path / "data"

    def _make_worker(slot: int | str):
        worker_cache = CacheManager(
            drive_cache_root=tmp_path / "drive" / "LumenBench",
            nvme_cache_root=tmp_path / f"nvme_{slot}",
            drive_mount_probe=tmp_path / "drive_missing",
            bin_nvme_root=tmp_path / f"bin_{slot}",
        )
        return create_worker_app(cache_mgr=worker_cache)

    port_workers: dict[int, Any] = {
        8288: _make_worker(1),
        8289: _make_worker(2),
    }
    tunnels: dict[int, FakeTunnelManager] = {}
    fake_colab = FakeColabManager()

    def _tunnel_factory(port: int) -> FakeTunnelManager:
        t = FakeTunnelManager(local_port=port)
        tunnels[port] = t
        return t

    def _worker_client_factory(local_port: int, timeout_sec: float) -> httpx.AsyncClient:
        app_target = port_workers.get(local_port)
        if app_target is None:
            app_target = _make_worker(local_port)
            port_workers[local_port] = app_target
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_target),
            base_url=f"http://127.0.0.1:{local_port}",
            timeout=timeout_sec,
        )

    settings = Settings(
        registry_path_override=reg_path,
        data_dir_override=data_dir,
    )
    gw_app = create_app(
        settings=settings,
        colab_manager=fake_colab,  # type: ignore[arg-type]
        tunnel_factory=_tunnel_factory,  # type: ignore[arg-type]
        worker_client_factory=_worker_client_factory,
        start_background=False,
    )
    return gw_app, port_workers, fake_colab, tunnels


async def test_two_conversations_run_concurrent_colab_vms_independently(tmp_path: Path) -> None:
    gw_app, port_workers, fake_colab, _ = _build_multi_vm_env(tmp_path)

    async with gw_app.router.lifespan_context(gw_app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=gw_app),
            base_url="http://127.0.0.1:8100",
        ) as client:
            assert (
                await client.patch("/api/settings", json={"vm_mode": "multi_vm"})
            ).status_code == 200
            up = await client.post(
                "/api/media/upload",
                files={"file": ("input.png", _png_bytes(), "image/png")},
            )
            assert up.status_code == 200
            input_media_id = up.json()["id"]

            conv_a = (
                await client.post("/api/conversations", json={"model_id": "mock-image-edit-l4"})
            ).json()
            conv_b = (
                await client.post("/api/conversations", json={"model_id": "mock-chat-l4"})
            ).json()

            resp_a, resp_b = await asyncio.gather(
                client.post(
                    f"/api/conversations/{conv_a['id']}/messages",
                    json={
                        "model_id": "mock-image-edit-l4",
                        "content": "Make it neon",
                        "input_media_ids": [input_media_id],
                    },
                ),
                client.post(
                    f"/api/conversations/{conv_b['id']}/messages",
                    json={
                        "model_id": "mock-chat-l4",
                        "content": "Hi from VM B",
                    },
                ),
            )
            assert resp_a.status_code == 200
            assert "event: image" in resp_a.text
            assert resp_b.status_code == 200
            assert "event: token" in resp_b.text
            streamed_b = "".join(
                json.loads(line[5:].strip())["text"]
                for block in resp_b.text.split("\n\n")
                if "event: token" in block
                for line in block.splitlines()
                if line.startswith("data:")
            )
            assert "Mock reply (mock-chat-l4): Hi from VM B" in streamed_b

            st = (await client.get("/api/runtime/status")).json()
            assert st["active_vm_count"] == 2
            sess_a = st["sessions"][conv_a["id"]]
            sess_b = st["sessions"][conv_b["id"]]
            assert sess_a["session_name"] != sess_b["session_name"]
            # Ports are probed for real, so a tunnel already holding 8288 shifts them: check the
            # invariants (distinct, inside the 8288-8237 pool) rather than exact numbers.
            ports = {sess_a["local_port"], sess_b["local_port"]}
            assert len(ports) == 2 and all(8288 <= p < 8338 for p in ports)
            assert port_workers[sess_a["local_port"]].state.worker_state.active_model_id == "mock-image-edit-l4"
            assert port_workers[sess_b["local_port"]].state.worker_state.active_model_id == "mock-chat-l4"

            # Stopping conv_a leaves conv_b READY
            stop_a = (
                await client.post(
                    "/api/runtime/stop",
                    json={"conversation_id": conv_a["id"], "all": False},
                )
            ).json()
            assert stop_a["active_vm_count"] == 1
            assert conv_a["id"] not in stop_a["sessions"]
            assert stop_a["sessions"][conv_b["id"]]["state"] == "READY"

            # Deleting conv_b auto-stops its VM
            del_b = await client.delete(f"/api/conversations/{conv_b['id']}")
            assert del_b.status_code == 200
            st_end = (await client.get("/api/runtime/status")).json()
            assert st_end["active_vm_count"] == 0
            assert fake_colab.active_sessions == {}


async def test_max_concurrent_vms_guardrail(tmp_path: Path) -> None:
    gw_app, _, fake_colab, _ = _build_multi_vm_env(tmp_path)

    async with gw_app.router.lifespan_context(gw_app):
        orchestrator = gw_app.state.orchestrator
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=gw_app),
            base_url="http://127.0.0.1:8100",
        ) as client:
            patch_res = await client.patch(
                "/api/settings",
                json={"vm_mode": "multi_vm", "max_concurrent_vms": 1},
            )
            assert patch_res.status_code == 200
            assert orchestrator.max_concurrent_vms == 1

            conv_a = (
                await client.post("/api/conversations", json={"model_id": "mock-image-edit-l4"})
            ).json()
            conv_b = (
                await client.post("/api/conversations", json={"model_id": "mock-chat-l4"})
            ).json()

            await orchestrator.ensure_model_ready(
                "mock-image-edit-l4", conversation_id=conv_a["id"], use_drive_cache=False
            )

            with pytest.raises(RuntimeError, match=r"Max concurrent Colab VMs \(1\) reached"):
                await orchestrator.ensure_model_ready(
                    "mock-chat-l4", conversation_id=conv_b["id"], use_drive_cache=False
                )

            assert len(fake_colab.new_calls) == 1
            st = (await client.get("/api/runtime/status")).json()
            assert st["active_vm_count"] == 1
            assert st["sessions"][conv_a["id"]]["state"] == "READY"
            assert st["sessions"][conv_b["id"]]["state"] == "ERROR"
            assert st["sessions"][conv_b["id"]]["last_error"] is not None


async def test_stop_all_terminates_every_active_vm(tmp_path: Path) -> None:
    gw_app, _, fake_colab, _ = _build_multi_vm_env(tmp_path)

    async with gw_app.router.lifespan_context(gw_app):
        orchestrator = gw_app.state.orchestrator
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=gw_app),
            base_url="http://127.0.0.1:8100",
        ) as client:
            assert (
                await client.patch("/api/settings", json={"vm_mode": "multi_vm"})
            ).status_code == 200
            conv_a = (
                await client.post("/api/conversations", json={"model_id": "mock-image-edit-l4"})
            ).json()
            conv_b = (
                await client.post("/api/conversations", json={"model_id": "mock-chat-l4"})
            ).json()

            await asyncio.gather(
                orchestrator.ensure_model_ready(
                    "mock-image-edit-l4", conversation_id=conv_a["id"], use_drive_cache=False
                ),
                orchestrator.ensure_model_ready(
                    "mock-chat-l4", conversation_id=conv_b["id"], use_drive_cache=False
                ),
            )
            fake_colab.active_sessions["lumenbench-legacy-l4"] = "L4"
            name_a = session_name_for(conv_a["id"], "L4")
            name_b = session_name_for(conv_b["id"], "L4")

            stop_res = (await client.post("/api/runtime/stop", json={"all": True})).json()
            assert stop_res["state"] == "STOPPED"
            assert stop_res["active_vm_count"] == 0
            assert fake_colab.active_sessions == {}
            assert name_a in fake_colab.stop_calls
            assert name_b in fake_colab.stop_calls
            assert "lumenbench-legacy-l4" in fake_colab.stop_calls


async def test_shared_vm_mode_hotswaps_across_two_conversations_on_single_vm(
    tmp_path: Path,
) -> None:
    gw_app, port_workers, fake_colab, _ = _build_multi_vm_env(tmp_path)

    async with gw_app.router.lifespan_context(gw_app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=gw_app),
            base_url="http://127.0.0.1:8100",
        ) as client:
            st0 = (await client.get("/api/runtime/status")).json()
            assert st0["vm_mode"] == "shared_vm"

            up = await client.post(
                "/api/media/upload",
                files={"file": ("shared.png", _png_bytes(), "image/png")},
            )
            assert up.status_code == 200
            input_media_id = up.json()["id"]

            conv_a = (
                await client.post("/api/conversations", json={"model_id": "mock-image-edit-l4"})
            ).json()
            conv_b = (
                await client.post("/api/conversations", json={"model_id": "mock-chat-l4"})
            ).json()

            resp_a = await client.post(
                f"/api/conversations/{conv_a['id']}/messages",
                json={
                    "model_id": "mock-image-edit-l4",
                    "content": "Stylize",
                    "input_media_ids": [input_media_id],
                },
            )
            assert resp_a.status_code == 200
            assert "event: image" in resp_a.text

            resp_b = await client.post(
                f"/api/conversations/{conv_b['id']}/messages",
                json={
                    "model_id": "mock-chat-l4",
                    "content": "Chat on shared VM",
                },
            )
            assert resp_b.status_code == 200
            assert "event: token" in resp_b.text

            # Concurrent sends in shared_vm serialize via acquire_session_slot on the single VM
            conc_a, conc_b = await asyncio.gather(
                client.post(
                    f"/api/conversations/{conv_a['id']}/messages",
                    json={
                        "model_id": "mock-image-edit-l4",
                        "content": "Stylize again",
                        "input_media_ids": [input_media_id],
                    },
                ),
                client.post(
                    f"/api/conversations/{conv_b['id']}/messages",
                    json={
                        "model_id": "mock-chat-l4",
                        "content": "Concurrent shared chat",
                    },
                ),
            )
            assert conc_a.status_code == 200
            assert "event: image" in conc_a.text
            assert conc_b.status_code == 200
            assert "event: token" in conc_b.text

            assert fake_colab.new_calls == [("lumenbench-default-l4", "L4")]
            assert fake_colab.stop_calls == []
            st = (await client.get("/api/runtime/status")).json()
            assert st["active_vm_count"] == 1
            shared_port = st["sessions"]["default"]["local_port"]
            assert 8288 <= shared_port < 8338
            assert port_workers[shared_port].state.worker_state.active_model_id in (
                "mock-image-edit-l4",
                "mock-chat-l4",
            )

            # Deleting one conversation in shared_vm mode does NOT stop the shared VM
            del_b = await client.delete(f"/api/conversations/{conv_b['id']}")
            assert del_b.status_code == 200
            st_after_del = (await client.get("/api/runtime/status")).json()
            assert st_after_del["active_vm_count"] == 1
            assert fake_colab.stop_calls == []

            stop_res = (await client.post("/api/runtime/stop")).json()
            assert stop_res["active_vm_count"] == 0
            assert fake_colab.stop_calls == ["lumenbench-default-l4"]


async def test_provisioning_retries_on_http_503_and_succeeds(env_apps) -> None:
    gw_app, _, fake_colab, _ = env_apps

    async with gw_app.router.lifespan_context(gw_app):
        orchestrator = gw_app.state.orchestrator
        orchestrator.set_allow_gpu_fallback(False)
        orchestrator._provision_retry_backoff_sec = 0.01
        orig_new = fake_colab.new_session
        attempts = 0

        async def _flaky_new_session(
            session_name: str, gpu: str, policy: RegistryPolicy, *, high_mem: bool = False
        ) -> None:
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                raise RuntimeError("Backend returned HTTP 503 while allocating L4")
            await orig_new(session_name, gpu, policy, high_mem=high_mem)

        fake_colab.new_session = _flaky_new_session  # type: ignore[method-assign]

        model = await orchestrator.ensure_model_ready("mock-chat-l4", use_drive_cache=False)
        assert model.id == "mock-chat-l4"
        assert orchestrator.state == RuntimeState.READY
        assert attempts == 3
        assert fake_colab.new_calls == [("lumenbench-default-l4", "L4")]


async def test_l4_unavailable_falls_back_to_t4_with_overrides(env_apps) -> None:
    gw_app, _, fake_colab, _ = env_apps

    async with gw_app.router.lifespan_context(gw_app):
        orchestrator = gw_app.state.orchestrator
        orchestrator._provision_retry_backoff_sec = 0.01
        loaded_payloads: list[dict[str, Any]] = []
        orig_worker_client = orchestrator._worker_client

        def _spied_worker_client(local_port: int | None, timeout_sec: float):
            client_obj = orig_worker_client(local_port, timeout_sec)
            orig_post = client_obj.post

            async def _post(url: str, *args: Any, **kwargs: Any):
                if url == "/models/load" and "json" in kwargs:
                    loaded_payloads.append(kwargs["json"])
                return await orig_post(url, *args, **kwargs)

            client_obj.post = _post  # type: ignore[method-assign]
            return client_obj

        orchestrator._worker_client = _spied_worker_client  # type: ignore[method-assign]

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=gw_app),
            base_url="http://127.0.0.1:8100",
        ) as client:
            patch_res = await client.patch(
                "/api/models/mock-image-edit-l4",
                json={
                    "fallback_gpus": ["T4"],
                    "gpu_runtime_overrides": {
                        "T4": {"enable_cpu_offload": True, "torch_dtype": "float16"}
                    },
                },
            )
            assert patch_res.status_code == 200

        seen_requests: list[tuple[str, str, bool]] = []
        orig_new = fake_colab.new_session

        async def _l4_503_t4_ok(
            session_name: str, gpu: str, policy: RegistryPolicy, *, high_mem: bool = False
        ) -> None:
            seen_requests.append((session_name, gpu, high_mem))
            if gpu == "L4":
                raise RuntimeError("Backend returned HTTP 503 while allocating L4")
            await orig_new(session_name, gpu, policy, high_mem=high_mem)

        fake_colab.new_session = _l4_503_t4_ok  # type: ignore[method-assign]

        model = await orchestrator.ensure_model_ready("mock-image-edit-l4", use_drive_cache=False)
        assert model.id == "mock-image-edit-l4"
        assert orchestrator.state == RuntimeState.READY
        assert orchestrator.gpu == "T4"
        assert orchestrator.session_name == "lumenbench-default-t4"
        assert ("lumenbench-default-t4", "T4", True) in seen_requests
        assert len(loaded_payloads) == 1
        r_args = loaded_payloads[0]["model_cfg"]["runtime_args"]
        assert r_args["enable_cpu_offload"] is True
        assert r_args["torch_dtype"] == "float16"

        # Next model supporting T4 fallback reuses warm T4 VM cleanly without tearing down
        chat_model = await orchestrator.ensure_model_ready("mock-chat-l4", use_drive_cache=False)
        assert chat_model.id == "mock-chat-l4"
        assert orchestrator.gpu == "T4"
        assert fake_colab.stop_calls == []


async def test_412_allocation_refused_does_not_fallback_to_t4(env_apps) -> None:
    gw_app, _, fake_colab, _ = env_apps

    async with gw_app.router.lifespan_context(gw_app):
        orchestrator = gw_app.state.orchestrator
        attempted_gpus: list[str] = []

        async def _refuse_412(
            session_name: str, gpu: str, policy: RegistryPolicy, *, high_mem: bool = False
        ) -> None:
            attempted_gpus.append(gpu)
            raise RuntimeError("Allocation refused (precondition failed)")

        fake_colab.new_session = _refuse_412  # type: ignore[method-assign]

        with pytest.raises(RuntimeError, match="Allocation refused"):
            await orchestrator.ensure_model_ready("mock-chat-l4", use_drive_cache=False)

        assert attempted_gpus == ["L4"]


async def test_edit_and_rerun_replaces_old_result_and_artifacts_api(env_apps) -> None:
    gw_app, _, _, _ = env_apps

    async with gw_app.router.lifespan_context(gw_app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=gw_app),
            base_url="http://127.0.0.1:8100",
        ) as client:
            up = await client.post(
                "/api/media/upload",
                files={"file": ("test.png", _png_bytes(), "image/png")},
            )
            input_media_id = up.json()["id"]
            conv = (
                await client.post("/api/conversations", json={"model_id": "mock-image-edit-l4"})
            ).json()

            async def _send(content: str, edit_id: str | None = None) -> str:
                payload: dict[str, Any] = {
                    "model_id": "mock-image-edit-l4",
                    "content": content,
                    "input_media_ids": [input_media_id],
                    "params": {"num_inference_steps": 30},
                }
                if edit_id:
                    payload["edit_message_id"] = edit_id
                resp = await client.post(f"/api/conversations/{conv['id']}/messages", json=payload)
                assert resp.status_code == 200
                assert "event: done" in resp.text
                return resp.text

            await _send("Make it cyberpunk")
            await _send("Now make it night")
            msgs = (await client.get(f"/api/conversations/{conv['id']}")).json()["messages"]
            assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant"]
            first_out_id = msgs[1]["media"][0]["id"]

            # Edit the FIRST prompt -> everything from it onwards is replaced
            await _send("Make it watercolor", edit_id=msgs[0]["id"])
            after = (await client.get(f"/api/conversations/{conv['id']}")).json()["messages"]
            assert [m["role"] for m in after] == ["user", "assistant"]
            assert after[0]["content"] == "Make it watercolor"
            assert after[0]["media"][0]["id"] == input_media_id
            assert after[1]["media"][0]["id"] != first_out_id

            # Editing an assistant message or a foreign message is rejected
            bad = await client.post(
                f"/api/conversations/{conv['id']}/messages",
                json={"content": "x", "edit_message_id": after[1]["id"]},
            )
            assert bad.status_code == 400
            missing = await client.post(
                f"/api/conversations/{conv['id']}/messages",
                json={"content": "x", "edit_message_id": "msg_nope"},
            )
            assert missing.status_code == 404

            # Artifacts: old (replaced) outputs remain listed with their prompt
            arts = (await client.get("/api/media")).json()
            by_id = {a["id"]: a for a in arts}
            assert by_id[input_media_id]["category"] == "uploaded"
            assert by_id[first_out_id]["category"] == "generated"
            assert by_id[first_out_id]["prompt"] == "Make it cyberpunk"
            assert by_id[first_out_id]["params"] == {"num_inference_steps": 30}
            assert by_id[first_out_id]["linked_message_count"] == 0
            assert len([a for a in arts if a["category"] == "generated"]) == 3

            only_out = (await client.get("/api/media", params={"role": "output"})).json()
            assert {a["category"] for a in only_out} == {"generated"}

            del_res = await client.delete(f"/api/media/{first_out_id}")
            assert del_res.status_code == 200
            assert (await client.get(f"/api/media/{first_out_id}")).status_code == 404
            assert (await client.delete(f"/api/media/{first_out_id}")).status_code == 404


def _restart_env(tmp_path: Path):
    """Gateway factory sharing one fake Colab account + one worker, to simulate gateway restarts."""
    reg_path = tmp_path / "registry.yaml"
    _build_test_registry(reg_path)
    worker_cache = CacheManager(
        drive_cache_root=tmp_path / "drive" / "LumenBench",
        nvme_cache_root=tmp_path / "nvme",
        drive_mount_probe=tmp_path / "drive_missing",
        bin_nvme_root=tmp_path / "bin",
    )
    worker_app = create_worker_app(cache_mgr=worker_cache)
    fake_colab = FakeColabManager()
    worker_alive = {"v": True}
    settings = Settings(registry_path_override=reg_path, data_dir_override=tmp_path / "data")

    def _worker_client_factory(timeout_sec: float) -> httpx.AsyncClient:
        if worker_alive["v"]:
            transport: httpx.AsyncBaseTransport = httpx.ASGITransport(app=worker_app)
        else:
            def _refuse(request: httpx.Request) -> httpx.Response:
                raise httpx.ConnectError("connection refused", request=request)

            transport = httpx.MockTransport(_refuse)
        return httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8288", timeout=timeout_sec)

    tunnels: list[FakeTunnelManager] = []

    def _tunnel_factory(port: int) -> FakeTunnelManager:
        t = FakeTunnelManager(port)
        tunnels.append(t)
        return t

    # Like real Colab: only one `colab ssh` per runtime, so SSH exec fails while a tunnel is open.
    real_exec = fake_colab.exec_via_ssh

    async def _single_ssh_exec(session_name: str, python_code: str, **kw: Any) -> str:
        if any(t.is_running and t.session_name == session_name for t in tunnels):
            raise RuntimeError("[colab] Already-active SSH session (HTTP 429)")
        return await real_exec(session_name, python_code, **kw)

    fake_colab.exec_via_ssh = _single_ssh_exec  # type: ignore[method-assign]

    def make_gateway():
        return create_app(
            settings=settings,
            colab_manager=fake_colab,  # type: ignore[arg-type]
            tunnel_factory=_tunnel_factory,  # type: ignore[arg-type]
            worker_client_factory=_worker_client_factory,
            start_background=False,
        )

    make_gateway.worker_app = worker_app  # type: ignore[attr-defined]
    return make_gateway, fake_colab, worker_alive


async def test_gateway_restart_reattaches_running_vm_with_model_still_loaded(tmp_path: Path) -> None:
    make_gateway, fake_colab, _ = _restart_env(tmp_path)

    gw1 = make_gateway()
    async with gw1.router.lifespan_context(gw1):
        await gw1.state.orchestrator.ensure_model_ready("mock-chat-l4")
    assert fake_colab.new_calls == [("lumenbench-default-l4", "L4")]
    assert fake_colab.stop_calls == []  # gateway shutdown leaves the VM running

    gw2 = make_gateway()
    async with gw2.router.lifespan_context(gw2):
        orch = gw2.state.orchestrator
        assert orch.state == RuntimeState.STOPPED
        adopted = await orch.adopt_existing_sessions()
        assert adopted == ["lumenbench-default-l4"]
        sess = orch.get_session("default")
        assert sess.state == RuntimeState.READY
        assert sess.active_model_id == "mock-chat-l4"
        assert sess.gpu == "L4" and sess.tunnel_connected

        # Using the model again needs no new VM, upload or reload.
        await orch.ensure_model_ready("mock-chat-l4")
        assert fake_colab.new_calls == [("lumenbench-default-l4", "L4")]
        assert any("Worker on lumenbench-default-l4 runs older code" in e["message"] for e in orch.get_logs())

        # Adopting twice is a no-op.
        assert await orch.adopt_existing_sessions() == []

        # Switching models refreshes the stale worker on the same VM (no new VM).
        uploads: list[str] = []
        real_exec = fake_colab.exec_via_ssh

        async def counting_exec(session_name: str, python_code: str, **kw: Any) -> str:
            uploads.append(session_name)
            return await real_exec(session_name, python_code, **kw)

        fake_colab.exec_via_ssh = counting_exec  # type: ignore[method-assign]
        await orch.ensure_model_ready("mock-image-edit-l4")
        assert uploads == ["lumenbench-default-l4"]
        assert fake_colab.new_calls == [("lumenbench-default-l4", "L4")]
        assert sess.active_model_id == "mock-image-edit-l4"


async def test_reattach_with_dead_worker_reuses_vm_on_next_load(tmp_path: Path) -> None:
    make_gateway, fake_colab, worker_alive = _restart_env(tmp_path)
    fake_colab.active_sessions["lumenbench-default-l4"] = "L4"  # left running by a previous gateway
    worker_alive["v"] = False

    gw = make_gateway()
    async with gw.router.lifespan_context(gw):
        orch = gw.state.orchestrator
        assert await orch.adopt_existing_sessions() == ["lumenbench-default-l4"]
        sess = orch.get_session("default")
        assert sess.state == RuntimeState.IDLE_NO_MODEL
        assert sess.session_name == "lumenbench-default-l4"
        assert sess.local_port is None and not sess.tunnel_connected

        st = (await httpx.AsyncClient(transport=httpx.ASGITransport(app=gw), base_url="http://t").get(
            "/api/runtime/status"
        )).json()
        assert st["active_vm_count"] == 1

        worker_alive["v"] = True  # worker comes back after re-bootstrap
        await orch.ensure_model_ready("mock-chat-l4")
        assert fake_colab.new_calls == []  # reused the running VM
        assert sess.state == RuntimeState.READY


async def test_reattach_skips_blocked_gpus_and_warns_about_extra_vms(tmp_path: Path) -> None:
    make_gateway, fake_colab, _ = _restart_env(tmp_path)
    fake_colab.active_sessions.update(
        {
            "lumenbench-abcd1234-t4": "T4",
            "lumenbench-default-l4": "L4",
            "lumenbench-default-a100": "A100",
            "someone-elses-notebook": "L4",
        }
    )
    gw = make_gateway()
    async with gw.router.lifespan_context(gw):
        orch = gw.state.orchestrator
        assert orch.vm_mode == "shared_vm"
        assert await orch.adopt_existing_sessions() == ["lumenbench-default-l4"]
        logs = " ".join(e["message"] for e in orch.get_logs())
        assert "lumenbench-default-a100" in logs and "not allowed" in logs
        assert "lumenbench-abcd1234-t4 (T4)" in logs
        assert "someone-elses-notebook" not in logs
        assert fake_colab.new_calls == [] and fake_colab.stop_calls == []


async def test_multi_vm_reattach_maps_sessions_to_conversations(tmp_path: Path) -> None:
    make_gateway, fake_colab, _ = _restart_env(tmp_path)
    gw = make_gateway()
    async with gw.router.lifespan_context(gw):
        orch = gw.state.orchestrator
        await orch.set_vm_mode("multi_vm")
        conv = await gw.state.db.create_conversation(title="t", model_id="mock-chat-l4")
        name = session_name_for(conv.id, "L4")
        fake_colab.active_sessions[name] = "L4"
        fake_colab.active_sessions["lumenbench-zzzzzzzz-l4"] = "L4"  # no matching conversation
        assert await orch.adopt_existing_sessions() == [name]
        assert orch.get_session(conv.id).session_name == name
        assert any("lumenbench-zzzzzzzz-l4" in e["message"] for e in orch.get_logs())


async def test_image_to_video_message_saves_mp4_artifact(env_apps) -> None:
    gw_app, _, _, _ = env_apps
    async with gw_app.router.lifespan_context(gw_app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gw_app), base_url="http://t") as client:
            up = (await client.post("/api/media/upload", files={"file": ("s.png", _png_bytes(), "image/png")})).json()
            conv = (await client.post("/api/conversations", json={"model_id": "mock-i2v-l4"})).json()
            resp = await client.post(
                f"/api/conversations/{conv['id']}/messages",
                json={"model_id": "mock-i2v-l4", "content": "she turns her head", "input_media_ids": [up["id"]]},
            )
            assert resp.status_code == 200
            assert "event: image" in resp.text and "video/mp4" in resp.text

            detail = (await client.get(f"/api/conversations/{conv['id']}")).json()
            assistant = [m for m in detail["messages"] if m["role"] == "assistant"][-1]
            assert assistant["content"] == "Generated video (seed: 7)"
            video = assistant["media"][0]
            assert video["mime_type"] == "video/mp4" and video["role"] == "output"

            served = await client.get(video["url"])
            assert served.headers["content-type"] == "video/mp4"
            assert served.content[4:8] == b"ftyp"

            arts = (await client.get("/api/media", params={"role": "output"})).json()
            art = next(a for a in arts if a["id"] == video["id"])
            assert art["prompt"] == "she turns her head"
            assert art["model_id"] == "mock-i2v-l4"


async def test_save_video_rejects_non_mp4(tmp_path: Path) -> None:
    from app.db import Database
    from app.media_store import MediaStore, MediaValidationError

    db = Database(tmp_path / "x.db")
    await db.connect()
    try:
        store = MediaStore(tmp_path / "media", db)
        with pytest.raises(MediaValidationError):
            await store.save_video_bytes(b"not a video at all")
        ok = await store.save_video_bytes(b"\x00\x00\x00\x18ftypisom" + b"\x00" * 8, width=8, height=8)
        assert ok.mime_type == "video/mp4" and ok.url.endswith(ok.id)
    finally:
        await db.close()


async def test_generation_state_is_broadcast_for_other_tabs(env_apps) -> None:
    gw_app, _, _, _ = env_apps
    async with gw_app.router.lifespan_context(gw_app):
        orch = gw_app.state.orchestrator
        events: list[tuple[str, Any]] = []
        original = orch._broadcast

        async def record(event: str, data: Any) -> None:
            if event.startswith("generation"):
                events.append((event, data))
            await original(event, data)

        orch._broadcast = record  # type: ignore[method-assign]

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gw_app), base_url="http://t") as client:
            up = (await client.post("/api/media/upload", files={"file": ("a.png", _png_bytes(), "image/png")})).json()
            conv = (await client.post("/api/conversations", json={"model_id": "mock-image-edit-l4"})).json()
            resp = await client.post(
                f"/api/conversations/{conv['id']}/messages",
                json={"model_id": "mock-image-edit-l4", "content": "edit", "input_media_ids": [up["id"]]},
            )
            assert resp.status_code == 200
            detail = (await client.get(f"/api/conversations/{conv['id']}")).json()

        kinds = [e for e, _ in events]
        assert kinds[0] == "generation" and kinds[-1] == "generation_done"
        first = events[0][1]
        assert first["conversation_id"] == conv["id"] and first["kind"] == "image_edit"
        assert any(d.get("progress") for e, d in events if e == "generation")
        done = events[-1][1]
        assistant_id = [m for m in detail["messages"] if m["role"] == "assistant"][-1]["id"]
        assert done == {"conversation_id": conv["id"], "message_id": assistant_id, "error": None}
        assert orch.active_generations() == []

        # A tab that connects mid-run gets the in-flight list right after the runtime snapshot.
        await orch.generation_started("conv_x", "mock-chat-l4", kind="text_chat")
        await orch.generation_update("conv_x", text_delta="Hel")
        stream = orch.subscribe_events()
        first_evt = await stream.__anext__()
        second_evt = await stream.__anext__()
        await stream.aclose()
        assert first_evt["event"] == "runtime_state"
        assert second_evt["event"] == "generations"
        assert second_evt["data"][0]["conversation_id"] == "conv_x"
        assert second_evt["data"][0]["text"] == "Hel"
        await orch.generation_finished("conv_x", error="boom")
        assert events[-1] == ("generation_done", {"conversation_id": "conv_x", "message_id": None, "error": "boom"})


async def test_user_model_defaults_override_and_reset(env_apps) -> None:
    gw_app, _, _, _ = env_apps
    async with gw_app.router.lifespan_context(gw_app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gw_app), base_url="http://t") as client:
            def find(models: dict, mid: str) -> dict:
                return next(m for m in models["models"] if m["id"] == mid)

            base = find((await client.get("/api/models")).json(), "mock-image-edit-l4")
            assert base["has_user_defaults"] is False
            assert base["defaults"] == base["factory_defaults"] == {"num_inference_steps": 3}

            saved = (
                await client.put(
                    "/api/models/mock-image-edit-l4/defaults",
                    json={"params": {"num_inference_steps": 12, "lora_scale": 0.7, "negative_prompt": "x",
                                     "lightning": False, "nested": {"drop": 1}, "nothing": None}},
                )
            ).json()
            assert saved["has_user_defaults"] is True
            assert saved["defaults"] == {"num_inference_steps": 12, "lora_scale": 0.7, "negative_prompt": "x", "lightning": False}
            assert saved["factory_defaults"] == {"num_inference_steps": 3}

            # Persisted and merged into the list; other models untouched.
            listed = (await client.get("/api/models")).json()
            assert find(listed, "mock-image-edit-l4")["defaults"]["num_inference_steps"] == 12
            assert find(listed, "mock-chat-l4")["has_user_defaults"] is False

            reset = (await client.delete("/api/models/mock-image-edit-l4/defaults")).json()
            assert reset["has_user_defaults"] is False
            assert reset["defaults"] == {"num_inference_steps": 3}

            assert (await client.put("/api/models/nope/defaults", json={"params": {"a": 1}})).status_code == 404
            assert (
                await client.put("/api/models/mock-chat-l4/defaults", json={"params": {"only": None}})
            ).status_code == 422

            # Settings endpoint still works with the extra stored key.
            assert (await client.get("/api/settings")).status_code == 200


async def test_video_upload_formats_and_image_model_guard(env_apps) -> None:
    gw_app, _, _, _ = env_apps
    mp4 = b"\x00\x00\x00\x18ftypisom" + b"\x00" * 32
    mov = b"\x00\x00\x00\x14ftypqt  " + b"\x00" * 32
    webm = b"\x1a\x45\xdf\xa3" + b"\x00" * 32
    async with gw_app.router.lifespan_context(gw_app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gw_app), base_url="http://t") as client:
            async def up(name: str, data: bytes, ctype: str, **form: str) -> httpx.Response:
                return await client.post("/api/media/upload", files={"file": (name, data, ctype)}, data=form)

            r = await up("clip.mp4", mp4, "video/mp4", width="832", height="480")
            assert r.status_code == 200
            assert r.json()["mime_type"] == "video/mp4" and r.json()["width"] == 832 and r.json()["role"] == "input"
            # Detected from bytes even when the browser sends a generic type.
            assert (await up("clip.mov", mov, "application/octet-stream")).json()["mime_type"] == "video/quicktime"
            assert (await up("clip.webm", webm, "video/webm")).json()["mime_type"] == "video/webm"
            assert (await up("bad.mp4", b"not a video", "video/mp4")).status_code == 400
            img = await up("a.png", _png_bytes(), "image/png")
            assert img.status_code == 200 and img.json()["mime_type"] == "image/png"

            video_id = r.json()["id"]
            served = await client.get(f"/api/media/{video_id}")
            assert served.headers["content-type"] == "video/mp4"
            arts = (await client.get("/api/media", params={"role": "input"})).json()
            assert any(a["id"] == video_id and a["category"] == "uploaded" for a in arts)

            # An image model never receives video bytes.
            conv = (await client.post("/api/conversations", json={"model_id": "mock-image-edit-l4"})).json()
            resp = await client.post(
                f"/api/conversations/{conv['id']}/messages",
                json={"model_id": "mock-image-edit-l4", "content": "x", "input_media_ids": [video_id]},
            )
            assert "event: error" in resp.text and "image inputs only" in resp.text


async def test_model_switch_preempts_a_message_load_in_progress(env_apps) -> None:
    gw_app, _, _, _ = env_apps
    async with gw_app.router.lifespan_context(gw_app):
        orch = gw_app.state.orchestrator
        real_stage = orch._stage_model

        async def slow_stage(sess, model, **kw):
            if model.id == "mock-image-edit-l4":
                await asyncio.sleep(30)  # e.g. an 18 GB copy from Drive
            return await real_stage(sess, model, **kw)

        orch._stage_model = slow_stage  # type: ignore[method-assign]
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gw_app), base_url="http://t") as client:
            up = (await client.post("/api/media/upload", files={"file": ("a.png", _png_bytes(), "image/png")})).json()
            conv = (await client.post("/api/conversations", json={"model_id": "mock-image-edit-l4"})).json()
            send = asyncio.create_task(
                client.post(
                    f"/api/conversations/{conv['id']}/messages",
                    json={"model_id": "mock-image-edit-l4", "content": "edit", "input_media_ids": [up["id"]]},
                )
            )
            sess = orch.get_session(conv["id"])
            for _ in range(200):
                if sess.load_owner_model_id == "mock-image-edit-l4":
                    break
                await asyncio.sleep(0.02)
            assert sess.load_owner_model_id == "mock-image-edit-l4"

            r = await client.post("/api/runtime/switch", json={"model_id": "mock-chat-l4", "conversation_id": "default"})
            assert r.status_code == 202
            resp = await asyncio.wait_for(send, timeout=5)
            assert "PREEMPTED" in resp.text and "Switched to Mock Chat (L4)" in resp.text

            await asyncio.wait_for(sess.boot_task, timeout=5)
            assert sess.active_model_id == "mock-chat-l4" and sess.state == RuntimeState.READY
            assert orch.active_generations() == []
            assert sess.load_owner is None and sess.preempt_reason is None


async def test_model_switch_waits_for_a_running_generation(env_apps) -> None:
    gw_app, _, _, _ = env_apps
    async with gw_app.router.lifespan_context(gw_app):
        orch = gw_app.state.orchestrator
        await orch.ensure_model_ready("mock-image-edit-l4")
        sess = orch.get_session("default")
        async with orch.acquire_session_slot("default"):  # stands in for a generation
            await orch.start_in_background("mock-chat-l4")
            await asyncio.sleep(0.3)
            assert not sess.boot_task.done()
            assert sess.active_model_id == "mock-image-edit-l4"  # not unloaded mid-generation
            assert "queued until the current generation finishes" in (sess.stage_message or "")
        await asyncio.wait_for(sess.boot_task, timeout=5)
        assert sess.active_model_id == "mock-chat-l4"


async def test_frame_upload_links_to_source_video(env_apps) -> None:
    gw_app, _, _, _ = env_apps
    mp4 = b"\x00\x00\x00\x18ftypisom" + b"\x00" * 32
    async with gw_app.router.lifespan_context(gw_app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gw_app), base_url="http://t") as client:
            video = (await client.post("/api/media/upload", files={"file": ("v.mp4", mp4, "video/mp4")})).json()
            frame = await client.post(
                "/api/media/upload",
                files={"file": ("f.png", _png_bytes(), "image/png")},
                data={"source_video_id": video["id"]},
            )
            assert frame.status_code == 200 and frame.json()["source_video_id"] == video["id"]

            plain = (await client.post("/api/media/upload", files={"file": ("p.png", _png_bytes(), "image/png")})).json()
            assert plain["source_video_id"] is None
            # Linking to something that is not a stored video is refused.
            bad = await client.post(
                "/api/media/upload",
                files={"file": ("f.png", _png_bytes(), "image/png")},
                data={"source_video_id": plain["id"]},
            )
            assert bad.status_code == 400

            # The link survives sending: message media and Artifacts both report it.
            conv = (await client.post("/api/conversations", json={"model_id": "mock-image-edit-l4"})).json()
            await client.post(
                f"/api/conversations/{conv['id']}/messages",
                json={"model_id": "mock-image-edit-l4", "content": "x", "input_media_ids": [frame.json()["id"]]},
            )
            detail = (await client.get(f"/api/conversations/{conv['id']}")).json()
            user_media = [m for m in detail["messages"] if m["role"] == "user"][0]["media"][0]
            assert user_media["source_video_id"] == video["id"]
            arts = (await client.get("/api/media", params={"role": "input"})).json()
            assert next(a for a in arts if a["id"] == frame.json()["id"])["source_video_id"] == video["id"]


async def test_corrupt_png_upload_is_a_400_not_a_500(env_apps) -> None:
    gw_app, _, _, _ = env_apps
    good = _png_bytes()
    corrupt = good[:-20] + bytes(20)  # damages the IDAT/IEND CRCs
    async with gw_app.router.lifespan_context(gw_app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gw_app), base_url="http://t") as client:
            r = await client.post("/api/media/upload", files={"file": ("bad.png", corrupt, "image/png")})
            assert r.status_code == 400 and "Invalid image" in r.json()["detail"]


async def test_chat_sends_videos_as_input_video_only_to_video_models(env_apps) -> None:
    gw_app, _, _, _ = env_apps
    mp4 = b"\x00\x00\x00\x18ftypisom" + b"\x00" * 32
    async with gw_app.router.lifespan_context(gw_app):
        orch = gw_app.state.orchestrator
        seen: list[list[dict]] = []
        real_chat = orch.run_chat

        async def capture(*, conversation_id, model, messages, params, **kw):
            seen.append(messages)
            async for evt in real_chat(conversation_id=conversation_id, model=model, messages=messages, params=params, **kw):
                yield evt

        orch.run_chat = capture  # type: ignore[method-assign]
        model = gw_app.state.registry.get_model("mock-chat-l4")
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gw_app), base_url="http://t") as client:
            video = (await client.post("/api/media/upload", files={"file": ("v.mp4", mp4, "video/mp4")})).json()

            async def send() -> list[dict]:
                conv = (await client.post("/api/conversations", json={"model_id": "mock-chat-l4"})).json()
                r = await client.post(
                    f"/api/conversations/{conv['id']}/messages",
                    json={"model_id": "mock-chat-l4", "content": "what happens?", "input_media_ids": [video["id"]]},
                )
                assert r.status_code == 200
                return [p for m in seen[-1] if isinstance(m["content"], list) for p in m["content"]]

            model.capabilities.supports_video_in = True
            parts = await send()
            vids = [p for p in parts if p["type"] == "input_video"]
            assert len(vids) == 1 and base64.b64decode(vids[0]["input_video"]["data"]) == mp4
            assert not any(p["type"] == "image_url" for p in parts)

            model.capabilities.supports_video_in = False
            parts = await send()
            assert not any(p["type"] == "input_video" for p in parts)
            assert any("cannot watch videos" in p.get("text", "") for p in parts)


async def test_stop_preempts_a_message_load_instead_of_waiting(env_apps) -> None:
    gw_app, _, fake_colab, _ = env_apps
    async with gw_app.router.lifespan_context(gw_app):
        orch = gw_app.state.orchestrator
        real_stage = orch._stage_model

        async def slow_stage(sess, model, **kw):
            await asyncio.sleep(60)  # e.g. a long copy from Drive
            return await real_stage(sess, model, **kw)

        orch._stage_model = slow_stage  # type: ignore[method-assign]
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gw_app), base_url="http://t") as client:
            up = (await client.post("/api/media/upload", files={"file": ("a.png", _png_bytes(), "image/png")})).json()
            conv = (await client.post("/api/conversations", json={"model_id": "mock-image-edit-l4"})).json()
            send = asyncio.create_task(
                client.post(
                    f"/api/conversations/{conv['id']}/messages",
                    json={"model_id": "mock-image-edit-l4", "content": "edit", "input_media_ids": [up["id"]]},
                )
            )
            sess = orch.get_session(conv["id"])
            for _ in range(200):
                if sess.load_owner is not None:
                    break
                await asyncio.sleep(0.02)
            assert sess.load_owner is not None

            await asyncio.wait_for(orch.stop_session("default"), timeout=5)  # used to wait out the load
            resp = await asyncio.wait_for(send, timeout=5)
            assert "PREEMPTED" in resp.text and "Stopped" in resp.text
            assert sess.state == RuntimeState.STOPPED
            assert fake_colab.stop_calls == ["lumenbench-default-l4"]


async def test_stop_cancels_running_generation_and_skips_unload(env_apps) -> None:
    gw_app, _, _, _ = env_apps
    async with gw_app.router.lifespan_context(gw_app):
        orch = gw_app.state.orchestrator
        await orch.ensure_model_ready("mock-chat-l4")
        sess = orch.get_session("default")
        cancels: list[str | None] = []
        unloads: list[str] = []

        async def spy_cancel(cid=None):
            cancels.append(cid)
            return True

        async def spy_unload(s):
            unloads.append(s.conversation_id)

        orch.cancel_generation = spy_cancel  # type: ignore[method-assign]
        orch._unload_session_model = spy_unload  # type: ignore[method-assign]
        async with orch.acquire_session_slot("default"):  # a generation in progress
            await asyncio.wait_for(orch.stop_session("default"), timeout=5)
        assert cancels == ["default"]
        assert unloads == []  # the VM is destroyed anyway; never block Stop on an unload
        assert sess.state == RuntimeState.STOPPED


async def test_stop_does_not_hang_behind_a_stuck_transition(env_apps) -> None:
    gw_app, _, fake_colab, _ = env_apps
    async with gw_app.router.lifespan_context(gw_app):
        orch = gw_app.state.orchestrator
        await orch.ensure_model_ready("mock-chat-l4")
        sess = orch.get_session("default")
        orch._stop_lock_timeout_sec = 0.3
        await sess.transition_lock.acquire()  # held by something that never lets go
        try:
            await asyncio.wait_for(orch.stop_session("default"), timeout=5)
        finally:
            sess.transition_lock.release()
        assert sess.state == RuntimeState.STOPPED
        assert fake_colab.stop_calls == ["lumenbench-default-l4"]
        assert any("stopping the VM anyway" in e["message"] for e in orch.get_logs())



async def _wait_until(pred, timeout: float = 5.0) -> None:
    for _ in range(int(timeout / 0.02)):
        if pred():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("condition not met in time")


async def _wait_no_pending(db, timeout: float = 5.0) -> None:
    for _ in range(int(timeout / 0.02)):
        if await db.list_pending_jobs() == []:
            return
        await asyncio.sleep(0.02)
    raise AssertionError("pending jobs did not finish in time")


async def test_closing_the_tab_mid_load_does_not_cancel_the_generation(env_apps) -> None:
    gw_app, _, _, _ = env_apps
    async with gw_app.router.lifespan_context(gw_app):
        orch, db = gw_app.state.orchestrator, gw_app.state.db
        real_stage = orch._stage_model

        async def slow_stage(sess, model, **kw):
            await asyncio.sleep(0.5)  # model still loading when the tab goes away
            return await real_stage(sess, model, **kw)

        orch._stage_model = slow_stage  # type: ignore[method-assign]
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gw_app), base_url="http://t") as client:
            conv = (await client.post("/api/conversations", json={"model_id": "mock-chat-l4"})).json()
            tab = asyncio.create_task(
                client.post(f"/api/conversations/{conv['id']}/messages", json={"model_id": "mock-chat-l4", "content": "hello"})
            )
            await _wait_until(lambda: orch.active_generations() != [])
            tab.cancel()  # the browser disconnects (reload / close)
            with pytest.raises(asyncio.CancelledError):
                await tab
            await _wait_until(lambda: orch.active_generations() == [])
            msgs = (await client.get(f"/api/conversations/{conv['id']}")).json()["messages"]
        assert [m["role"] for m in msgs] == ["user", "assistant"]
        assert "hello" in msgs[-1]["content"]
        assert await db.list_pending_jobs() == []


async def test_gateway_restart_replays_a_dispatched_job_without_rerunning_it(tmp_path: Path) -> None:
    from app.generation import resume_pending_generations

    make_gateway, fake_colab, _ = _restart_env(tmp_path)
    worker_app = make_gateway.worker_app  # type: ignore[attr-defined]
    gw1 = make_gateway()
    async with gw1.router.lifespan_context(gw1):
        await gw1.state.orchestrator.ensure_model_ready("mock-chat-l4")
        db = gw1.state.db
        conv = await db.create_conversation(model_id="mock-chat-l4")
        await db.add_message(conversation_id=conv.id, role="user", model_id="mock-chat-l4", content="tell me", params={})
        await db.add_pending_job(job_id="job_x", conversation_id=conv.id, model_id="mock-chat-l4", content="tell me",
                                 params={}, input_media_ids=[], use_drive_cache=True)
        await db.mark_pending_job("job_x", "dispatched")
    # The old gateway died after dispatching; the worker finished the job on its own.
    wstate = worker_app.state.worker_state
    job = wstate.start_job("chat", "mock-chat-l4", "job_x", {"messages": [{"role": "user", "content": "tell me"}], "params": {}})
    await _wait_until(lambda: job.done)

    gw2 = make_gateway()
    async with gw2.router.lifespan_context(gw2):
        orch, db = gw2.state.orchestrator, gw2.state.db
        await orch.adopt_existing_sessions()
        assert await resume_pending_generations(gw2.state) == ["job_x"]
        await _wait_no_pending(db)
        msgs = (await db.get_conversation(conv.id)).messages
        assert [m.role for m in msgs] == ["user", "assistant"] and "tell me" in msgs[-1].content
        assert msgs[-1].metrics.get("resumed_after_restart") is True
        assert await db.list_pending_jobs() == []
        assert len(wstate.jobs) == 1  # replayed, not run a second time
        assert fake_colab.new_calls == [("lumenbench-default-l4", "L4")]


async def test_gateway_restart_reruns_a_queued_job_and_drops_jobs_without_a_vm(tmp_path: Path) -> None:
    from app.generation import resume_pending_generations

    make_gateway, fake_colab, _ = _restart_env(tmp_path)
    gw1 = make_gateway()
    async with gw1.router.lifespan_context(gw1):
        await gw1.state.orchestrator.ensure_model_ready("mock-chat-l4")
        db = gw1.state.db
        conv = await db.create_conversation(model_id="mock-chat-l4")
        await db.add_message(conversation_id=conv.id, role="user", model_id="mock-chat-l4", content="queued one", params={})
        # Died while the model was still loading: never dispatched to the worker.
        await db.add_pending_job(job_id="job_q", conversation_id=conv.id, model_id="mock-chat-l4", content="queued one",
                                 params={}, input_media_ids=[], use_drive_cache=True)

    gw2 = make_gateway()
    async with gw2.router.lifespan_context(gw2):
        orch, db = gw2.state.orchestrator, gw2.state.db
        await orch.adopt_existing_sessions()
        assert await resume_pending_generations(gw2.state) == ["job_q"]
        await _wait_no_pending(db)
        msgs = (await db.get_conversation(conv.id)).messages
        assert [m.role for m in msgs] == ["user", "assistant"] and "queued one" in msgs[-1].content
        assert await db.list_pending_jobs() == []

        # A job whose VM is gone is dropped, never booting a new VM by itself.
        await db.add_pending_job(job_id="job_gone", conversation_id=conv.id, model_id="mock-chat-l4", content="x",
                                 params={}, input_media_ids=[], use_drive_cache=True)
        fake_colab.active_sessions.clear()
        await orch.stop_session("default")
        assert await resume_pending_generations(gw2.state) == []
        assert await db.list_pending_jobs() == []
        assert any("Dropped an unfinished generation" in e["message"] for e in orch.get_logs())
        assert fake_colab.new_calls == [("lumenbench-default-l4", "L4")]


async def test_restart_resumes_a_load_that_was_in_progress_on_the_vm(tmp_path: Path) -> None:
    make_gateway, fake_colab, _ = _restart_env(tmp_path)
    fake_colab.active_sessions["lumenbench-default-l4"] = "L4"
    wstate = make_gateway.worker_app.state.worker_state  # type: ignore[attr-defined]
    wstate.op = {"kind": "load", "model_id": "mock-chat-l4", "message": "Loading..."}  # old gateway's load
    gw = make_gateway()
    async with gw.router.lifespan_context(gw):
        orch = gw.state.orchestrator
        await orch.adopt_existing_sessions()
        wstate.op = None
        sess = orch.get_session("default")
        assert sess.boot_task is not None
        await asyncio.wait_for(sess.boot_task, timeout=5)
        assert sess.active_model_id == "mock-chat-l4" and sess.state == RuntimeState.READY
        assert any("Resuming the load of mock-chat-l4" in e["message"] for e in orch.get_logs())
        assert fake_colab.new_calls == []



async def test_shutdown_mid_generation_keeps_the_job_for_the_next_start(tmp_path: Path) -> None:
    make_gateway, _, _ = _restart_env(tmp_path)
    gw = make_gateway()
    async with gw.router.lifespan_context(gw):
        orch, db = gw.state.orchestrator, gw.state.db
        real_stage = orch._stage_model

        async def slow_stage(sess, model, **kw):
            await asyncio.sleep(30)
            return await real_stage(sess, model, **kw)

        orch._stage_model = slow_stage  # type: ignore[method-assign]
        conv = await db.create_conversation(model_id="mock-chat-l4")
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gw), base_url="http://t") as client:
            tab = asyncio.create_task(
                client.post(f"/api/conversations/{conv.id}/messages", json={"model_id": "mock-chat-l4", "content": "later"})
            )
            await _wait_until(lambda: orch.active_generations() != [])
            tab.cancel()
            with pytest.raises(asyncio.CancelledError):
                await tab
    # Gateway stopped mid-load: the job row must remain for the next start to resume.
    gw2 = make_gateway()
    async with gw2.router.lifespan_context(gw2):
        jobs = await gw2.state.db.list_pending_jobs()
        assert [j["content"] for j in jobs] == ["later"] and jobs[0]["status"] == "queued"


async def test_other_apps_colab_vms_are_never_adopted_or_stopped(tmp_path: Path) -> None:
    """Lumen Bench only touches its own `lumenbench-*` VMs, never another tool's VMs."""
    from app.runtime_orchestrator import session_name_for

    assert session_name_for("default", "L4") == "lumenbench-default-l4"
    make_gateway, fake_colab, _ = _restart_env(tmp_path)
    fake_colab.active_sessions.update({"othertool-default-l4": "L4", "othertool-ab12cd34-t4": "T4"})
    gw = make_gateway()
    async with gw.router.lifespan_context(gw):
        orch = gw.state.orchestrator
        assert await orch.adopt_existing_sessions() == []
        assert orch.get_session("default").session_name is None
        await orch.stop_all()
        assert fake_colab.stop_calls == []  # Stop All leaves other apps' VMs alone
        assert set(fake_colab.active_sessions) == {"othertool-default-l4", "othertool-ab12cd34-t4"}
