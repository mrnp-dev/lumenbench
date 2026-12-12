"""Multi-VM per-conversation runtime lifecycle orchestrator."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import inspect
import json
import re
import socket
import tarfile
import tempfile
import time
from collections import deque
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from app.colab_manager import ColabManager, DriveMountHandle
from app.config import Settings
from app.db import Database
from app.idle_watchdog import IdleWatchdog
from app.model_registry import ModelRegistry
from app.schemas import (
    DriveCacheStatus,
    ModelConfig,
    RuntimeSessionStatus,
    RuntimeState,
    RuntimeStatus,
    UsageInfo,
    VMMode,
)
from app.tunnel_manager import TunnelManager


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# Prefix of every Colab VM this app creates or re-attaches to. Distinct from other tools that
# drive Colab, so they never adopt (or stop) each other's VMs.
SESSION_PREFIX = "lumenbench"


def session_name_for(conversation_id: str, gpu: str) -> str:
    """Build deterministic, CLI-safe Colab session name per conversation + GPU."""
    if not conversation_id or conversation_id == "default":
        slug = "default"
    else:
        raw = conversation_id.removeprefix("conv_")
        slug = re.sub(r"[^a-z0-9]", "", raw.lower())[:8] or "chat"
    return f"{SESSION_PREFIX}-{slug}-{gpu.lower()}"


SESSION_NAME_RE = re.compile(rf"^{SESSION_PREFIX}-([a-z0-9]+)-([a-z0-9]+)$")


_MAX_RECONNECT_FAILURES = 3

_WORKER_UP_STATES = frozenset(
    {
        RuntimeState.IDLE_NO_MODEL,
        RuntimeState.STAGING_MODEL,
        RuntimeState.LOADING_MODEL,
        RuntimeState.READY,
        RuntimeState.GENERATING,
        RuntimeState.UNLOADING,
    }
)


def _iter_worker_files(worker_dir: Path) -> list[Path]:
    """Files shipped to the VM (same filter for the tarball and the code hash)."""
    files: list[Path] = []
    for path in sorted(worker_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(worker_dir)
        if any(part in ("__pycache__", "tests", ".pytest_cache") for part in rel.parts):
            continue
        if path.suffix in (".pyc", ".pyo"):
            continue
        files.append(path)
    return files


def worker_code_hash(worker_dir: Path) -> str:
    """Fingerprint of the local worker code, so a re-attached VM can tell if it runs stale code."""
    digest = hashlib.sha256()
    for path in _iter_worker_files(worker_dir):
        digest.update(path.relative_to(worker_dir).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()[:16]


class WorkerJobLostError(RuntimeError):
    """The worker no longer holds a job the gateway wants to resume."""


class RuntimeCancelledError(RuntimeError):
    """Raised when a boot or inference operation is cancelled by stop_session."""


@dataclass
class ManagedSession:
    """Isolated runtime state for a single conversation's dedicated Colab VM."""

    conversation_id: str
    watchdog: IdleWatchdog
    state: RuntimeState = RuntimeState.STOPPED
    session_name: str | None = None
    gpu: str | None = None
    active_model_id: str | None = None
    local_port: int | None = None
    tunnel: TunnelManager | None = None
    drive_mounted: bool = False
    drive_auth_url: str | None = None
    tunnel_connected: bool = False
    # Consecutive reconcile cycles whose tunnel reconnect failed (reset on success).
    reconnect_failures: int = 0
    vram_used_mb: float | None = None
    vram_total_mb: float | None = None
    ram_used_mb: float | None = None
    ram_total_mb: float | None = None
    stage_message: str | None = None
    stage_progress: float | None = None
    last_error: str | None = None

    transition_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    inference_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    boot_task: asyncio.Task[None] | None = None
    booting_model_id: str | None = None
    # Task currently inside ensure_model_ready's critical section (boot or message), so a newer
    # model switch can pre-empt a load that has not finished yet.
    load_owner: asyncio.Task[Any] | None = None
    load_owner_model_id: str | None = None
    preempt_reason: str | None = None
    drive_handle: DriveMountHandle | None = None
    drive_auth_event: asyncio.Event = field(default_factory=asyncio.Event)
    drive_skip_requested: bool = False

    def to_status(self) -> RuntimeSessionStatus:
        return RuntimeSessionStatus(
            conversation_id=self.conversation_id,
            state=self.state,
            session_name=self.session_name,
            gpu=self.gpu,
            active_model_id=self.active_model_id,
            local_port=self.local_port,
            drive_mounted=self.drive_mounted,
            drive_auth_url=self.drive_auth_url,
            tunnel_connected=self.tunnel_connected,
            vram_used_mb=self.vram_used_mb,
            vram_total_mb=self.vram_total_mb,
            ram_used_mb=self.ram_used_mb,
            ram_total_mb=self.ram_total_mb,
            idle_timeout_minutes=self.watchdog.timeout_minutes,
            idle_seconds_remaining=self.watchdog.seconds_remaining(),
            stage_message=self.stage_message,
            stage_progress=self.stage_progress,
            last_error=self.last_error,
        )


class RuntimeOrchestrator:
    """Manages a pool of independent per-conversation Colab VMs and SSH tunnels."""

    def __init__(
        self,
        *,
        settings: Settings,
        registry: ModelRegistry,
        db: Database,
        colab_manager: ColabManager | None = None,
        tunnel_manager: TunnelManager | None = None,
        tunnel_factory: Callable[[int], TunnelManager] | None = None,
        worker_client_factory: Callable[..., httpx.AsyncClient] | None = None,
    ) -> None:
        self.settings = settings
        self.registry = registry
        self.db = db
        self.colab = colab_manager or ColabManager(
            colab_bin=settings.colab_bin,
            auth_mode=settings.colab_auth_mode,
        )
        self._single_tunnel_override = tunnel_manager
        self._tunnel_factory = tunnel_factory
        self._raw_worker_client_factory = worker_client_factory
        self._worker_factory_arity = (
            len(inspect.signature(worker_client_factory).parameters)
            if worker_client_factory is not None
            else 2
        )

        self.usage: UsageInfo = UsageInfo()
        self.vm_mode: VMMode = "shared_vm"
        self.max_concurrent_vms: int = 3
        self.allow_gpu_fallback: bool = True
        self._idle_timeout_minutes: int = registry.policy.default_idle_timeout_minutes
        self._cu_alert_threshold: float | None = None
        self._primary_attempts_before_fallback: int = 2
        self._provision_max_attempts: int = 3
        self._provision_retry_backoff_sec: float = 12.0
        # How long Stop waits for an in-flight transition to unwind before tearing down anyway.
        self._stop_lock_timeout_sec: float = 30.0

        self._sessions: dict[str, ManagedSession] = {}
        self._allocated_ports: set[int] = set()
        self._logs: deque[dict[str, str]] = deque(maxlen=250)
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._cached_model_ids: set[str] = set()
        self._bg_tasks: list[asyncio.Task[None]] = []
        # In-flight generations by conversation, broadcast so every open tab can show them.
        self._generations: dict[str, dict[str, Any]] = {}
        # Set once startup re-attach has run, so pending generations resume only after it.
        self.adoption_done = asyncio.Event()
        self._resume_after_adopt: dict[str, str] = {}
        self._generation_last_push: dict[str, float] = {}

    # ── Backwards-compatible convenience accessors ───────────────────────────

    def _primary_session(self) -> ManagedSession | None:
        if "default" in self._sessions:
            return self._sessions["default"]
        for s in self._sessions.values():
            if s.state != RuntimeState.STOPPED or s.session_name is not None:
                return s
        return next(iter(self._sessions.values()), None)

    @property
    def state(self) -> RuntimeState:
        p = self._primary_session()
        return p.state if p is not None else RuntimeState.STOPPED

    @property
    def session_name(self) -> str | None:
        p = self._primary_session()
        return p.session_name if p is not None else None

    @property
    def gpu(self) -> str | None:
        p = self._primary_session()
        return p.gpu if p is not None else None

    @property
    def active_model_id(self) -> str | None:
        p = self._primary_session()
        return p.active_model_id if p is not None else None

    @property
    def drive_mounted(self) -> bool:
        p = self._primary_session()
        return p.drive_mounted if p is not None else False

    @property
    def drive_auth_url(self) -> str | None:
        p = self._primary_session()
        return p.drive_auth_url if p is not None else None

    @property
    def tunnel_connected(self) -> bool:
        p = self._primary_session()
        return p.tunnel_connected if p is not None else False

    @property
    def vram_used_mb(self) -> float | None:
        p = self._primary_session()
        return p.vram_used_mb if p is not None else None

    @property
    def vram_total_mb(self) -> float | None:
        p = self._primary_session()
        return p.vram_total_mb if p is not None else None

    @property
    def last_error(self) -> str | None:
        p = self._primary_session()
        return p.last_error if p is not None else None

    @property
    def watchdog(self) -> IdleWatchdog:
        return self.get_session("default").watchdog

    @property
    def _boot_task(self) -> asyncio.Task[None] | None:
        p = self._primary_session()
        return p.boot_task if p is not None else None

    # ── Session Pool Helpers ─────────────────────────────────────────────────

    def _resolve_session_key(self, conversation_id: str | None = None) -> str:
        if self.vm_mode == "shared_vm":
            return "default"
        return conversation_id or "default"

    def get_session(self, conversation_id: str = "default") -> ManagedSession:
        cid = self._resolve_session_key(conversation_id)
        if cid not in self._sessions:
            watchdog = IdleWatchdog(
                timeout_minutes=self._idle_timeout_minutes,
                get_state=lambda cid=cid: (
                    self._sessions[cid].state if cid in self._sessions else RuntimeState.STOPPED
                ),
                on_timeout=lambda cid=cid: self._on_idle_timeout(cid),
                check_interval_sec=self.settings.idle_check_interval_sec,
            )
            self._sessions[cid] = ManagedSession(conversation_id=cid, watchdog=watchdog)
        return self._sessions[cid]

    def active_sessions(self) -> list[ManagedSession]:
        return [
            s
            for s in self._sessions.values()
            if s.state != RuntimeState.STOPPED or s.session_name is not None
        ]

    def active_model_ids(self) -> list[str]:
        seen: list[str] = []
        for s in self._sessions.values():
            if s.active_model_id and s.active_model_id not in seen:
                seen.append(s.active_model_id)
        return seen

    def _allocate_port(self) -> int:
        base = self.settings.worker_local_port
        for port in range(base, base + 50):
            if port in self._allocated_ports:
                continue
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                continue
            finally:
                sock.close()
            self._allocated_ports.add(port)
            return port
        raise RuntimeError(f"No free local SSH tunnel ports available near {base}.")

    def _release_port(self, port: int | None) -> None:
        if port is not None:
            self._allocated_ports.discard(port)

    def _create_tunnel_for(self, port: int) -> TunnelManager:
        if self._tunnel_factory is not None:
            return self._tunnel_factory(port)
        if self._single_tunnel_override is not None and len(self._allocated_ports) <= 1:
            return self._single_tunnel_override
        return TunnelManager(
            ssh_bin=self.settings.ssh_bin,
            colab_bin=self.settings.colab_bin,
            auth_mode=self.settings.colab_auth_mode,
            local_port=port,
            remote_port=self.settings.worker_remote_port,
            on_log=self.append_log,
        )

    def _worker_client(self, local_port: int | None, timeout_sec: float) -> httpx.AsyncClient:
        port = local_port or self.settings.worker_local_port
        if self._raw_worker_client_factory is not None:
            if self._worker_factory_arity >= 2:
                return self._raw_worker_client_factory(port, timeout_sec)
            return self._raw_worker_client_factory(timeout_sec)
        return httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{port}",
            timeout=httpx.Timeout(timeout_sec, connect=10.0),
        )

    # ── Settings & Background Loops ──────────────────────────────────────────

    async def start_background_tasks(self) -> None:
        settings_map = await self.db.get_all_settings()
        if "idle_timeout_minutes" in settings_map:
            self.set_idle_timeout_minutes(int(settings_map["idle_timeout_minutes"]))
        if "cu_alert_threshold" in settings_map:
            val = settings_map["cu_alert_threshold"]
            self._cu_alert_threshold = float(val) if val is not None else None
        if "max_concurrent_vms" in settings_map and settings_map["max_concurrent_vms"] is not None:
            self.max_concurrent_vms = max(1, min(5, int(settings_map["max_concurrent_vms"])))
        if "vm_mode" in settings_map and settings_map["vm_mode"] in ("shared_vm", "multi_vm"):
            self.vm_mode = settings_map["vm_mode"]
        if "allow_gpu_fallback" in settings_map and settings_map["allow_gpu_fallback"] is not None:
            self.allow_gpu_fallback = bool(settings_map["allow_gpu_fallback"])

        self._bg_tasks = [
            asyncio.create_task(self._session_reconcile_loop()),
            asyncio.create_task(self._usage_poll_loop()),
            asyncio.create_task(self._adopt_on_startup()),
        ]

    async def shutdown(self) -> None:
        for task in self._bg_tasks:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self._bg_tasks.clear()

        for sess in list(self._sessions.values()):
            await sess.watchdog.stop()
            if sess.boot_task is not None and not sess.boot_task.done():
                sess.boot_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await sess.boot_task
            if sess.tunnel is not None:
                await sess.tunnel.stop()
            self._release_port(sess.local_port)

    def set_idle_timeout_minutes(self, minutes: int) -> None:
        self._idle_timeout_minutes = max(1, min(240, minutes))
        for sess in self._sessions.values():
            sess.watchdog.set_timeout_minutes(self._idle_timeout_minutes)

    def set_max_concurrent_vms(self, limit: int) -> None:
        self.max_concurrent_vms = max(1, min(5, limit))

    def set_allow_gpu_fallback(self, allow: bool) -> None:
        self.allow_gpu_fallback = allow

    def _candidate_gpus(self, model: ModelConfig) -> list[str]:
        candidates = [model.gpu]
        if not self.allow_gpu_fallback:
            return candidates
        for fg in model.fallback_gpus:
            if fg not in candidates:
                candidates.append(fg)
        if (
            model.gpu == "L4"
            and "T4" not in candidates
            and "T4" in self.registry.policy.allowed_gpus
            and "T4" not in self.registry.policy.blocked_gpus
        ):
            candidates.append("T4")
        return candidates

    def _gpu_satisfies_model(self, current_gpu: str | None, model: ModelConfig) -> bool:
        return current_gpu is not None and current_gpu in self._candidate_gpus(model)

    async def set_vm_mode(self, mode: VMMode) -> None:
        self.vm_mode = mode
        await self._broadcast("runtime_state", self.snapshot().model_dump(mode="json"))

    def set_cu_alert_threshold(self, threshold: float | None) -> None:
        self._cu_alert_threshold = threshold
        self._recompute_usage_alert()

    def _recompute_usage_alert(self) -> None:
        if self._cu_alert_threshold is not None and self.usage.balance_cu is not None:
            self.usage.alert_triggered = self.usage.balance_cu <= self._cu_alert_threshold
        else:
            self.usage.alert_triggered = False

    def snapshot(self, conversation_id: str | None = None) -> RuntimeStatus:
        sessions_map: dict[str, RuntimeSessionStatus] = {}
        for cid, sess in self._sessions.items():
            if sess.state != RuntimeState.STOPPED or sess.session_name is not None or sess.last_error:
                sessions_map[cid] = sess.to_status()

        active_count = sum(
            1
            for s in self._sessions.values()
            if s.state != RuntimeState.STOPPED and s.state != RuntimeState.ERROR
        )

        selected: ManagedSession | None = None
        if conversation_id is not None:
            lookup_cid = self._resolve_session_key(conversation_id)
            selected = self._sessions.get(lookup_cid)
        else:
            selected = self._primary_session()

        if selected is None:
            return RuntimeStatus(
                state=RuntimeState.STOPPED,
                conversation_id=conversation_id,
                idle_timeout_minutes=self._idle_timeout_minutes,
                usage=self.usage,
                sessions=sessions_map,
                active_vm_count=active_count,
                max_concurrent_vms=self.max_concurrent_vms,
                vm_mode=self.vm_mode,
            )

        return RuntimeStatus(
            state=selected.state,
            conversation_id=selected.conversation_id,
            session_name=selected.session_name,
            gpu=selected.gpu,
            active_model_id=selected.active_model_id,
            drive_mounted=selected.drive_mounted,
            drive_auth_url=selected.drive_auth_url,
            tunnel_connected=selected.tunnel_connected,
            vram_used_mb=selected.vram_used_mb,
            vram_total_mb=selected.vram_total_mb,
            ram_used_mb=selected.ram_used_mb,
            ram_total_mb=selected.ram_total_mb,
            idle_timeout_minutes=selected.watchdog.timeout_minutes,
            idle_seconds_remaining=selected.watchdog.seconds_remaining(),
            stage_message=selected.stage_message,
            stage_progress=selected.stage_progress,
            usage=self.usage,
            last_error=selected.last_error,
            sessions=sessions_map,
            active_vm_count=active_count,
            max_concurrent_vms=self.max_concurrent_vms,
            vm_mode=self.vm_mode,
        )

    def get_logs(self) -> list[dict[str, str]]:
        return list(self._logs)

    def is_model_drive_cached(self, model_id: str) -> bool:
        return model_id in self._cached_model_ids

    async def append_log(self, line: str, level: str = "info") -> None:
        entry = {"timestamp": _now_iso(), "level": level, "message": line}
        self._logs.append(entry)
        await self._broadcast("worker_log", entry)

    async def _broadcast(self, event: str, data: Any) -> None:
        payload = {"event": event, "data": data}
        stale: list[asyncio.Queue[dict[str, Any]]] = []
        for q in list(self._subscribers):
            try:
                q.put_nowait(payload)
            except asyncio.QueueFull:
                stale.append(q)
        for q in stale:
            self._subscribers.discard(q)

    # ── Shared generation state (visible across tabs) ────────────────────────

    def active_generations(self) -> list[dict[str, Any]]:
        return [dict(g) for g in self._generations.values()]

    async def generation_started(self, conversation_id: str, model_id: str, *, kind: str) -> None:
        self._generations[conversation_id] = {
            "conversation_id": conversation_id,
            "model_id": model_id,
            "kind": kind,
            "started_at": _now_iso(),
            "status": "Preparing request...",
            "progress": None,
            "text": "",
        }
        self._generation_last_push[conversation_id] = time.monotonic()
        await self._broadcast("generation", dict(self._generations[conversation_id]))

    async def generation_update(
        self,
        conversation_id: str,
        *,
        status: str | None = None,
        progress: dict[str, Any] | None = None,
        text_delta: str | None = None,
    ) -> None:
        gen = self._generations.get(conversation_id)
        if gen is None:
            return
        if status is not None:
            gen["status"] = status
        if progress is not None:
            gen["progress"] = progress
        if text_delta:
            gen["text"] += text_delta
            gen["status"] = None
            # Tokens arrive fast; push the accumulated text at most ~4x per second.
            now = time.monotonic()
            if now - self._generation_last_push.get(conversation_id, 0.0) < 0.25:
                return
        self._generation_last_push[conversation_id] = time.monotonic()
        await self._broadcast("generation", dict(gen))

    async def generation_finished(
        self, conversation_id: str, *, message_id: str | None = None, error: str | None = None
    ) -> None:
        self._generations.pop(conversation_id, None)
        self._generation_last_push.pop(conversation_id, None)
        await self._broadcast(
            "generation_done",
            {"conversation_id": conversation_id, "message_id": message_id, "error": error},
        )

    async def _set_session_state(
        self,
        sess: ManagedSession,
        state: RuntimeState,
        *,
        message: str | None = None,
        progress: float | None = None,
        error: str | None = None,
    ) -> None:
        sess.state = state
        sess.stage_message = message
        sess.stage_progress = progress
        if error is not None:
            sess.last_error = error
        elif state in (RuntimeState.READY, RuntimeState.STOPPED):
            sess.last_error = None
        await self._broadcast("runtime_state", self.snapshot().model_dump(mode="json"))

    async def subscribe_events(self) -> AsyncIterator[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=200)
        self._subscribers.add(q)
        try:
            yield {"event": "runtime_state", "data": self.snapshot().model_dump(mode="json")}
            yield {"event": "generations", "data": self.active_generations()}
            while True:
                item = await q.get()
                yield item
        finally:
            self._subscribers.discard(q)

    # ── Lifecycle Operations ─────────────────────────────────────────────────

    async def on_conversation_deleted(self, conversation_id: str) -> None:
        if self.vm_mode == "multi_vm":
            await self.stop_session(conversation_id, reason="conversation_deleted")

    @contextlib.asynccontextmanager
    async def acquire_session_slot(
        self,
        conversation_id: str = "default",
        *,
        on_status: Any = None,
    ) -> AsyncIterator[ManagedSession]:
        sess = self.get_session(conversation_id)
        if sess.inference_lock.locked() and on_status is not None:
            wait_target = (
                f"shared {sess.gpu or 'Colab'} VM"
                if self.vm_mode == "shared_vm"
                else "Colab VM"
            )
            await on_status(
                sess.state,
                f"Waiting for the {wait_target} to finish its current task...",
                None,
            )
        async with sess.inference_lock:
            yield sess

    def take_preempt_reason(self, conversation_id: str) -> str | None:
        """Return (and clear) why this conversation's load was cancelled by a model switch."""
        sess = self.get_session(conversation_id)
        reason, sess.preempt_reason = sess.preempt_reason, None
        return reason

    async def start_in_background(
        self,
        model_id: str,
        *,
        conversation_id: str = "default",
        use_drive_cache: bool = True,
    ) -> None:
        self.registry.require_model(model_id)
        sess = self.get_session(conversation_id)
        if (
            sess.boot_task is not None
            and not sess.boot_task.done()
            and sess.booting_model_id == model_id
        ):
            return
        if sess.boot_task is not None and not sess.boot_task.done():
            sess.boot_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await sess.boot_task

        # The newest choice wins: cancel a load of a different model that is still in progress,
        # even one started by a chat message (that message then reports the switch).
        owner = sess.load_owner
        if (
            owner is not None
            and not owner.done()
            and owner is not asyncio.current_task()
            and sess.load_owner_model_id != model_id
        ):
            target = self.registry.get_model(model_id)
            prev = self.registry.get_model(sess.load_owner_model_id or "")
            sess.preempt_reason = (
                f"Switched to {target.name if target else model_id} before "
                f"{prev.name if prev else 'the previous model'} finished loading."
            )
            await self.append_log(f"[{sess.conversation_id}] {sess.preempt_reason}", level="warn")
            owner.cancel()

        sess.booting_model_id = model_id

        async def _on_wait(st: RuntimeState, _msg: str | None, prog: float | None) -> None:
            target = self.registry.get_model(model_id)
            await self._set_session_state(
                sess,
                st,
                message=(
                    f"Switch to {target.name if target else model_id} queued until the current "
                    "generation finishes..."
                ),
                progress=prog,
            )

        async def _run_bg() -> None:
            try:
                # Never hot-swap under a running generation: take the same slot chat requests use.
                async with self.acquire_session_slot(sess.conversation_id, on_status=_on_wait):
                    await self.ensure_model_ready(
                        model_id,
                        conversation_id=sess.conversation_id,
                        use_drive_cache=use_drive_cache,
                    )
            except asyncio.CancelledError:
                raise
            except Exception:
                return
            finally:
                if sess.booting_model_id == model_id:
                    sess.booting_model_id = None

        sess.boot_task = asyncio.create_task(_run_bg())

    async def ensure_model_ready(
        self,
        model_id: str,
        *,
        conversation_id: str = "default",
        use_drive_cache: bool = True,
        on_status: Any = None,
    ) -> ModelConfig:
        model = self.registry.require_model(model_id)
        self.colab.validate_gpu(model.gpu, self.registry.policy)
        sess = self.get_session(conversation_id)

        # Background boots and chat requests both hold the session slot (acquire_session_slot)
        # while loading, so they are already serialized here; waiting on the boot task from
        # inside the slot would deadlock.

        async def _emit(st: RuntimeState, msg: str, prog: float | None = None) -> None:
            await self._set_session_state(sess, st, message=msg, progress=prog)
            if on_status is not None:
                await on_status(st, msg, prog)

        async with sess.transition_lock:
            sess.watchdog.touch()
            me = asyncio.current_task()
            sess.load_owner = me
            sess.load_owner_model_id = model.id
            try:
                # Case 1: Already loaded & healthy on this conversation's VM
                if (
                    sess.state == RuntimeState.READY
                    and sess.active_model_id == model.id
                    and self._gpu_satisfies_model(sess.gpu, model)
                    and await self._check_worker_health(sess)
                ):
                    return model

                # Case 2: Need fresh/different GPU VM for this conversation
                need_new_vm = (
                    sess.state == RuntimeState.STOPPED
                    or sess.session_name is None
                    or not self._gpu_satisfies_model(sess.gpu, model)
                    or not await self._check_worker_health(sess)
                )

                worker_reattached = False
                if need_new_vm:
                    if sess.session_name is not None and not self._gpu_satisfies_model(sess.gpu, model):
                        await self._teardown_session(
                            sess, reason="gpu_tier_switch", remove_from_pool=False
                        )

                    other_active = [
                        s
                        for s in self.active_sessions()
                        if s is not sess and s.state != RuntimeState.ERROR
                    ]
                    if len(other_active) >= self.max_concurrent_vms:
                        active_labels = ", ".join(
                            f"{s.session_name or s.conversation_id}" for s in other_active
                        )
                        raise RuntimeError(
                            f"Max concurrent Colab VMs ({self.max_concurrent_vms}) reached "
                            f"(active: {active_labels}). Stop one VM or raise the limit in Settings."
                        )

                    candidate_gpus = self._candidate_gpus(model)
                    if sess.local_port is None:
                        sess.local_port = self._allocate_port()
                    if sess.tunnel is None:
                        sess.tunnel = self._create_tunnel_for(sess.local_port)

                    existing_sessions = []
                    with contextlib.suppress(Exception):
                        existing_sessions = await self.colab.list_sessions()

                    reused_gpu: str | None = None
                    reused_name: str | None = None
                    if sess.session_name is not None and sess.gpu in candidate_gpus and any(
                        s.name == sess.session_name and s.hardware.upper() == (sess.gpu or "").upper()
                        for s in existing_sessions
                    ):
                        reused_gpu, reused_name = sess.gpu, sess.session_name
                    for cand_gpu in candidate_gpus if reused_name is None else []:
                        cand_name = session_name_for(sess.conversation_id, cand_gpu)
                        if any(
                            s.name == cand_name and s.hardware.upper() == cand_gpu.upper()
                            for s in existing_sessions
                        ):
                            reused_gpu = cand_gpu
                            reused_name = cand_name
                            break

                    if reused_gpu is not None and reused_name is not None:
                        sess.session_name = reused_name
                        sess.gpu = reused_gpu
                        sess.active_model_id = None
                        await _emit(
                            RuntimeState.BOOTSTRAPPING,
                            f"Reconnecting to Colab {reused_gpu} VM ({reused_name})...",
                        )
                        await self.append_log(
                            f"[{sess.conversation_id}] Reusing existing Colab session {reused_name} ({reused_gpu})"
                        )
                        if use_drive_cache:
                            if await self.colab.is_drive_mounted_via_ssh(reused_name):
                                sess.drive_mounted = True
                                await self.append_log(
                                    f"[{sess.conversation_id}] Google Drive already mounted."
                                )
                            else:
                                await self._perform_drive_mount(sess, on_status=on_status)
                        health = await self._try_attach_worker(sess)
                        if health is not None and (
                            health.get("code_hash") == worker_code_hash(self.settings.worker_dir)
                            # Busy workers keep their (older) code rather than lose in-flight work.
                            or health.get("op")
                            or health.get("busy")
                        ):
                            worker_reattached = True
                            sess.active_model_id = self._known_model_id(health.get("loaded_model_id"))
                            await self.append_log(
                                f"[{sess.conversation_id}] Worker on {reused_name} is healthy and up to date; "
                                f"skipping re-upload (loaded: {sess.active_model_id or 'none'})."
                            )
                        elif health is not None:
                            await self.append_log(
                                f"[{sess.conversation_id}] Worker on {reused_name} runs different code; "
                                "refreshing it.",
                            )
                    else:
                        def _is_412(msg_low: str) -> bool:
                            return (
                                "412" in msg_low
                                or "allocation refused" in msg_low
                                or "too many active sessions" in msg_low
                            )

                        async def _provision_target(
                            s_name: str, t_gpu: str, *, auto_high_mem: bool
                        ) -> None:
                            want_high_mem = model.high_mem or auto_high_mem
                            try:
                                await self.colab.new_session(
                                    s_name,
                                    t_gpu,
                                    self.registry.policy,
                                    high_mem=want_high_mem,
                                )
                            except Exception as hm_exc:
                                hm_low = str(hm_exc).lower()
                                if (
                                    auto_high_mem
                                    and not model.high_mem
                                    and not _is_412(hm_low)
                                    and any(
                                        tok in hm_low
                                        for tok in (
                                            "high-mem",
                                            "high_mem",
                                            "shape",
                                            "503",
                                            "service unavailable",
                                        )
                                    )
                                ):
                                    await self.append_log(
                                        f"[{sess.conversation_id}] High-RAM {t_gpu} allocation failed ({hm_exc}); "
                                        f"retrying standard {t_gpu} shape...",
                                        level="warn",
                                    )
                                    await self.colab.new_session(
                                        s_name,
                                        t_gpu,
                                        self.registry.policy,
                                        high_mem=False,
                                    )
                                    return
                                raise

                        provisioned = False
                        for gpu_idx, target_gpu in enumerate(candidate_gpus):
                            self.colab.validate_gpu(target_gpu, self.registry.policy)
                            session_name = session_name_for(sess.conversation_id, target_gpu)
                            sess.session_name = session_name
                            sess.gpu = target_gpu
                            sess.active_model_id = None

                            has_next_fallback = gpu_idx < len(candidate_gpus) - 1
                            max_attempts = (
                                self._primary_attempts_before_fallback
                                if has_next_fallback
                                else self._provision_max_attempts
                            )
                            is_fallback = gpu_idx > 0
                            if is_fallback:
                                fb_msg = (
                                    f"Colab {candidate_gpus[gpu_idx - 1]} unavailable — falling back to "
                                    f"{target_gpu} ({session_name})..."
                                )
                                await _emit(RuntimeState.PROVISIONING, fb_msg)
                                await self.append_log(
                                    f"[{sess.conversation_id}] {fb_msg}", level="warn"
                                )
                            else:
                                await _emit(
                                    RuntimeState.PROVISIONING,
                                    f"Provisioning Colab {target_gpu} VM ({session_name})...",
                                )
                                await self.append_log(
                                    f"[{sess.conversation_id}] Provisioning {session_name} ({target_gpu}, port {sess.local_port})"
                                )

                            for attempt in range(1, max_attempts + 1):
                                if attempt > 1:
                                    already_live = False
                                    with contextlib.suppress(Exception):
                                        live_sessions = await self.colab.list_sessions()
                                        already_live = any(
                                            s.name == session_name
                                            and s.hardware.upper() == target_gpu.upper()
                                            for s in live_sessions
                                        )
                                    if already_live:
                                        provisioned = True
                                        break
                                try:
                                    await _provision_target(
                                        session_name,
                                        target_gpu,
                                        auto_high_mem=(is_fallback and target_gpu == "T4"),
                                    )
                                    provisioned = True
                                    break
                                except Exception as exc:
                                    msg = str(exc)
                                    msg_low = msg.lower()
                                    if _is_412(msg_low):
                                        self._release_port(sess.local_port)
                                        sess.local_port = None
                                        sess.tunnel = None
                                        sess.session_name = None
                                        sess.gpu = None
                                        blocking: list[str] = [
                                            s.session_name or s.conversation_id
                                            for s in other_active
                                        ]
                                        with contextlib.suppress(Exception):
                                            remote_sessions = await self.colab.list_sessions()
                                            for r in remote_sessions:
                                                label = f"{r.name} ({r.hardware})"
                                                if not any(
                                                    b == r.name or b.startswith(r.name)
                                                    for b in blocking
                                                ):
                                                    blocking.append(label)
                                        if blocking:
                                            held = ", ".join(blocking)
                                            raise RuntimeError(
                                                f"Colab refused VM allocation (blocking active sessions: {held}). "
                                                f"Stop existing session(s) or use Shared Single-VM mode. Details: {msg}"
                                            ) from exc
                                        raise

                                    is_avail_err = any(
                                        tok in msg_low
                                        for tok in (
                                            "503",
                                            "service unavailable",
                                            "not available",
                                            "capacity",
                                            "exhausted",
                                            "timed out",
                                        )
                                    )
                                    if is_avail_err and attempt < max_attempts:
                                        delay = self._provision_retry_backoff_sec * attempt
                                        retry_msg = (
                                            f"Colab {target_gpu} capacity busy (HTTP 503) — retrying in "
                                            f"{int(round(delay))}s (attempt {attempt + 1}/{max_attempts})..."
                                        )
                                        await _emit(RuntimeState.PROVISIONING, retry_msg)
                                        await self.append_log(
                                            f"[{sess.conversation_id}] {retry_msg}", level="warn"
                                        )
                                        await asyncio.sleep(delay)
                                        continue

                                    if is_avail_err and has_next_fallback:
                                        break

                                    self._release_port(sess.local_port)
                                    sess.local_port = None
                                    sess.tunnel = None
                                    sess.session_name = None
                                    sess.gpu = None
                                    raise
                            if provisioned:
                                break

                        await self.db.add_runtime_log(
                            event_type="vm_provisioned",
                            session_name=sess.session_name or "",
                            model_id=model.id,
                            gpu=sess.gpu or model.gpu,
                            details={
                                "conversation_id": sess.conversation_id,
                                "local_port": sess.local_port,
                            },
                        )

                        if use_drive_cache:
                            await self._perform_drive_mount(sess, on_status=on_status)

                    if not worker_reattached:
                        await _emit(
                            RuntimeState.BOOTSTRAPPING,
                            f"Uploading worker & opening SSH tunnel (:{sess.local_port})...",
                        )
                        await self._bootstrap_worker_and_tunnel(sess)
                        await _emit(RuntimeState.IDLE_NO_MODEL, "Worker online.")
                    elif sess.active_model_id is not None and sess.active_model_id != model.id:
                        await _emit(
                            RuntimeState.UNLOADING,
                            f"Hot-swapping on {sess.session_name}: unloading {sess.active_model_id}...",
                        )
                        await self._unload_session_model(sess)
                else:
                    # Case 3: Same conversation VM alive -> hot-swap model inside that VM.
                    # A model (re)load is the cheap moment to refresh stale worker code on the
                    # same VM (e.g. after re-attaching to a VM booted from older code).
                    health = await self._worker_health(sess)
                    loaded_here = (health or {}).get("loaded_model_id")
                    if (
                        health is not None
                        and loaded_here != model.id
                        and health.get("code_hash") != worker_code_hash(self.settings.worker_dir)
                        # Re-uploading restarts the worker: never do it while it is still staging,
                        # loading or generating (e.g. work resumed after a gateway restart).
                        and not health.get("op")
                        and not health.get("busy")
                    ):
                        await _emit(
                            RuntimeState.BOOTSTRAPPING,
                            f"Refreshing worker code on {sess.session_name} before loading {model.name}...",
                        )
                        await self.append_log(
                            f"[{sess.conversation_id}] Worker on {sess.session_name} runs older code; "
                            "re-uploading it on the same VM."
                        )
                        await self._bootstrap_worker_and_tunnel(sess)
                        sess.active_model_id = None
                    if sess.active_model_id is not None and sess.active_model_id != model.id:
                        await _emit(
                            RuntimeState.UNLOADING,
                            f"Hot-swapping on {sess.session_name}: unloading {sess.active_model_id}...",
                        )
                        await self._unload_session_model(sess)

                active_gpu = sess.gpu or model.gpu
                health = await self._worker_health(sess)
                if health is not None and health.get("loaded_model_id") == model.id:
                    sess.active_model_id = model.id
                    await self.append_log(
                        f"[{sess.conversation_id}] {model.id} is already loaded on {sess.session_name}; "
                        "skipping stage/load."
                    )
                else:
                    await _emit(
                        RuntimeState.STAGING_MODEL,
                        f"Staging {model.name} (Drive cache -> VM NVMe)...",
                    )
                    await self._stage_model(
                        sess, model, use_drive_cache=use_drive_cache, on_status=on_status
                    )

                    await _emit(
                        RuntimeState.LOADING_MODEL,
                        f"Loading {model.name} into {active_gpu} VRAM...",
                    )
                    await self._load_model(sess, model)

                await self._refresh_gpu_metrics(sess)
                sess.watchdog.start()
                sess.watchdog.touch()
                await _emit(
                    RuntimeState.READY,
                    f"{model.name} ready on {active_gpu} ({sess.session_name}).",
                )
                await self.db.add_runtime_log(
                    event_type="model_ready",
                    session_name=sess.session_name,
                    model_id=model.id,
                    gpu=active_gpu,
                    cu_balance=self.usage.balance_cu,
                    details={"conversation_id": sess.conversation_id},
                )
                await self.refresh_usage_safe()
                return model
            except (asyncio.CancelledError, RuntimeCancelledError):
                if sess.state == RuntimeState.PROVISIONING and not sess.tunnel_connected:
                    self._release_port(sess.local_port)
                    sess.local_port = None
                    sess.tunnel = None
                    sess.session_name = None
                    sess.gpu = None
                raise
            except Exception as exc:
                await self.append_log(
                    f"[{sess.conversation_id}] Lifecycle error for {model.id}: {exc}",
                    level="error",
                )
                await self._set_session_state(sess, RuntimeState.ERROR, message=str(exc), error=str(exc))
                raise
            finally:
                if sess.load_owner is me:
                    sess.load_owner = None
                    sess.load_owner_model_id = None

    async def _perform_drive_mount(self, sess: ManagedSession, *, on_status: Any = None) -> None:
        assert sess.session_name is not None
        sess.drive_auth_event = asyncio.Event()
        sess.drive_skip_requested = False
        sess.drive_auth_url = None

        async def _on_url(url: str) -> None:
            sess.drive_auth_url = url
            await self._set_session_state(
                sess,
                RuntimeState.AWAITING_DRIVE_AUTH,
                message="Google Drive authorization required to mount persistent model cache.",
            )
            if on_status is not None:
                await on_status(RuntimeState.AWAITING_DRIVE_AUTH, sess.stage_message, None)

        handle = await self.colab.start_drive_mount(
            sess.session_name,
            mount_path="/content/drive",
            on_auth_url=_on_url,
            on_log=self.append_log,
        )
        sess.drive_handle = handle

        if handle.needs_user_approval and not handle.completed:
            await self._set_session_state(
                sess,
                RuntimeState.AWAITING_DRIVE_AUTH,
                message="Approve Google Drive access in your browser, then click Continue.",
            )
            if on_status is not None:
                await on_status(RuntimeState.AWAITING_DRIVE_AUTH, sess.stage_message, None)
            await sess.drive_auth_event.wait()

            if sess.state == RuntimeState.STOPPING:
                raise RuntimeCancelledError("Runtime stopped while awaiting Drive auth.")

            if sess.drive_skip_requested:
                await handle.cancel()
                sess.drive_mounted = False
                sess.drive_auth_url = None
                await self.append_log(f"[{sess.conversation_id}] Drive mount skipped; ephemeral NVMe mode.")
                return

            # Leave AWAITING_DRIVE_AUTH immediately so the UI shows progress instead of
            # a modal that looks unresponsive while the mount finishes (can take ~2 min).
            await self._set_session_state(
                sess,
                RuntimeState.BOOTSTRAPPING,
                message="Verifying Google Drive mount (can take up to 2 min)...",
            )
            if on_status is not None:
                await on_status(RuntimeState.BOOTSTRAPPING, sess.stage_message, None)
            await handle.send_enter()
            await asyncio.wait_for(handle.done_event.wait(), timeout=120.0)

        sess.drive_auth_url = None
        if handle.success:
            sess.drive_mounted = True
            await self.append_log(f"[{sess.conversation_id}] Google Drive mounted at /content/drive.")
        else:
            sess.drive_mounted = False
            await self.append_log(
                f"[{sess.conversation_id}] Drive mount skipped/failed ({handle.error}); ephemeral NVMe mode.",
                level="warn",
            )
        sess.drive_handle = None

    async def complete_drive_auth(
        self,
        *,
        conversation_id: str | None = None,
        skip_drive: bool = False,
    ) -> None:
        target: ManagedSession | None = None
        resolved_cid = self._resolve_session_key(conversation_id) if conversation_id else None
        if resolved_cid and resolved_cid in self._sessions:
            target = self._sessions[resolved_cid]
        else:
            target = next(
                (s for s in self._sessions.values() if s.state == RuntimeState.AWAITING_DRIVE_AUTH),
                None,
            )
        if target is not None:
            target.drive_skip_requested = skip_drive
            target.drive_auth_event.set()

    async def _bootstrap_worker_and_tunnel(self, sess: ManagedSession) -> None:
        assert sess.session_name is not None
        assert sess.tunnel is not None

        worker_dir = self.settings.worker_dir
        if not worker_dir.exists():
            raise FileNotFoundError(f"Worker directory missing: {worker_dir}")

        with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tmp:
            tar_path = Path(tmp.name)

        try:
            with tarfile.open(tar_path, "w:gz") as tar:
                for path in _iter_worker_files(worker_dir):
                    tar.add(path, arcname=str(Path("worker") / path.relative_to(worker_dir)))

            await self.colab.upload_file(sess.session_name, tar_path, "/content/colab_worker.tar.gz")
        finally:
            tar_path.unlink(missing_ok=True)

        port = self.settings.worker_remote_port
        drive_root = self.registry.policy.drive_cache_root
        code_hash = worker_code_hash(worker_dir)
        bootstrap_script = f"""
import importlib.util, os, pathlib, shutil, subprocess, sys, tarfile, time, urllib.request

print("Extracting colab_worker.tar.gz...", flush=True)
dest = pathlib.Path("/content/colab_worker")
if (dest / "worker").exists():
    shutil.rmtree(dest / "worker")
dest.mkdir(parents=True, exist_ok=True)
with tarfile.open("/content/colab_worker.tar.gz", "r:gz") as tf:
    tf.extractall(dest)

req_file = dest / "worker" / "requirements_core.txt"
py_tag = f"py{{sys.version_info.major}}{{sys.version_info.minor}}"
wheel_dir = pathlib.Path("{drive_root}/wheels") / py_tag / "worker_core"
has_uv = shutil.which("uv") is not None
installer = ["uv", "pip", "install", "--system", "-q"] if has_uv else [sys.executable, "-m", "pip", "install", "-q"]

needed = [m for m in ("fastapi", "uvicorn", "httpx", "pydantic", "huggingface_hub", "PIL") if importlib.util.find_spec(m) is None]
if needed:
    print(f"Installing worker core packages: {{needed}}...", flush=True)
    installed = False
    if wheel_dir.exists() and any(wheel_dir.glob("*.whl")):
        try:
            subprocess.run([*installer, "--no-index", "--find-links", str(wheel_dir), "-r", str(req_file)], check=True)
            installed = True
            print("Restored worker core wheels from Drive.", flush=True)
        except Exception as exc:
            print("Offline wheel restore fallback:", exc, flush=True)
    if not installed:
        if pathlib.Path("/content/drive/MyDrive").exists():
            wheel_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run([sys.executable, "-m", "pip", "download", "-q", "-d", str(wheel_dir), "-r", str(req_file)], check=False)
        subprocess.run([*installer, "-r", str(req_file)], check=True)
        print("Installed worker core packages.", flush=True)
else:
    print("Worker core packages already satisfied.", flush=True)

subprocess.run(["pkill", "-f", "uvicorn worker.server:app"], check=False)
time.sleep(0.3)
log_path = dest / "worker.log"
log_f = open(log_path, "w")
env = os.environ.copy()
env["PYTHONPATH"] = str(dest)
env["DRIVE_CACHE_ROOT"] = "{drive_root}"
env["NVME_CACHE_ROOT"] = "{self.registry.policy.nvme_cache_root}"
env["WORKER_CODE_HASH"] = "{code_hash}"
subprocess.Popen(
    [sys.executable, "-m", "uvicorn", "worker.server:app", "--host", "127.0.0.1", "--port", "{port}"],
    cwd=str(dest),
    env=env,
    stdin=subprocess.DEVNULL,
    stdout=log_f,
    stderr=log_f,
    close_fds=True,
    start_new_session=True,
)
log_f.close()

for _ in range(40):
    try:
        with urllib.request.urlopen("http://127.0.0.1:{port}/health", timeout=1.0) as r:
            if r.status == 200:
                print("WORKER_READY", flush=True)
                break
    except Exception:
        time.sleep(0.5)
else:
    tail = log_path.read_text(errors="replace")[-2000:] if log_path.exists() else ""
    raise RuntimeError(f"Worker failed to bind 127.0.0.1:{port}:\\n{{tail}}")
"""
        # Colab allows one `colab ssh` per runtime: drop our tunnel (e.g. when refreshing the
        # worker on a re-attached VM) before the SSH bootstrap, then reopen it below.
        if sess.tunnel.is_running:
            await sess.tunnel.stop()
        sess.tunnel_connected = False
        await self.colab.exec_via_ssh(
            sess.session_name,
            bootstrap_script,
            timeout=300.0,
            on_log=self.append_log,
        )
        await sess.tunnel.start(sess.session_name, ready_timeout=35.0)
        sess.tunnel_connected = True

    async def _worker_health(self, sess: ManagedSession) -> dict[str, Any] | None:
        """Worker /health payload over this session's tunnel, or None when unreachable."""
        if sess.local_port is None:
            return None
        try:
            async with self._worker_client(sess.local_port, 5.0) as client:
                resp = await client.get("/health")
                if resp.status_code == 200:
                    data = resp.json()
                    return data if isinstance(data, dict) else {}
        except Exception:
            pass
        return None

    def _known_model_id(self, model_id: Any) -> str | None:
        if isinstance(model_id, str) and self.registry.get_model(model_id) is not None:
            return model_id
        return None

    async def _try_attach_worker(self, sess: ManagedSession) -> dict[str, Any] | None:
        """Open the tunnel to a running VM and return the worker's health, without re-uploading.

        Retries once with `--force` only when ssh itself died (e.g. a stale `colab ssh` slot
        left by a gateway that exited uncleanly), not when the worker is simply not running.
        """
        assert sess.session_name is not None
        if sess.local_port is None:
            sess.local_port = self._allocate_port()
        if sess.tunnel is None:
            sess.tunnel = self._create_tunnel_for(sess.local_port)
        try:
            await sess.tunnel.start(sess.session_name, ready_timeout=20.0)
        except Exception as exc:
            if "exited early" not in str(exc):
                await sess.tunnel.stop()
                return None
            try:
                await sess.tunnel.start(sess.session_name, ready_timeout=20.0, force=True)
            except Exception:
                await sess.tunnel.stop()
                return None
        health = await self._worker_health(sess)
        if health is None:
            await sess.tunnel.stop()
            sess.tunnel_connected = False
            return None
        sess.tunnel_connected = True
        sess.drive_mounted = sess.drive_mounted or bool(health.get("drive_mounted"))
        return health

    async def _adopt_on_startup(self) -> None:
        try:
            await self.adopt_existing_sessions()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self.append_log(f"Could not re-attach to running Colab VMs: {exc}", level="warn")
        finally:
            self.adoption_done.set()

    async def _conversation_key_for_session(self, name: str, gpu: str) -> str | None:
        if name == session_name_for("default", gpu):
            return "default"
        for conv in await self.db.list_conversations():
            if session_name_for(conv.id, gpu) == name:
                return conv.id
        return None

    async def adopt_existing_sessions(self) -> list[str]:
        """Re-attach to this app's Colab VMs that survived a gateway restart.

        Uses only `colab sessions` (read-only) plus an SSH tunnel; never provisions or stops a VM.
        Returns the adopted session names.
        """
        try:
            remote = await self.colab.list_sessions()
        except Exception:
            self.adoption_done.set()
            raise
        policy = self.registry.policy
        found: list[tuple[str, str]] = []
        for r in remote:
            m = SESSION_NAME_RE.match(r.name)
            if not m:
                continue
            gpu = (r.hardware or m.group(2)).strip().upper()
            if gpu in policy.blocked_gpus or gpu not in policy.allowed_gpus:
                await self.append_log(
                    f"Ignoring running Colab session {r.name}: GPU {gpu} is not allowed by policy.",
                    level="warn",
                )
                continue
            found.append((r.name, gpu))
        if not found:
            self.adoption_done.set()
            return []

        tracked = {s.session_name for s in self._sessions.values() if s.session_name}
        plan: list[tuple[str, str, str]] = []
        leftovers: list[str] = []
        if self.vm_mode == "shared_vm":
            found.sort(key=lambda item: item[0] != session_name_for("default", item[1]))
            name, gpu = found[0]
            if name not in tracked:
                plan.append(("default", name, gpu))
            leftovers = [f"{n} ({g})" for n, g in found[1:] if n not in tracked]
        else:
            for name, gpu in found:
                if name in tracked:
                    continue
                key = await self._conversation_key_for_session(name, gpu)
                if key is None or any(k == key for k, _, _ in plan):
                    leftovers.append(f"{name} ({gpu})")
                else:
                    plan.append((key, name, gpu))

        if leftovers:
            await self.append_log(
                "Other Colab VMs are still running and using compute units: "
                + ", ".join(leftovers)
                + ". Stop them with Stop All or `colab stop`.",
                level="warn",
            )

        adopted: list[str] = []
        for key, name, gpu in plan:
            if await self._adopt_session(self.get_session(key), name, gpu):
                adopted.append(name)
        for cid, model_id in list(self._resume_after_adopt.items()):
            self._resume_after_adopt.pop(cid, None)
            await self.append_log(f"[{cid}] Resuming the load of {model_id} that was in progress on the VM.")
            await self.start_in_background(model_id, conversation_id=cid)
        self.adoption_done.set()
        if adopted:
            await self.refresh_usage_safe()
        return adopted

    async def _adopt_session(self, sess: ManagedSession, name: str, gpu: str) -> bool:
        async with sess.transition_lock:
            if sess.session_name is not None and sess.state != RuntimeState.STOPPED:
                return False
            sess.session_name = name
            sess.gpu = gpu
            sess.active_model_id = None
            cid = sess.conversation_id
            await self._set_session_state(
                sess,
                RuntimeState.BOOTSTRAPPING,
                message=f"Re-attaching to running Colab {gpu} VM ({name})...",
            )
            await self.append_log(f"[{cid}] Found running Colab VM {name} ({gpu}); re-attaching.")

            health = await self._try_attach_worker(sess)
            if health is None:
                self._release_port(sess.local_port)
                sess.local_port = None
                sess.tunnel = None
                sess.tunnel_connected = False
                await self._set_session_state(
                    sess,
                    RuntimeState.IDLE_NO_MODEL,
                    message=f"Colab {gpu} VM running ({name}); the worker restarts on the next model load.",
                )
                await self.append_log(
                    f"[{cid}] Worker on {name} is not responding; it will be restarted on this VM "
                    "at the next model load (no new VM).",
                    level="warn",
                )
            else:
                sess.active_model_id = self._known_model_id(health.get("loaded_model_id"))
                op = health.get("op") or {}
                resume_model = self._known_model_id(op.get("model_id"))
                if resume_model:
                    # A stage/load was running when the old gateway went away; pick it up again
                    # once this re-attach releases the session (the worker's locks dedupe it).
                    self._resume_after_adopt[cid] = resume_model
                if health.get("code_hash") != worker_code_hash(self.settings.worker_dir):
                    await self.append_log(
                        f"[{cid}] Worker on {name} runs older code than this checkout; it will be "
                        "refreshed on this VM the next time a different model is loaded.",
                        level="warn",
                    )
                await self._refresh_gpu_metrics(sess)
                if sess.active_model_id:
                    await self._set_session_state(
                        sess,
                        RuntimeState.READY,
                        message=f"Re-attached: {sess.active_model_id} ready on {gpu} ({name}).",
                    )
                else:
                    await self._set_session_state(
                        sess,
                        RuntimeState.IDLE_NO_MODEL,
                        message=f"Re-attached to {gpu} VM ({name}); no model loaded.",
                    )
            sess.watchdog.start()
            sess.watchdog.touch()
            await self.db.add_runtime_log(
                event_type="vm_reattached",
                session_name=name,
                model_id=sess.active_model_id,
                gpu=gpu,
                details={"conversation_id": cid, "worker_healthy": health is not None},
            )
            return True

    async def _check_worker_health(self, sess: ManagedSession) -> bool:
        try:
            async with self._worker_client(sess.local_port, 5.0) as client:
                resp = await client.get("/health")
                if resp.status_code == 200:
                    data = resp.json()
                    sess.tunnel_connected = True
                    sess.drive_mounted = bool(data.get("drive_mounted", sess.drive_mounted))
                    return True
        except Exception:
            pass
        if sess.tunnel is not None and sess.tunnel.is_running:
            sess.tunnel_connected = await sess.tunnel.probe_health()
        else:
            sess.tunnel_connected = False
        return sess.tunnel_connected

    async def _unload_session_model(self, sess: ManagedSession) -> None:
        try:
            async with self._worker_client(sess.local_port, 60.0) as client:
                resp = await client.post("/models/unload")
                resp.raise_for_status()
        finally:
            sess.active_model_id = None
            await self._refresh_gpu_metrics(sess)

    async def _stage_model(
        self,
        sess: ManagedSession,
        model: ModelConfig,
        *,
        use_drive_cache: bool,
        on_status: Any = None,
    ) -> None:
        payload = {
            "model_cfg": model.model_dump(mode="json"),
            "use_drive_cache": use_drive_cache,
            "hf_token": self.settings.hf_token or None,
        }
        async with self._worker_client(sess.local_port, 1800.0) as client:
            async with client.stream("POST", "/models/stage", json=payload) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line.strip():
                        continue
                    evt = json.loads(line)
                    etype = evt.get("type")
                    msg = evt.get("message", "")
                    prog = evt.get("progress")
                    if msg:
                        await self.append_log(f"[{sess.conversation_id}:{model.id}] {msg}")
                    if etype == "error":
                        raise RuntimeError(msg or "Staging failed")
                    if on_status is not None and msg:
                        await on_status(RuntimeState.STAGING_MODEL, msg, prog)
                    await self._broadcast("stage_progress", evt)

    async def _load_model(self, sess: ManagedSession, model: ModelConfig) -> None:
        model_cfg = model.model_dump(mode="json")
        active_gpu = (sess.gpu or "").upper()
        overrides = model.gpu_runtime_overrides.get(active_gpu, {})
        if overrides:
            model_cfg["runtime_args"] = {
                **(model_cfg.get("runtime_args") or {}),
                **overrides,
            }
            await self.append_log(
                f"[{sess.conversation_id}] Applying {active_gpu} runtime overrides for {model.id}: {overrides}"
            )
        payload = {
            "model_id": model.id,
            "model_cfg": model_cfg,
        }
        async with self._worker_client(sess.local_port, 600.0) as client:
            resp = await client.post("/models/load", json=payload)
            if resp.status_code >= 400:
                raise RuntimeError(f"Worker failed to load {model.id}: {resp.text}")
            try:
                diagnostics = resp.json().get("diagnostics") or []
            except ValueError:
                diagnostics = []
        for line in diagnostics:
            text = str(line)
            await self.append_log(
                f"[{sess.conversation_id}:{model.id}] {text}",
                level="warn" if text.startswith("WARNING") else "info",
            )
        sess.active_model_id = model.id

    async def _refresh_gpu_metrics(self, sess: ManagedSession) -> None:
        try:
            async with self._worker_client(sess.local_port, 5.0) as client:
                resp = await client.get("/system/gpu")
                if resp.status_code == 200:
                    g = resp.json()
                    sess.vram_used_mb = g.get("vram_used_mb")
                    sess.vram_total_mb = g.get("vram_total_mb")
                    sess.ram_used_mb = g.get("ram_used_mb")
                    sess.ram_total_mb = g.get("ram_total_mb")
        except Exception:
            pass

    # ── Stop / Teardown ──────────────────────────────────────────────────────

    async def stop_session(
        self, conversation_id: str, *, reason: str = "manual"
    ) -> RuntimeStatus:
        resolved_cid = self._resolve_session_key(conversation_id)
        sess = self._sessions.get(resolved_cid)
        if sess is None:
            return self.snapshot()

        await self._set_session_state(
            sess, RuntimeState.STOPPING, message=f"Stopping {sess.session_name or conversation_id} ({reason})..."
        )
        if sess.drive_handle is not None:
            sess.drive_skip_requested = True
            sess.drive_auth_event.set()
            await sess.drive_handle.cancel()
            sess.drive_handle = None
        if sess.boot_task is not None and not sess.boot_task.done():
            sess.boot_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await sess.boot_task

        # Pre-empt a load started by a chat request (it holds the transition lock, possibly for
        # minutes, e.g. during an 18 GB Drive copy); the request then reports why it ended.
        owner = sess.load_owner
        if owner is not None and not owner.done() and owner is not asyncio.current_task():
            sess.preempt_reason = (
                f"Stopped {sess.session_name or 'the Colab VM'} before "
                f"{sess.load_owner_model_id or 'the model'} finished loading."
            )
            owner.cancel()

        # Ask the worker to abandon a running generation before its VM goes away.
        if sess.inference_lock.locked() and sess.local_port is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self.cancel_generation(sess.conversation_id), timeout=10.0)

        # Never let Stop hang behind a stuck transition: tear down anyway after a short wait.
        try:
            await asyncio.wait_for(sess.transition_lock.acquire(), timeout=self._stop_lock_timeout_sec)
        except asyncio.TimeoutError:
            await self.append_log(
                f"[{sess.conversation_id}] Stop: an operation did not release the session in "
                f"{int(self._stop_lock_timeout_sec)}s; stopping the VM anyway.",
                level="warn",
            )
            await self._teardown_session(sess, reason=reason)
            return self.snapshot()
        try:
            await self._teardown_session(sess, reason=reason)
        finally:
            sess.transition_lock.release()
        return self.snapshot()

    async def stop_all(self, *, reason: str = "manual") -> RuntimeStatus:
        targets = [s.conversation_id for s in self.active_sessions()]
        if targets:
            await asyncio.gather(
                *(self.stop_session(cid, reason=reason) for cid in targets),
                return_exceptions=True,
            )

        # Also clean up any stray Lumen Bench sessions on the Colab backend
        try:
            remote = await self.colab.list_sessions()
            for r in remote:
                if SESSION_NAME_RE.match(r.name):
                    with contextlib.suppress(Exception):
                        await self.colab.stop_session(r.name)
        except Exception:
            pass

        await self.refresh_usage_safe()
        return self.snapshot()

    async def stop_runtime(
        self,
        *,
        conversation_id: str | None = None,
        all_sessions: bool = False,
        reason: str = "manual",
    ) -> RuntimeStatus:
        if all_sessions or conversation_id is None:
            return await self.stop_all(reason=reason)
        return await self.stop_session(conversation_id, reason=reason)

    async def _teardown_session(
        self, sess: ManagedSession, *, reason: str, remove_from_pool: bool = True
    ) -> None:
        await sess.watchdog.stop()
        session = sess.session_name
        gpu = sess.gpu
        model_id = sess.active_model_id

        # No model unload here: the VM is destroyed right below, and unloading a hung or busy
        # worker could block Stop for up to its 60 s client timeout.
        if sess.tunnel is not None:
            await sess.tunnel.stop()
            sess.tunnel = None
        sess.tunnel_connected = False
        self._release_port(sess.local_port)
        sess.local_port = None

        if session:
            with contextlib.suppress(Exception):
                await self.colab.stop_session(session)
            await self.db.add_runtime_log(
                event_type="vm_stopped",
                session_name=session,
                model_id=model_id,
                gpu=gpu,
                cu_balance=self.usage.balance_cu,
                details={"reason": reason, "conversation_id": sess.conversation_id},
            )
            await self.append_log(f"[{sess.conversation_id}] Stopped Colab session {session} ({reason}).")

        sess.session_name = None
        sess.gpu = None
        sess.active_model_id = None
        sess.drive_mounted = False
        sess.drive_auth_url = None
        sess.vram_used_mb = None
        sess.vram_total_mb = None
        sess.ram_used_mb = None
        sess.ram_total_mb = None
        sess.state = RuntimeState.STOPPED
        sess.stage_message = f"Stopped ({reason})."
        sess.stage_progress = None
        sess.last_error = None
        if remove_from_pool and sess.conversation_id != "default":
            self._sessions.pop(sess.conversation_id, None)
        await self._broadcast("runtime_state", self.snapshot().model_dump(mode="json"))

    # ── Inference Proxies ────────────────────────────────────────────────────

    async def run_image_edit(
        self,
        *,
        conversation_id: str = "default",
        model: ModelConfig,
        prompt: str,
        input_images_b64: list[dict[str, str]],
        params: dict[str, Any],
        request_id: str | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        sess = self.get_session(conversation_id)
        sess.watchdog.touch()
        is_video = model.modality == "image_to_video"
        await self._set_session_state(
            sess,
            RuntimeState.GENERATING,
            message=f"{'Generating video' if is_video else 'Editing image'} with {model.name}...",
        )
        t0 = time.monotonic()
        payload = {
            "model_id": model.id,
            "prompt": prompt,
            "images": input_images_b64,
            "params": {**model.defaults, **params},
            "request_id": request_id,
        }
        try:
            # Video steps can take minutes each with CPU offload; this is the per-read timeout.
            async with self._worker_client(sess.local_port, 1800.0 if is_video else 900.0) as client:
                async with client.stream("POST", "/infer/image-edit", json=payload) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line.strip():
                            continue
                        evt = json.loads(line)
                        sess.watchdog.touch()
                        yield evt
        finally:
            await self._refresh_gpu_metrics(sess)
            sess.watchdog.touch()
            if sess.state == RuntimeState.GENERATING:
                elapsed = int((time.monotonic() - t0) * 1000)
                await self._set_session_state(
                    sess, RuntimeState.READY, message=f"Completed in {elapsed} ms."
                )

    async def run_task(
        self,
        *,
        conversation_id: str = "default",
        model: ModelConfig,
        prompt: str,
        inputs: list[dict[str, str]],
        history: list[dict[str, Any]],
        params: dict[str, Any],
        request_id: str | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Run a Hugging Face task model (speech, vision, text pipelines) with optional attachments."""
        sess = self.get_session(conversation_id)
        sess.watchdog.touch()
        await self._set_session_state(sess, RuntimeState.GENERATING, message=f"Running {model.name}...")
        payload = {
            "model_id": model.id,
            "prompt": prompt,
            "inputs": inputs,
            "history": history,
            "params": {**model.defaults, **params},
            "request_id": request_id,
        }
        try:
            async with self._worker_client(sess.local_port, 900.0) as client:
                async with client.stream("POST", "/infer/task", json=payload) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line.strip():
                            continue
                        evt = json.loads(line)
                        sess.watchdog.touch()
                        yield evt
        finally:
            await self._refresh_gpu_metrics(sess)
            sess.watchdog.touch()
            if sess.state == RuntimeState.GENERATING:
                await self._set_session_state(sess, RuntimeState.READY, message="Ready.")

    async def run_chat(
        self,
        *,
        conversation_id: str = "default",
        model: ModelConfig,
        messages: list[dict[str, Any]],
        params: dict[str, Any],
        request_id: str | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        sess = self.get_session(conversation_id)
        sess.watchdog.touch()
        await self._set_session_state(
            sess, RuntimeState.GENERATING, message=f"Generating with {model.name}..."
        )
        payload = {
            "model_id": model.id,
            "messages": messages,
            "params": {**model.defaults, **params},
            "request_id": request_id,
        }
        try:
            async with self._worker_client(sess.local_port, 900.0) as client:
                async with client.stream("POST", "/infer/chat", json=payload) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line.strip():
                            continue
                        evt = json.loads(line)
                        sess.watchdog.touch()
                        yield evt
        finally:
            await self._refresh_gpu_metrics(sess)
            sess.watchdog.touch()
            if sess.state == RuntimeState.GENERATING:
                await self._set_session_state(sess, RuntimeState.READY, message="Ready.")

    async def worker_job_ids(self, conversation_id: str) -> set[str] | None:
        """Job ids the session's worker still holds, or None when the worker is unreachable."""
        health = await self._worker_health(self.get_session(conversation_id))
        if health is None:
            return None
        return {j.get("id") for j in health.get("jobs") or [] if j.get("id")}

    async def follow_job(
        self, *, conversation_id: str, model: ModelConfig, request_id: str
    ) -> AsyncIterator[dict[str, Any]]:
        """Replay and keep following a worker job started before a gateway restart."""
        sess = self.get_session(conversation_id)
        sess.watchdog.touch()
        await self._set_session_state(
            sess, RuntimeState.GENERATING, message=f"Resuming generation with {model.name}..."
        )
        try:
            async with self._worker_client(sess.local_port, 1800.0) as client:
                async with client.stream("GET", f"/jobs/{request_id}/events") as resp:
                    if resp.status_code == 404:
                        raise WorkerJobLostError(f"The worker no longer has job {request_id}.")
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line.strip():
                            continue
                        sess.watchdog.touch()
                        yield json.loads(line)
        finally:
            await self._refresh_gpu_metrics(sess)
            sess.watchdog.touch()
            if sess.state == RuntimeState.GENERATING:
                await self._set_session_state(sess, RuntimeState.READY, message="Ready.")

    async def cancel_generation(self, conversation_id: str | None = None) -> bool:
        resolved_cid = self._resolve_session_key(conversation_id) if conversation_id else None
        target = self._sessions.get(resolved_cid) if resolved_cid else self._primary_session()
        if target is None or target.local_port is None:
            return False
        try:
            async with self._worker_client(target.local_port, 10.0) as client:
                resp = await client.post("/infer/cancel")
                return resp.status_code == 200
        except Exception:
            return False

    # ── Drive Cache & Telemetry ──────────────────────────────────────────────

    def _any_healthy_session(self) -> ManagedSession | None:
        return next(
            (s for s in self._sessions.values() if s.tunnel_connected and s.local_port is not None),
            None,
        )

    async def get_drive_cache_status(self) -> DriveCacheStatus:
        sess = self._any_healthy_session()
        if sess is None or not await self._check_worker_health(sess):
            return DriveCacheStatus(
                available=False,
                drive_mounted=False,
                note="Start any Colab session to inspect live Google Drive cache contents.",
            )
        async with self._worker_client(sess.local_port, 15.0) as client:
            resp = await client.get("/cache/status")
            resp.raise_for_status()
            data = DriveCacheStatus.model_validate(resp.json())
            self._cached_model_ids = {m.model_id for m in data.models if m.drive_cached}
            return data

    async def delete_drive_cache_model(self, model_id: str) -> dict[str, Any]:
        if model_id in self.active_model_ids():
            raise RuntimeError("Cannot delete Drive cache for a currently active model.")
        sess = self._any_healthy_session()
        if sess is None:
            raise RuntimeError("No active Colab session available to reach Google Drive cache.")
        async with self._worker_client(sess.local_port, 30.0) as client:
            resp = await client.delete(f"/cache/drive/{model_id}")
            resp.raise_for_status()
            self._cached_model_ids.discard(model_id)
            return resp.json()

    async def refresh_usage(self) -> UsageInfo:
        info = await self.colab.get_usage()
        self.usage = info
        self._recompute_usage_alert()
        await self._broadcast("usage_update", self.usage.model_dump(mode="json"))
        return self.usage

    async def refresh_usage_safe(self) -> UsageInfo:
        try:
            return await self.refresh_usage()
        except Exception:
            return self.usage

    async def reconcile_sessions(self) -> None:
        tracked = [
            s
            for s in self._sessions.values()
            if s.session_name is not None
            and s.state not in (RuntimeState.STOPPED, RuntimeState.PROVISIONING, RuntimeState.STOPPING)
        ]
        if not tracked:
            return
        try:
            remote_sessions = await self.colab.list_sessions()
        except Exception:
            return
        remote_names = {r.name for r in remote_sessions}

        for sess in tracked:
            if sess.session_name not in remote_names:
                await self.append_log(
                    f"[{sess.conversation_id}] Session {sess.session_name} disappeared from Colab (preempted/expired).",
                    level="warn",
                )
                async with sess.transition_lock:
                    await sess.watchdog.stop()
                    if sess.tunnel is not None:
                        await sess.tunnel.stop()
                        sess.tunnel = None
                    sess.tunnel_connected = False
                    self._release_port(sess.local_port)
                    sess.local_port = None
                    sess.session_name = None
                    sess.gpu = None
                    sess.active_model_id = None
                    sess.drive_mounted = False
                    await self._set_session_state(
                        sess,
                        RuntimeState.STOPPED,
                        message="Colab session ended remotely (preempted/timed out).",
                    )
                    if sess.conversation_id != "default":
                        self._sessions.pop(sess.conversation_id, None)
            elif (
                sess.tunnel is not None
                and sess.tunnel.session_name
                and not sess.tunnel.is_running
                # Only when a worker should be serving. While booting (or after a failed
                # boot) there is nothing to reach, and each `--force` retry would just
                # evict the boot's own `colab upload`/`colab ssh` connections.
                and sess.state in _WORKER_UP_STATES
            ):
                await self.append_log(
                    f"[{sess.conversation_id}] SSH tunnel dropped; reconnecting...",
                    level="warn",
                )
                ok = await sess.tunnel.reconnect(max_attempts=2)
                sess.tunnel_connected = ok
                if ok:
                    sess.reconnect_failures = 0
                    continue
                sess.reconnect_failures += 1
                if sess.reconnect_failures >= _MAX_RECONNECT_FAILURES:
                    # Worker is hung or gone: stop the `--force` retry loop (ERROR is outside
                    # _WORKER_UP_STATES) instead of evicting connections every cycle forever.
                    sess.reconnect_failures = 0
                    msg = (
                        f"Worker unreachable after {_MAX_RECONNECT_FAILURES} tunnel reconnect "
                        "attempts; stop or restart this session."
                    )
                    await self.append_log(f"[{sess.conversation_id}] {msg}", level="error")
                    await self._set_session_state(sess, RuntimeState.ERROR, message=msg, error=msg)

    async def _on_idle_timeout(self, conversation_id: str) -> None:
        await self.append_log(
            f"[{conversation_id}] Idle timeout reached; stopping its Colab VM to save compute units."
        )
        await self.stop_session(conversation_id, reason="idle_timeout")

    async def _session_reconcile_loop(self) -> None:
        while True:
            await asyncio.sleep(self.settings.session_reconcile_interval_sec)
            await self.reconcile_sessions()

    async def _usage_poll_loop(self) -> None:
        while True:
            await asyncio.sleep(self.settings.usage_poll_interval_sec)
            if self.active_sessions():
                await self.refresh_usage_safe()
