"""OpenSSH local port-forwarding tunnel manager using `colab ssh --proxy-mode`."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable

import httpx

from app.proc_utils import terminate_process_group


class TunnelError(RuntimeError):
    """Raised when the SSH port-forward tunnel cannot be established."""


class TunnelManager:
    """Maintains `ssh -N -L 127.0.0.1:local_port:127.0.0.1:remote_port` to Colab."""

    def __init__(
        self,
        *,
        ssh_bin: str = "ssh",
        colab_bin: str = "colab",
        auth_mode: str = "oauth2",
        local_port: int = 8288,
        remote_port: int = 8188,
        on_log: Callable[[str], Awaitable[None]] | None = None,
    ) -> None:
        self.ssh_bin = ssh_bin
        self.colab_bin = colab_bin
        self.auth_mode = auth_mode
        self.local_port = local_port
        self.remote_port = remote_port
        self.on_log = on_log

        self.session_name: str | None = None
        self._process: asyncio.subprocess.Process | None = None
        self._stderr_task: asyncio.Task[None] | None = None

    def build_ssh_command(self, session_name: str, *, force: bool = False) -> list[str]:
        force_flag = "--force " if force else ""
        proxy_cmd = (
            f"{self.colab_bin} --auth={self.auth_mode} ssh --proxy-mode {force_flag}-s {session_name}"
        )
        return [
            self.ssh_bin,
            "-N",
            "-o",
            f"ProxyCommand={proxy_cmd}",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            "ServerAliveInterval=30",
            "-o",
            "ServerAliveCountMax=3",
            "-o",
            "LogLevel=ERROR",
            "-L",
            f"127.0.0.1:{self.local_port}:127.0.0.1:{self.remote_port}",
            "root@colab-runtime",
        ]

    @property
    def is_running(self) -> bool:
        return self._process is not None and self._process.returncode is None

    async def start(
        self, session_name: str, *, ready_timeout: float = 35.0, force: bool = False
    ) -> None:
        await self.stop()
        self.session_name = session_name
        cmd = self.build_ssh_command(session_name, force=force)
        self._process = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
            # Own process group, so stop() also kills the ProxyCommand child
            # (`colab ssh --proxy-mode`), which otherwise outlives ssh as an orphan.
            start_new_session=True,
        )
        self._stderr_task = asyncio.create_task(self._drain_stderr())

        deadline = asyncio.get_running_loop().time() + ready_timeout
        health_url = f"http://127.0.0.1:{self.local_port}/health"
        last_err = ""
        async with httpx.AsyncClient(timeout=2.0) as client:
            while asyncio.get_running_loop().time() < deadline:
                if self._process.returncode is not None:
                    raise TunnelError(
                        f"SSH tunnel exited early ({self._process.returncode}): {last_err}"
                    )
                try:
                    resp = await client.get(health_url)
                    if resp.status_code == 200:
                        return
                except Exception as exc:
                    last_err = str(exc)
                await asyncio.sleep(0.5)

        await self.stop()
        raise TunnelError(
            f"Worker /health did not respond over tunnel within {ready_timeout}s ({last_err})."
        )

    async def _drain_stderr(self) -> None:
        proc = self._process
        if proc is None or proc.stderr is None:
            return
        try:
            while True:
                line = await proc.stderr.readline()
                if not line:
                    break
                msg = line.decode("utf-8", errors="replace").strip()
                if msg and self.on_log is not None:
                    await self.on_log(f"[ssh] {msg}")
        except asyncio.CancelledError:
            raise
        except Exception:
            pass

    async def probe_health(self) -> bool:
        if not self.is_running:
            return False
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                resp = await client.get(f"http://127.0.0.1:{self.local_port}/health")
                return resp.status_code == 200
        except Exception:
            return False

    async def reconnect(self, *, max_attempts: int = 3) -> bool:
        if not self.session_name:
            return False
        target = self.session_name
        delay = 1.0
        for _ in range(max_attempts):
            try:
                await self.start(target, ready_timeout=25.0, force=True)
                return True
            except Exception:
                await asyncio.sleep(delay)
                delay *= 2.0
        return False

    async def stop(self) -> None:
        if self._process is not None:
            # Even if ssh already exited, its proxy child may still be running.
            await terminate_process_group(self._process, grace=3.0)
        self._process = None
        if self._stderr_task is not None and not self._stderr_task.done():
            self._stderr_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._stderr_task
        self._stderr_task = None
