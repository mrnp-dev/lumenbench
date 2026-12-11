"""Async wrapper around the `colab` CLI with GPU guardrails and Drive auth streaming."""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from app.model_registry import validate_gpu_policy
from app.proc_utils import terminate_process_group
from app.schemas import ColabSessionInfo, RegistryPolicy, UsageInfo


class ColabCLIError(RuntimeError):
    """Raised when a `colab` CLI invocation fails."""

    def __init__(self, command: list[str], returncode: int, stderr: str) -> None:
        self.command = command
        self.returncode = returncode
        self.stderr = stderr
        super().__init__(f"Command {' '.join(command)} failed ({returncode}): {stderr.strip()}")


_BALANCE_RE = re.compile(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)\s*compute units", re.I)
_RATE_RE = re.compile(r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)/hr", re.I)
_ASSIGNMENTS_RE = re.compile(r"Active assignments:\s*(\d+)", re.I)
_SESSION_RE = re.compile(
    r"^\[(?P<name>[^\]]+)\]\s+(?P<endpoint>\S+)\s*\|\s*(?P<rest>.+)$"
)
_URL_RE = re.compile(r"(https://[^\s]+)")


def parse_usage_output(text: str) -> UsageInfo:
    """Parse `colab usage` stdout into structured `UsageInfo`."""
    balance = None
    rate = None
    assignments = None

    if m := _BALANCE_RE.search(text):
        balance = float(m.group(1))
    if m := _RATE_RE.search(text):
        rate = float(m.group(1))
    if m := _ASSIGNMENTS_RE.search(text):
        assignments = int(m.group(1))

    return UsageInfo(
        balance_cu=balance,
        burn_rate_cu_per_hour=rate,
        active_assignments=assignments,
        last_checked_at=datetime.now(timezone.utc).isoformat(),
    )


def parse_sessions_output(text: str) -> list[ColabSessionInfo]:
    """Parse `colab sessions` stdout into structured session descriptors."""
    sessions: list[ColabSessionInfo] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = _SESSION_RE.match(line)
        if not m:
            continue
        kv: dict[str, str] = {}
        for part in m.group("rest").split("|"):
            if ":" in part:
                k, v = part.split(":", 1)
                kv[k.strip().lower()] = v.strip()
        sessions.append(
            ColabSessionInfo(
                name=m.group("name").strip(),
                endpoint=m.group("endpoint").strip(),
                hardware=kv.get("hardware", "UNKNOWN"),
                shape=kv.get("shape"),
                variant=kv.get("variant"),
                status=kv.get("status"),
            )
        )
    return sessions


@dataclass
class DriveMountHandle:
    """Tracks an interactive `colab drivemount` subprocess awaiting browser OAuth."""

    session_name: str
    process: asyncio.subprocess.Process
    auth_url: str | None = None
    needs_user_approval: bool = False
    completed: bool = False
    success: bool = False
    error: str | None = None
    ready_event: asyncio.Event = field(default_factory=asyncio.Event)
    done_event: asyncio.Event = field(default_factory=asyncio.Event)
    _reader_task: asyncio.Task[None] | None = None

    async def send_enter(self) -> None:
        """Resume `colab drivemount` after user completes browser OAuth."""
        if self.process.stdin is not None and not self.process.stdin.is_closing():
            self.process.stdin.write(b"\n")
            await self.process.stdin.drain()

    async def cancel(self) -> None:
        await terminate_process_group(self.process, grace=3.0)
        if self._reader_task is not None and not self._reader_task.done():
            self._reader_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._reader_task
        self.done_event.set()


class ColabManager:
    """Executes `colab` CLI commands safely using `exec` arrays (`shell=False`)."""

    def __init__(self, colab_bin: str = "colab", auth_mode: str = "oauth2") -> None:
        self.colab_bin = colab_bin
        self.auth_mode = auth_mode

    def _base_cmd(self, *args: str) -> list[str]:
        return [self.colab_bin, f"--auth={self.auth_mode}", *args]

    @staticmethod
    def validate_gpu(gpu: str, policy: RegistryPolicy) -> str:
        return validate_gpu_policy(gpu, policy)

    async def _run(
        self,
        args: list[str],
        *,
        stdin_text: str | None = None,
        extra_env: dict[str, str] | None = None,
        timeout: float = 120.0,
    ) -> tuple[str, str]:
        cmd = self._base_cmd(*args)
        env = None
        if extra_env:
            env = os.environ.copy()
            env.update(extra_env)
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            env=env,
            stdin=asyncio.subprocess.PIPE if stdin_text is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(stdin_text.encode("utf-8") if stdin_text is not None else None),
                timeout=timeout,
            )
        except asyncio.TimeoutError as exc:
            await terminate_process_group(proc, grace=1.0)
            raise ColabCLIError(cmd, -1, f"Timed out after {timeout}s") from exc
        except asyncio.CancelledError:
            await terminate_process_group(proc, grace=1.0)
            raise

        stdout = stdout_b.decode("utf-8", errors="replace")
        stderr = stderr_b.decode("utf-8", errors="replace")
        if proc.returncode != 0:
            raise ColabCLIError(cmd, proc.returncode or 1, stderr or stdout)
        return stdout, stderr

    async def new_session(
        self,
        session_name: str,
        gpu: str,
        policy: RegistryPolicy,
        *,
        high_mem: bool = False,
    ) -> None:
        validated_gpu = self.validate_gpu(gpu, policy)
        args = ["new", "-s", session_name, "--gpu", validated_gpu]
        if high_mem:
            args.append("--high-mem")
        await self._run(
            args,
            extra_env={
                "COLAB_CLI_ASSIGN_RETRIES": "0",
                "COLAB_CLI_RETRY_BACKOFF": "5",
            },
            timeout=120.0,
        )

    async def stop_session(self, session_name: str) -> None:
        await self._run(["stop", "-s", session_name], timeout=60.0)

    async def list_sessions(self) -> list[ColabSessionInfo]:
        stdout, _ = await self._run(["sessions"], timeout=30.0)
        return parse_sessions_output(stdout)

    async def get_usage(self) -> UsageInfo:
        stdout, _ = await self._run(["usage"], timeout=30.0)
        return parse_usage_output(stdout)

    async def upload_file(
        self, session_name: str, local_path: Path, remote_path: str
    ) -> None:
        await self._run(
            ["upload", "-s", session_name, str(local_path), remote_path],
            timeout=180.0,
        )

    async def exec_code(
        self,
        session_name: str,
        code: str,
        *,
        env: dict[str, str] | None = None,
        timeout: float = 180.0,
    ) -> str:
        args = ["exec", "-s", session_name, "--timeout", str(int(timeout))]
        for k, v in (env or {}).items():
            args.extend(["--env", f"{k}={v}"])
        stdout, stderr = await self._run(args, stdin_text=code, timeout=timeout + 30.0)
        return stdout if stdout.strip() else stderr

    async def exec_via_ssh(
        self,
        session_name: str,
        python_code: str,
        *,
        timeout: float = 300.0,
        on_log: Callable[[str], Awaitable[None]] | None = None,
    ) -> str:
        """Execute a Python script on the Colab VM directly over `colab ssh`."""
        cmd = self._base_cmd("ssh", "-s", session_name, "--", "/usr/bin/python3", "-")
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=True,
        )
        assert proc.stdin is not None
        assert proc.stdout is not None

        proc.stdin.write(python_code.encode("utf-8"))
        await proc.stdin.drain()
        proc.stdin.close()

        lines: list[str] = []

        async def _read_all() -> int:
            while True:
                raw = await proc.stdout.readline()  # type: ignore[union-attr]
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                lines.append(line)
                if line and on_log is not None:
                    await on_log(f"[ssh-bootstrap] {line}")
            return await proc.wait()

        try:
            rc = await asyncio.wait_for(_read_all(), timeout=timeout)
        except asyncio.TimeoutError as exc:
            await terminate_process_group(proc, grace=1.0)
            raise ColabCLIError(cmd, -1, f"Timed out after {timeout}s") from exc
        except asyncio.CancelledError:
            await terminate_process_group(proc, grace=1.0)
            raise

        output = "\n".join(lines)
        if rc != 0:
            raise ColabCLIError(cmd, rc, output)
        return output

    async def is_drive_mounted_via_ssh(self, session_name: str) -> bool:
        """Check over SSH whether `/content/drive/MyDrive` is already mounted."""
        try:
            await self._run(
                [
                    "ssh",
                    "-s",
                    session_name,
                    "--",
                    "/usr/bin/python3",
                    "-c",
                    "import pathlib, sys; sys.exit(0 if pathlib.Path('/content/drive/MyDrive').is_dir() else 1)",
                ],
                timeout=15.0,
            )
            return True
        except Exception:
            return False

    async def start_drive_mount(
        self,
        session_name: str,
        *,
        mount_path: str = "/content/drive",
        on_auth_url: Callable[[str], Awaitable[None]] | None = None,
        on_log: Callable[[str], Awaitable[None]] | None = None,
    ) -> DriveMountHandle:
        """Start `colab drivemount` detached from `/dev/tty` so stdin accepts Enter.

        Returns immediately once either:
        - An interactive OAuth consent URL & Enter prompt is detected (`needs_user_approval=True`), or
        - The process finishes automatically because Drive is already authorized.
        """
        cmd = self._base_cmd("drivemount", "-s", session_name, mount_path)
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=True,
        )
        handle = DriveMountHandle(session_name=session_name, process=proc)

        async def _reader() -> None:
            buf = ""
            assert proc.stdout is not None
            try:
                while True:
                    chunk = await proc.stdout.read(512)
                    if not chunk:
                        break
                    text = chunk.decode("utf-8", errors="replace")
                    buf += text

                    while "\n" in buf:
                        line, buf = buf.split("\n", 1)
                        cleaned = line.strip()
                        if cleaned and on_log is not None:
                            await on_log(f"[drivemount] {cleaned}")
                        if m := _URL_RE.search(cleaned):
                            url = m.group(1)
                            if "accounts.google.com" in url or "oauth" in url or "colab" in url:
                                handle.auth_url = url
                                if on_auth_url is not None:
                                    await on_auth_url(url)

                    if "Press Enter after you have granted access" in buf:
                        handle.needs_user_approval = True
                        if m := _URL_RE.search(buf):
                            handle.auth_url = m.group(1)
                            if on_auth_url is not None:
                                await on_auth_url(handle.auth_url)
                        handle.ready_event.set()
                        buf = ""

                if buf.strip() and on_log is not None:
                    await on_log(f"[drivemount] {buf.strip()}")

                rc = await proc.wait()
                handle.completed = True
                handle.success = rc == 0
                if rc != 0:
                    handle.error = f"colab drivemount exited with code {rc}"
                handle.ready_event.set()
                handle.done_event.set()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                handle.completed = True
                handle.success = False
                handle.error = str(exc)
                handle.ready_event.set()
                handle.done_event.set()

        handle._reader_task = asyncio.create_task(_reader())
        await handle.ready_event.wait()
        return handle
