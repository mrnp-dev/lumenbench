"""Tests for `colab` CLI parsing, GPU guardrails, and SSH tunnel command building."""

from __future__ import annotations

import asyncio
import sys

import pytest

from app.colab_manager import ColabManager, parse_sessions_output, parse_usage_output
from app.model_registry import RegistryValidationError
from app.schemas import RegistryPolicy
from app.tunnel_manager import TunnelManager


def test_parse_usage_output() -> None:
    sample = (
        "Current balance: 94.20 compute units\n"
        "Usage rate: 3.40/hr\n"
        "Active assignments: 1\n"
    )
    info = parse_usage_output(sample)
    assert info.balance_cu == pytest.approx(94.20)
    assert info.burn_rate_cu_per_hour == pytest.approx(3.40)
    assert info.active_assignments == 1
    assert info.last_checked_at is not None


def test_parse_sessions_output() -> None:
    sample = (
        "[lumenbench-l4] m-s-abc123 | Hardware: L4 | Shape: Standard | Variant: GPU | Status: IDLE\n"
        "[?] m-s-orphan | Hardware: T4 | Shape: High-RAM | Variant: GPU\n"
    )
    sessions = parse_sessions_output(sample)
    assert len(sessions) == 2
    assert sessions[0].name == "lumenbench-l4"
    assert sessions[0].hardware == "L4"
    assert sessions[0].status == "IDLE"
    assert sessions[1].name == "?"
    assert sessions[1].hardware == "T4"
    assert sessions[1].shape == "High-RAM"


def test_colab_manager_blocks_a100_before_invocation() -> None:
    policy = RegistryPolicy(allowed_gpus=["L4", "T4"], blocked_gpus=["A100", "H100"])
    assert ColabManager.validate_gpu("l4", policy) == "L4"
    assert ColabManager.validate_gpu("T4", policy) == "T4"

    for bad in ("A100", "H100", "UNKNOWN"):
        with pytest.raises(RegistryValidationError):
            ColabManager.validate_gpu(bad, policy)


def test_tunnel_manager_command_uses_proxy_mode_and_force() -> None:
    tm = TunnelManager(
        ssh_bin="/usr/bin/ssh",
        colab_bin="/usr/local/bin/colab",
        auth_mode="oauth2",
        local_port=8188,
        remote_port=8188,
    )
    cmd = tm.build_ssh_command("lumenbench-l4")
    assert cmd[0] == "/usr/bin/ssh"
    assert "-N" in cmd
    assert "127.0.0.1:8188:127.0.0.1:8188" in cmd
    proxy_opt = next(arg for arg in cmd if arg.startswith("ProxyCommand="))
    assert "ssh --proxy-mode -s lumenbench-l4" in proxy_opt
    assert "--force" not in proxy_opt

    cmd_force = tm.build_ssh_command("lumenbench-l4", force=True)
    proxy_opt_force = next(arg for arg in cmd_force if arg.startswith("ProxyCommand="))
    assert "ssh --proxy-mode --force -s lumenbench-l4" in proxy_opt_force


async def test_colab_manager_run_kills_subprocess_on_cancel(monkeypatch: pytest.MonkeyPatch) -> None:
    spawned: list[asyncio.subprocess.Process] = []
    real_exec = asyncio.create_subprocess_exec

    async def _spy_exec(*args, **kwargs):
        proc = await real_exec(*args, **kwargs)
        spawned.append(proc)
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _spy_exec)

    mgr = ColabManager()
    mgr._base_cmd = lambda *_a: [sys.executable, "-c", "import time; time.sleep(30)"]  # type: ignore[method-assign]

    task = asyncio.create_task(mgr._run(["dummy"], timeout=30.0))
    for _ in range(50):
        if spawned:
            break
        await asyncio.sleep(0.02)
    assert len(spawned) == 1
    proc = spawned[0]
    assert proc.returncode is None

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert proc.returncode is not None


async def test_terminate_process_group_kills_orphan_children(tmp_path) -> None:
    """Like ssh + its ProxyCommand: the leader exits, a child must not outlive it."""
    from app.proc_utils import terminate_process_group

    pid_file = tmp_path / "child.pid"
    script = (
        "import subprocess, sys, time; "
        "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
        f"open({str(pid_file)!r}, 'w').write(str(c.pid)); "
        "time.sleep(60)"
    )
    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-c", script, start_new_session=True
    )
    for _ in range(100):
        if pid_file.exists() and pid_file.read_text():
            break
        await asyncio.sleep(0.05)
    child_pid = int(pid_file.read_text())

    await terminate_process_group(proc, grace=2.0)
    assert proc.returncode is not None

    def _alive(pid: int) -> bool:
        try:
            with open(f"/proc/{pid}/stat") as fh:
                return fh.read().rsplit(")", 1)[-1].split()[0] != "Z"
        except (FileNotFoundError, ProcessLookupError):
            return False

    for _ in range(40):
        if not _alive(child_pid):
            break
        await asyncio.sleep(0.05)
    else:
        raise AssertionError("child process survived terminate_process_group")
