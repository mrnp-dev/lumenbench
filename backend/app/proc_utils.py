"""Helpers for killing a subprocess together with everything it spawned.

`ssh -o ProxyCommand=...` and `colab ssh` fork children (the `colab ssh --proxy-mode`
proxy, an inner `ssh`). Killing only the leader orphans those children, which keep a
connection to the Colab VM open; they pile up until `colab upload`/`colab ssh` on that
VM stall. Spawn with `start_new_session=True` and stop with `terminate_process_group`.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal


def _signal_group(pgid: int, sig: int) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, sig)


async def terminate_process_group(
    proc: asyncio.subprocess.Process, *, grace: float = 3.0
) -> None:
    """SIGTERM the process group led by `proc`, SIGKILL whatever is left after `grace`.

    Runs even when the leader already exited: its children may still be alive.
    `proc` must have been started with `start_new_session=True`.
    """
    pgid = proc.pid
    _signal_group(pgid, signal.SIGTERM)
    if proc.returncode is None:
        try:
            await asyncio.wait_for(proc.wait(), timeout=grace)
        except asyncio.TimeoutError:
            _signal_group(pgid, signal.SIGKILL)
            await proc.wait()
    _signal_group(pgid, signal.SIGKILL)
