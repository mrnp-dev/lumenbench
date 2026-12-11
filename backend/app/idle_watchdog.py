"""Auto-idle shutdown watchdog protecting Colab compute units."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Awaitable, Callable

from app.schemas import RuntimeState


IDLE_ELIGIBLE_STATES = {RuntimeState.READY, RuntimeState.IDLE_NO_MODEL}


class IdleWatchdog:
    """Monitors inactivity and triggers VM shutdown when idle limit expires."""

    def __init__(
        self,
        *,
        timeout_minutes: int,
        get_state: Callable[[], RuntimeState],
        on_timeout: Callable[[], Awaitable[None]],
        check_interval_sec: float = 5.0,
    ) -> None:
        self._timeout_seconds = max(60, timeout_minutes * 60)
        self._get_state = get_state
        self._on_timeout = on_timeout
        self._check_interval_sec = check_interval_sec
        self._last_activity = time.monotonic()
        self._task: asyncio.Task[None] | None = None
        self._triggered = False

    @property
    def timeout_minutes(self) -> int:
        return max(1, round(self._timeout_seconds / 60))

    def set_timeout_minutes(self, minutes: int) -> None:
        self._timeout_seconds = max(60, minutes * 60)

    def touch(self) -> None:
        self._last_activity = time.monotonic()
        self._triggered = False

    def seconds_remaining(self) -> int | None:
        state = self._get_state()
        if state == RuntimeState.STOPPED:
            return None
        if state not in IDLE_ELIGIBLE_STATES:
            return self._timeout_seconds
        elapsed = time.monotonic() - self._last_activity
        return max(0, int(self._timeout_seconds - elapsed))

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        if self._task is not None and not self._task.done():
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        self._task = None

    async def check_once(self) -> bool:
        state = self._get_state()
        if state not in IDLE_ELIGIBLE_STATES:
            if state == RuntimeState.GENERATING:
                self.touch()
            return False

        elapsed = time.monotonic() - self._last_activity
        if elapsed >= self._timeout_seconds and not self._triggered:
            self._triggered = True
            await self._on_timeout()
            return True
        return False

    async def _loop(self) -> None:
        while True:
            try:
                await asyncio.sleep(self._check_interval_sec)
                await self.check_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                # Watchdog loop must remain resilient across transient errors.
                await asyncio.sleep(self._check_interval_sec)
