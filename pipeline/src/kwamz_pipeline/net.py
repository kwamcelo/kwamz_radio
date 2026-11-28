"""Shared HTTP plumbing: a generic User-Agent and a polite per-host rate limiter."""

import time
from collections.abc import Callable

import httpx

# Generic on purpose: no personal names, emails or account links.
USER_AGENT = "kwamz-radio-pipeline/0.1.0 ( open-data ingestion )"


def make_client(
    timeout: float = 30.0, transport: httpx.BaseTransport | None = None
) -> httpx.Client:
    return httpx.Client(
        headers={"User-Agent": USER_AGENT},
        timeout=timeout,
        follow_redirects=True,
        transport=transport,
    )


class RateLimiter:
    """Allows at most one call per `interval` seconds."""

    def __init__(
        self,
        interval: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._interval = interval
        self._clock = clock
        self._sleep = sleep
        self._last: float | None = None

    def wait(self) -> None:
        now = self._clock()
        if self._last is not None:
            delay = self._last + self._interval - now
            if delay > 0:
                self._sleep(delay)
                now += delay
        self._last = now
