"""A small in-memory rate limiter.

Sliding window per key: at most ``limit`` requests in any ``window`` seconds. It is
used where a burst is either an attack or a bill — sign-in and sign-up (password
guessing, by client address), and Ask Bizlytics, insight refreshes and manual syncs
(model usage and sheet reads, by user).

The counters live in the process's memory. That is exact for one API process and
approximate for several (each process counts separately, so the effective limit is
multiplied by the number of processes). A deployment with many workers should also
rate-limit at its reverse proxy; see the README.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque

from fastapi import status

from app.core.errors import AppError

WINDOW_SECONDS = 60.0
# Sweep idle keys once the table grows past this, so an address scan cannot grow it without bound.
MAX_KEYS = 20_000


class RateLimitedError(AppError):
    status_code = status.HTTP_429_TOO_MANY_REQUESTS
    code = "RATE_LIMITED"
    message = "Too many requests. Please wait a moment and try again."

    def __init__(self, retry_after_seconds: float):
        super().__init__()
        self.headers = {"Retry-After": str(max(1, math.ceil(retry_after_seconds)))}


class RateLimiter:
    def __init__(self, window_seconds: float = WINDOW_SECONDS):
        self.window = window_seconds
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def retry_after(self, key: str, limit: int, *, now: float | None = None) -> float | None:
        """Count one request for ``key``. None if it is allowed, else the seconds to wait."""
        now = time.monotonic() if now is None else now
        cutoff = now - self.window
        with self._lock:
            hits = self._hits.setdefault(key, deque())
            while hits and hits[0] <= cutoff:
                hits.popleft()
            if len(hits) >= limit:
                return hits[0] + self.window - now
            hits.append(now)
            if len(self._hits) > MAX_KEYS:
                for stale in [name for name, times in self._hits.items() if not times or times[-1] <= cutoff]:
                    del self._hits[stale]
            return None

    def enforce(self, key: str, limit: int) -> None:
        wait = self.retry_after(key, limit)
        if wait is not None:
            raise RateLimitedError(wait)
