"""
Access control for a hosted deployment. Both controls are off by default,
so local use and the test suite are unaffected.

API_KEY             when set, every route except /health and / requires the
                    header `X-API-Key: <key>` (compared in constant time).
RATE_LIMIT_PER_MINUTE
                    when > 0, each client IP may start at most this many
                    analyses per minute (token bucket); the rest get 429 with
                    Retry-After. Keyed on the socket address: behind a reverse
                    proxy, put the limit in the proxy instead, or every user
                    shares one bucket.
"""

from __future__ import annotations

import hmac
import math
import threading
import time

from fastapi import Header, HTTPException, Request

from app.config import settings


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:  # noqa: B008
    expected = settings.api_key
    if not expected:
        return
    if x_api_key is None or not hmac.compare_digest(x_api_key.encode(), expected.encode()):
        raise HTTPException(
            status_code=401,
            detail="Missing or invalid API key (send it in the X-API-Key header).",
            headers={"WWW-Authenticate": "API-Key"},
        )


class RateLimiter:
    """Per-key token bucket: `rate` requests per minute, burst of `rate`."""

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._lock = threading.Lock()
        self._buckets: dict[str, tuple[float, float]] = {}

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()

    def check(self, key: str, rate: int) -> float:
        """0.0 if allowed (and consumes a token), else seconds until allowed."""

        now = self._clock()
        refill = rate / 60.0
        with self._lock:
            tokens, last = self._buckets.get(key, (float(rate), now))
            tokens = min(float(rate), tokens + (now - last) * refill)
            if tokens >= 1.0:
                self._buckets[key] = (tokens - 1.0, now)
                return 0.0
            self._buckets[key] = (tokens, now)
            return (1.0 - tokens) / refill

    def prune(self, max_idle_seconds: float = 600.0) -> None:
        now = self._clock()
        with self._lock:
            for key in [k for k, (_, last) in self._buckets.items() if now - last > max_idle_seconds]:
                del self._buckets[key]


limiter = RateLimiter()


def rate_limit(request: Request) -> None:
    rate = settings.rate_limit_per_minute
    if rate <= 0:
        return
    client = request.client.host if request.client else "unknown"
    wait = limiter.check(client, rate)
    if wait > 0:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit of {rate} analyses per minute exceeded; retry in {math.ceil(wait)} s.",
            headers={"Retry-After": str(math.ceil(wait))},
        )
