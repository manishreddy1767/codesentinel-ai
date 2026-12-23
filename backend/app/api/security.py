"""
Named account credentials take precedence over loopback-only legacy access.
RATE_LIMIT_PER_MINUTE
                    when > 0, each client IP may start at most this many
                    analyses per minute (token bucket); the rest get 429 with
                    Retry-After. Keyed on the socket address: behind a reverse
                    proxy, put the limit in the proxy instead, or every user
                    shares one bucket.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import threading
import time

from fastapi import Header, HTTPException, Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from app.config import settings
from app.services.storage_service import current_account

_LOCAL_CLIENTS = {"127.0.0.1", "::1", "::ffff:127.0.0.1"}


def authenticate(request: Request, key: str | None) -> str | None:
    if len(request.headers.getlist("x-api-key")) > 1:
        raise HTTPException(400, "Ambiguous credentials.")
    if settings.account_key_hashes:
        digest = hashlib.sha256((key or "").encode()).hexdigest()
        owner = None
        for name, expected in settings.account_key_hashes.items():
            if hmac.compare_digest(digest, expected):
                owner = name
        if owner and key and len(key) >= 32:
            return owner
    elif request.client and request.client.host in _LOCAL_CLIENTS:
        if not settings.api_key or hmac.compare_digest((key or "").encode(), settings.api_key.encode()):
            return None
    raise HTTPException(401, "Missing or invalid API key.", headers={"WWW-Authenticate": "API-Key"})


async def require_api_key(request: Request, x_api_key: str | None = Header(default=None)):  # noqa: B008
    token = current_account.set(authenticate(request, x_api_key))
    try:
        yield
    finally:
        current_account.reset(token)


class RateLimiter:
    """Per-key token bucket: `rate` requests per minute, burst of `rate`."""

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._lock = threading.Lock()
        self._buckets: dict[str, tuple[float, float]] = {}
        self._next_prune = 0.0

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()

    def check(self, key: str, rate: int) -> float:
        """0.0 if allowed (and consumes a token), else seconds until allowed."""

        now = self._clock()
        refill = rate / 60.0
        with self._lock:
            if now >= self._next_prune:
                self._buckets = {k: v for k, v in self._buckets.items() if now - v[1] < 60}
                self._next_prune = now + 60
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


class AnalysisIngress:
    """Authenticate and bound analysis requests before FastAPI parses the body."""

    def __init__(self, app: ASGIApp):
        self.app = app
        self.requests = threading.BoundedSemaphore(settings.max_concurrent_scans)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        original_send = send

        async def private_response(message):
            if message["type"] == "http.response.start":
                message.setdefault("headers", []).append((b"cache-control", b"no-store"))
            await original_send(message)

        send = private_response
        if scope["method"] not in {"POST", "DELETE"}:
            await self.app(scope, receive, send)
            return
        request = Request(scope, receive)
        # CORS response headers alone do not prevent a browser submitting a form.
        origin = request.headers.get("origin")
        if origin is not None and (
            origin in {"null", "*"}
            or (origin != f"{request.url.scheme}://{request.url.netloc}" and origin not in settings.cors_origin_list)
        ):
            await JSONResponse({"detail": "Origin not allowed."}, 403)(scope, receive, send)
            return
        path = scope["path"].rstrip("/")
        root = scope.get("root_path", "").rstrip("/")
        if root and path.startswith(root + "/"):
            path = path[len(root):]
        limits = {
            "/analyze": 12_000_000,  # up to one million escaped Unicode characters
            "/analyze/file": settings.max_upload_bytes,
            "/analyze/repository": settings.max_archive_bytes,
        }
        if scope["method"] != "POST" or path not in limits:
            await self.app(scope, receive, send)
            return
        try:
            authenticate(request, request.headers.get("x-api-key"))
            rate_limit(request)
        except HTTPException as exc:
            await JSONResponse({"detail": exc.detail}, exc.status_code, headers=exc.headers)(scope, receive, send)
            return

        # Include multipart headers and form fields. Check actual bytes even
        # when the transport does not supply Content-Length.
        limit = limits[path] + 65536
        length = request.headers.get("content-length", "0")
        if not length.isascii() or not length.isdecimal() or len(length) > 20:
            await JSONResponse({"detail": "Invalid content length."}, 400)(scope, receive, send)
            return
        remaining = limit
        if int(length) <= limit:
            async def bounded_receive():
                nonlocal remaining
                message = await receive()
                remaining -= len(message.get("body", b""))
                if remaining < 0:
                    raise HTTPException(413, "Request body too large.")
                return message

            if not self.requests.acquire(blocking=False):
                await JSONResponse({"detail": "Analysis capacity reached."}, 503,
                                   headers={"Retry-After": "2"})(scope, receive, send)
                return
            try:
                await self.app(scope, bounded_receive, send)
            finally:
                self.requests.release()
            return
        await JSONResponse({"detail": "Request body too large."}, 413)(scope, receive, send)
