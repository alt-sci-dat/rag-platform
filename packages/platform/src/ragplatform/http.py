"""Request-level protections for the HTTP API: rate limiting, body limits, early auth.

Token validation and roles live in ``ragplatform.identity``.

`RateLimiter` keeps its state in memory, so its limits apply per worker process.
`RedisRateLimiter` keeps the same token buckets in Redis/Valkey, so every replica
draws from one budget per user; `build_rate_limiter` picks it when REDIS_URL is set.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException

from ragplatform.identity import AuthError

logger = logging.getLogger(__name__)


@dataclass
class _Bucket:
    tokens: float
    updated: float


class RateLimiter:
    """Thread-safe token bucket per caller: `per_minute` sustained, bursts up to the same."""

    def __init__(
        self,
        per_minute: int,
        *,
        clock: Callable[[], float] = time.monotonic,
        max_tracked: int = 10_000,
    ):
        self.per_minute = per_minute
        self._rate = per_minute / 60.0
        self._clock = clock
        self._max_tracked = max_tracked
        self._buckets: dict[str, _Bucket] = {}
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return self.per_minute > 0

    def acquire(self, key: str) -> float:
        """Take one token. Returns 0.0 if allowed, else seconds until a token is free."""
        if not self.enabled:
            return 0.0
        now = self._clock()
        with self._lock:
            bucket = self._buckets.get(key)
            if bucket is None:
                if len(self._buckets) >= self._max_tracked:
                    self._evict_full(now)
                bucket = _Bucket(tokens=float(self.per_minute), updated=now)
                self._buckets[key] = bucket
            else:
                elapsed = max(0.0, now - bucket.updated)
                bucket.tokens = min(float(self.per_minute), bucket.tokens + elapsed * self._rate)
                bucket.updated = now
            if bucket.tokens >= 1.0:
                bucket.tokens -= 1.0
                return 0.0
            return (1.0 - bucket.tokens) / self._rate

    def _evict_full(self, now: float) -> None:
        # Buckets that have fully refilled carry no state worth keeping.
        full = [
            k
            for k, b in self._buckets.items()
            if b.tokens + (now - b.updated) * self._rate >= self.per_minute
        ]
        for k in full:
            del self._buckets[k]
        if len(self._buckets) >= self._max_tracked:
            # Still full (many active callers): drop the least recently seen half.
            oldest = sorted(self._buckets, key=lambda k: self._buckets[k].updated)
            for k in oldest[: len(oldest) // 2]:
                del self._buckets[k]


# Token bucket as one atomic script. It uses the Redis server clock, so replicas with
# skewed clocks still agree. Returns the wait in seconds (0 when allowed) as a string,
# because Redis truncates Lua numbers to integers.
_TOKEN_BUCKET_LUA = """
local rate = tonumber(ARGV[1])
local capacity = tonumber(ARGV[2])
local t = redis.call('TIME')
local now = tonumber(t[1]) + tonumber(t[2]) / 1000000
local state = redis.call('HMGET', KEYS[1], 'tokens', 'ts')
local tokens = tonumber(state[1])
local ts = tonumber(state[2])
if tokens == nil or ts == nil then
  tokens = capacity
  ts = now
end
tokens = math.min(capacity, tokens + math.max(0, now - ts) * rate)
local wait = 0
if tokens >= 1 then
  tokens = tokens - 1
else
  wait = (1 - tokens) / rate
end
redis.call('HSET', KEYS[1], 'tokens', tostring(tokens), 'ts', tostring(now))
redis.call('EXPIRE', KEYS[1], math.ceil(capacity / rate) + 1)
return tostring(wait)
"""


class RedisRateLimiter:
    """Token bucket per caller shared by every replica through Redis/Valkey.

    Same contract as `RateLimiter`. If Redis is unreachable it falls back to an
    in-process bucket (fail open to per-replica limits, not to no limits) and logs
    a warning at most once a minute.
    """

    def __init__(self, per_minute: int, client, *, prefix: str = "ratelimit:"):
        self.per_minute = per_minute
        self._rate = per_minute / 60.0
        self._client = client
        self._prefix = prefix
        self._script = client.register_script(_TOKEN_BUCKET_LUA) if per_minute > 0 else None
        self._fallback = RateLimiter(per_minute)
        self._last_warning = 0.0

    @property
    def enabled(self) -> bool:
        return self.per_minute > 0

    def acquire(self, key: str) -> float:
        if not self.enabled or self._script is None:
            return 0.0
        try:
            wait = self._script(keys=[self._prefix + key], args=[self._rate, self.per_minute])
            return float(wait)
        except Exception as exc:  # noqa: BLE001 - any Redis failure degrades to local limits
            now = time.monotonic()
            if now - self._last_warning > 60:
                self._last_warning = now
                logger.warning(
                    "Shared rate limiter unavailable (%s); using per-replica limits", exc
                )
            return self._fallback.acquire(key)

    def ping(self) -> bool:
        return bool(self._client.ping())


def build_rate_limiter(
    per_minute: int, redis_url: str | None, *, prefix: str = "ratelimit:", client=None
):
    """`RedisRateLimiter` when REDIS_URL is set, else the in-process `RateLimiter`.

    Pass ``client`` to share an existing Redis connection pool; ``prefix`` namespaces
    the keys so several products can share one Valkey.
    """
    if not redis_url:
        return RateLimiter(per_minute)
    if client is None:
        import redis

        client = redis.Redis.from_url(
            redis_url, socket_timeout=0.5, socket_connect_timeout=0.5, health_check_interval=30
        )
    return RedisRateLimiter(per_minute, client, prefix=prefix)


def retry_after_header(seconds: float) -> str:
    return str(max(1, math.ceil(seconds)))


class _BodyTooLarge(HTTPException):
    # An HTTPException so FastAPI's body parser re-raises it (rather than wrapping it
    # in a 400) and the app's exception middleware renders it as a 413.
    def __init__(self, max_bytes: int):
        super().__init__(413, _too_large(max_bytes))


class BodySizeLimitMiddleware:
    """Rejects HTTP requests whose body exceeds the limit with 413.

    Checks Content-Length up front, and also counts streamed bytes so chunked
    requests without a Content-Length cannot bypass the limit. ``path_limits``
    maps exact paths to their own limit (e.g. a larger one for file uploads).
    """

    def __init__(self, app, max_bytes: int, path_limits: dict[str, int] | None = None):
        self.app = app
        self.default_max_bytes = max_bytes
        self.path_limits = path_limits or {}

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        max_bytes = self.path_limits.get(scope.get("path", ""), self.default_max_bytes)

        for name, value in scope.get("headers", []):
            if name == b"content-length":
                try:
                    declared = int(value)
                except ValueError:
                    await _send_json(send, 400, "Invalid Content-Length header")
                    return
                if declared > max_bytes:
                    await _send_json(send, 413, _too_large(max_bytes))
                    return

        received = 0
        response_started = False

        async def limited_receive():
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > max_bytes:
                    raise _BodyTooLarge(max_bytes)
            return message

        async def tracking_send(message):
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, tracking_send)
        except _BodyTooLarge:
            if not response_started:
                await _send_json(send, 413, _too_large(max_bytes))


def _too_large(max_bytes: int) -> str:
    return f"Request body exceeds the {max_bytes}-byte limit"


async def _send_json(send, status: int, detail: str) -> None:
    body = json.dumps({"detail": detail}).encode()
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


class EarlyAuthMiddleware:
    """Rejects requests to ``paths`` without a valid bearer token before the body is read.

    FastAPI parses request bodies before running dependencies, so without this an
    unauthenticated client could make the server receive and spool a full-size
    multipart upload before getting its 401. The endpoint dependency still does
    the authoritative check (roles and rate limiting).
    """

    def __init__(self, app, get_authenticator: Callable, paths: Iterable[str]):
        self.app = app
        # A callable, so tests (and config reloads) can swap the authenticator.
        self.get_authenticator = get_authenticator
        self.paths = frozenset(paths)

    async def __call__(self, scope, receive, send):
        authenticator = self.get_authenticator()
        if (
            scope["type"] == "http"
            and authenticator is not None
            and scope.get("method") != "OPTIONS"  # CORS preflights carry no token
            and scope.get("path") in self.paths
        ):
            token = _bearer_token(scope)
            try:
                # Key lookups may hit the identity provider; keep them off the loop.
                await run_in_threadpool(authenticator.authenticate, token)
            except AuthError as e:
                body = json.dumps({"detail": e.detail}).encode()
                headers = [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                ]
                headers += [(k.lower().encode(), v.encode()) for k, v in e.headers.items()]
                await send({"type": "http.response.start", "status": e.status, "headers": headers})
                await send({"type": "http.response.body", "body": body})
                return
        await self.app(scope, receive, send)


def _bearer_token(scope) -> str | None:
    for name, value in scope.get("headers", []):
        if name == b"authorization":
            scheme, _, credentials = value.decode("latin-1").partition(" ")
            if scheme.lower() == "bearer" and credentials.strip():
                return credentials.strip()
            return None
    return None
