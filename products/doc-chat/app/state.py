"""Per-user state: conversation history and the answer cache, keyed by owner id.

In memory by default (one process). With REDIS_URL set, both live in Redis/Valkey
so any replica can serve any request of a user, and they survive restarts.
Redis failures never fail a request: history reads as empty, the cache misses,
and a warning is logged at most once a minute.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from functools import lru_cache
from typing import Any

logger = logging.getLogger(__name__)

HISTORY_TURNS = 12  # messages kept per user (6 question/answer pairs)


@lru_cache(maxsize=4)
def redis_client(url: str):
    import redis

    return redis.Redis.from_url(
        url, socket_timeout=0.5, socket_connect_timeout=0.5, health_check_interval=30
    )


class _Warn:
    def __init__(self):
        self._last = 0.0

    def __call__(self, what: str, exc: Exception) -> None:
        now = time.monotonic()
        if now - self._last > 60:
            self._last = now
            logger.warning("Shared conversation state unavailable during %s (%s); degrading", what, exc)


class MemoryHistory:
    def __init__(self):
        self._data: dict[str, list[dict]] = {}
        self._lock = threading.Lock()

    def get(self, owner_id: str) -> list[dict]:
        with self._lock:
            return list(self._data.get(owner_id, []))

    def append(self, owner_id: str, messages: list[dict]) -> None:
        with self._lock:
            turns = self._data.setdefault(owner_id, [])
            turns.extend(messages)
            self._data[owner_id] = turns[-HISTORY_TURNS:]

    def clear(self, owner_id: str) -> None:
        with self._lock:
            self._data.pop(owner_id, None)


class RedisHistory:
    def __init__(self, client, ttl_s: int, prefix: str = "docchat:hist:"):
        self._r = client
        self._ttl = ttl_s
        self._prefix = prefix
        self._warn = _Warn()

    def get(self, owner_id: str) -> list[dict]:
        try:
            raw = self._r.lrange(self._prefix + owner_id, 0, -1)
            return [json.loads(x) for x in raw]
        except Exception as exc:  # noqa: BLE001
            self._warn("history read", exc)
            return []

    def append(self, owner_id: str, messages: list[dict]) -> None:
        key = self._prefix + owner_id
        try:
            pipe = self._r.pipeline()
            pipe.rpush(key, *[json.dumps(m) for m in messages])
            pipe.ltrim(key, -HISTORY_TURNS, -1)
            pipe.expire(key, self._ttl)
            pipe.execute()
        except Exception as exc:  # noqa: BLE001
            self._warn("history write", exc)

    def clear(self, owner_id: str) -> None:
        try:
            self._r.delete(self._prefix + owner_id)
        except Exception as exc:  # noqa: BLE001
            self._warn("history clear", exc)


class RedisAnswerCache:
    """Answers keyed by (owner, question), invalidated per owner by bumping a
    generation counter, so invalidation is O(1) and old entries just expire."""

    def __init__(self, client, ttl_s: int, prefix: str = "docchat:cache:"):
        self._r = client
        self._ttl = ttl_s
        self._prefix = prefix
        self._warn = _Warn()

    def _key(self, owner_id: str, question: str) -> str:
        gen = self._r.get(f"{self._prefix}gen:{owner_id}") or b"0"
        digest = hashlib.sha256(question.encode()).hexdigest()[:32]
        return f"{self._prefix}{owner_id}:{gen.decode()}:{digest}"

    def get(self, key: tuple[str, str]) -> Any:
        from app.models import ChatResponse

        try:
            raw = self._r.get(self._key(*key))
            return ChatResponse.model_validate_json(raw) if raw else None
        except Exception as exc:  # noqa: BLE001
            self._warn("cache read", exc)
            return None

    def put(self, key: tuple[str, str], value) -> None:
        try:
            self._r.set(self._key(*key), value.model_dump_json(), ex=self._ttl)
        except Exception as exc:  # noqa: BLE001
            self._warn("cache write", exc)

    def invalidate_owner(self, owner_id: str) -> None:
        try:
            gen_key = f"{self._prefix}gen:{owner_id}"
            pipe = self._r.pipeline()
            pipe.incr(gen_key)
            pipe.expire(gen_key, self._ttl)
            pipe.execute()
        except Exception as exc:  # noqa: BLE001
            self._warn("cache invalidate", exc)


def build_state(redis_url: str, ttl_s: int):
    """Returns (history, cache). In-memory unless REDIS_URL is set."""
    if not redis_url:
        from app.rag import LRUCache

        return MemoryHistory(), LRUCache(capacity=50)
    client = redis_client(redis_url)
    return RedisHistory(client, ttl_s), RedisAnswerCache(client, ttl_s)
