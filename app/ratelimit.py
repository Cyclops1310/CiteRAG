"""Per-client rate limiting.

CLAUDE.md says to use YOUR OWN rate limiter package here. This module defines the small
interface the API depends on plus a stand-in Redis fixed-window implementation so the
service runs today. To switch: write an adapter class with the same `allow()` method
around your package and return it from services.build_services.
"""
import time
from dataclasses import dataclass
from typing import Protocol

import redis


@dataclass
class Decision:
    allowed: bool
    remaining: int
    retry_after_s: int


class RateLimiter(Protocol):
    def allow(self, client_key: str) -> Decision: ...


class FixedWindowRateLimiter:
    """INCR a per-client counter for the current window; first INCR sets the expiry.
    Known weakness: up to 2x limit across a window boundary (sliding window fixes that)."""

    def __init__(self, r: redis.Redis, limit: int, window_s: int):
        self.r, self.limit, self.window_s = r, limit, window_s

    def allow(self, client_key: str) -> Decision:
        window = int(time.time()) // self.window_s
        key = f"rag:rl:{client_key}:{window}"
        pipe = self.r.pipeline()
        pipe.incr(key)
        pipe.expire(key, self.window_s, nx=True)
        count, _ = pipe.execute()
        retry = self.window_s - int(time.time()) % self.window_s
        return Decision(count <= self.limit, max(0, self.limit - count), retry)
