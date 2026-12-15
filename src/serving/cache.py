"""
Redis-backed cache for user embeddings, so repeat requests within a session
skip the user tower. Item embeddings are precomputed and held in memory by
the FAISS index, so they do not need caching.

The cache is an optimization only: if Redis is down, requests still succeed.
"""
from __future__ import annotations

import hashlib
import logging

import numpy as np
import redis

log = logging.getLogger(__name__)


class EmbeddingCache:
    def __init__(self, redis_url: str, ttl_s: int = 3600, version: str = "0"):
        """version: identifies the model, so a retrain never serves stale vectors."""
        # redis-py retries with backoff by default, which would eat the latency budget.
        self.client = redis.Redis.from_url(
            redis_url, socket_connect_timeout=0.05, socket_timeout=0.05, retry=None
        )
        self.ttl_s = ttl_s
        self.version = version

    def user_key(self, user_id: str, session_item_ids: list[str]) -> str:
        """The embedding depends on the session too, so both are in the key."""
        digest = hashlib.md5(repr((user_id, session_item_ids)).encode()).hexdigest()
        return f"emb:{self.version}:user:{digest}"

    def get(self, key: str) -> np.ndarray | None:
        try:
            raw = self.client.get(key)
        except redis.RedisError as e:
            log.debug("cache read failed: %s", e)
            return None
        return None if raw is None else np.frombuffer(raw, dtype=np.float32).copy()

    def set(self, key: str, embedding: np.ndarray) -> None:
        try:
            self.client.set(key, embedding.astype(np.float32).tobytes(), ex=self.ttl_s)
        except redis.RedisError as e:
            log.debug("cache write failed: %s", e)
