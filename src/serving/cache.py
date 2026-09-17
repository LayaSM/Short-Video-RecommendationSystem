"""
Redis-backed cache for pre-computed item embeddings and hot-user embeddings,
so the serving path avoids recomputing the item tower for the whole catalog
on every request. Mirrors the semantic-caching approach already used in
TriageAI's inference gateway.
"""
from __future__ import annotations

import numpy as np
import redis


class EmbeddingCache:
    def __init__(self, redis_url: str, ttl_s: int = 3600):
        self.client = redis.Redis.from_url(redis_url)
        self.ttl_s = ttl_s

    def _key(self, namespace: str, entity_id: str) -> str:
        return f"emb:{namespace}:{entity_id}"

    def get(self, namespace: str, entity_id: str) -> np.ndarray | None:
        raw = self.client.get(self._key(namespace, entity_id))
        if raw is None:
            return None
        return np.frombuffer(raw, dtype=np.float32)

    def set(self, namespace: str, entity_id: str, embedding: np.ndarray) -> None:
        self.client.set(
            self._key(namespace, entity_id),
            embedding.astype(np.float32).tobytes(),
            ex=self.ttl_s,
        )

    def get_many(self, namespace: str, entity_ids: list[str]) -> dict[str, np.ndarray]:
        keys = [self._key(namespace, eid) for eid in entity_ids]
        raw_values = self.client.mget(keys)
        return {
            eid: np.frombuffer(raw, dtype=np.float32)
            for eid, raw in zip(entity_ids, raw_values)
            if raw is not None
        }
