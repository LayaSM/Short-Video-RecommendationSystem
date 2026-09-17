"""
Builds and queries a FAISS index over pre-computed item-tower embeddings for
approximate nearest-neighbor candidate generation, so retrieval doesn't
require scoring the entire catalog against every user at request time.
"""
from __future__ import annotations

import numpy as np

try:
    import faiss
except ImportError:  # pragma: no cover
    faiss = None


class ItemIndex:
    def __init__(self, dim: int, use_gpu: bool = False):
        if faiss is None:
            raise ImportError("pip install faiss-cpu (or faiss-gpu)")
        self.dim = dim
        # Inner product on unit-norm vectors == cosine similarity, matching
        # the F.normalize() applied in Tower.forward().
        self.index = faiss.IndexFlatIP(dim)
        self.item_ids: np.ndarray | None = None
        if use_gpu:
            res = faiss.StandardGpuResources()
            self.index = faiss.index_cpu_to_gpu(res, 0, self.index)

    def build(self, item_embeddings: np.ndarray, item_ids: np.ndarray) -> None:
        assert item_embeddings.shape[1] == self.dim
        self.index.add(item_embeddings.astype("float32"))
        self.item_ids = item_ids

    def search(self, user_embedding: np.ndarray, top_k: int = 500) -> tuple[np.ndarray, np.ndarray]:
        """Returns (item_ids, scores) for the top_k nearest items to a single
        user embedding (shape (dim,)) or a batch (shape (batch, dim))."""
        if self.item_ids is None:
            raise RuntimeError("Call build() before search().")
        query = np.atleast_2d(user_embedding).astype("float32")
        scores, indices = self.index.search(query, top_k)
        return self.item_ids[indices], scores
