"""
Nearest-neighbor index over pre-computed item-tower embeddings for candidate
generation.

Backends:
  - "faiss": IndexFlatIP. Swap in an approximate index (e.g. IndexHNSWFlat)
    for a catalog of millions.
  - "numpy": the same exact inner-product search as a matrix product. At
    KuaiRec's ~10.7k videos it takes well under a millisecond.
  - "auto" (default): numpy on macOS, faiss elsewhere. The macOS faiss-cpu and
    torch wheels each bundle their own libomp, and a process that loads both
    aborts with "OMP: Error #15" on its first search.
"""
from __future__ import annotations

import sys

import numpy as np


def resolve_backend(backend: str = "auto") -> str:
    if backend == "auto":
        return "numpy" if sys.platform == "darwin" else "faiss"
    if backend not in ("faiss", "numpy"):
        raise ValueError(f"Unknown index backend {backend!r}")
    return backend


class ItemIndex:
    def __init__(self, dim: int, backend: str = "auto", use_gpu: bool = False):
        self.dim = dim
        self.backend = resolve_backend(backend)
        self.item_ids: np.ndarray | None = None
        self._vectors: np.ndarray | None = None
        if self.backend == "faiss":
            import faiss  # imported lazily: see the module docstring

            # Inner product on unit-norm vectors == cosine similarity, matching
            # the F.normalize() applied in Tower.forward().
            self.index = faiss.IndexFlatIP(dim)
            if use_gpu:
                self.index = faiss.index_cpu_to_gpu(faiss.StandardGpuResources(), 0, self.index)

    def build(self, item_embeddings: np.ndarray, item_ids: np.ndarray) -> None:
        assert item_embeddings.shape[1] == self.dim
        vectors = np.ascontiguousarray(item_embeddings, dtype="float32")
        if self.backend == "faiss":
            self.index.add(vectors)
        else:
            self._vectors = vectors
        self.item_ids = np.asarray(item_ids)

    def __len__(self) -> int:
        return 0 if self.item_ids is None else len(self.item_ids)

    def search(self, user_embedding: np.ndarray, top_k: int = 500) -> tuple[np.ndarray, np.ndarray]:
        """Returns (item_ids, scores) for the top_k nearest items to a single
        user embedding (shape (dim,)) or a batch (shape (batch, dim)), best first."""
        if self.item_ids is None:
            raise RuntimeError("Call build() before search().")
        query = np.atleast_2d(user_embedding).astype("float32")
        top_k = min(top_k, len(self))
        if self.backend == "faiss":
            scores, indices = self.index.search(query, top_k)
        else:
            all_scores = query @ self._vectors.T
            part = np.argpartition(-all_scores, top_k - 1, axis=1)[:, :top_k]
            part_scores = np.take_along_axis(all_scores, part, axis=1)
            order = np.argsort(-part_scores, axis=1, kind="stable")
            indices = np.take_along_axis(part, order, axis=1)
            scores = np.take_along_axis(part_scores, order, axis=1)
        return self.item_ids[indices], scores
