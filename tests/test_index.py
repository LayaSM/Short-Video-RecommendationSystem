import sys

import numpy as np
import pytest

from src.retrieval.faiss_index import ItemIndex, resolve_backend


def test_numpy_index_returns_exact_top_k_best_first():
    rng = np.random.default_rng(0)
    vecs = rng.normal(size=(200, 8)).astype("float32")
    index = ItemIndex(8, backend="numpy")
    index.build(vecs, np.arange(200) + 1000)
    ids, scores = index.search(vecs[3], top_k=10)
    expected = np.argsort(-(vecs @ vecs[3]))[:10] + 1000
    assert ids[0].tolist() == expected.tolist()
    assert np.all(np.diff(scores[0]) <= 0)


def test_top_k_larger_than_catalog_is_clamped():
    index = ItemIndex(2, backend="numpy")
    index.build(np.eye(2, dtype="float32"), np.array([7, 8]))
    assert index.search(np.array([0.0, 1.0]), top_k=50)[0][0].tolist() == [8, 7]


def test_backend_selection():
    assert resolve_backend("auto") == ("numpy" if sys.platform == "darwin" else "faiss")
    with pytest.raises(ValueError):
        resolve_backend("annoy")
