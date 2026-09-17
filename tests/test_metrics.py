import numpy as np

from src.eval.metrics import catalog_coverage, ndcg_at_k, recall_at_k


def test_ndcg_perfect_ranking_is_one():
    assert ndcg_at_k([3, 2, 1], k=3) == 1.0


def test_ndcg_worst_ranking_is_less_than_one():
    assert ndcg_at_k([1, 2, 3], k=3) < 1.0


def test_ndcg_empty_is_zero():
    assert ndcg_at_k([], k=5) == 0.0


def test_recall_at_k_partial_hit():
    ranked = ["a", "b", "c", "d"]
    relevant = {"b", "z"}
    assert recall_at_k(ranked, relevant, k=3) == 0.5


def test_catalog_coverage_bounds():
    recs = [["v1", "v2"], ["v2", "v3"]]
    cov = catalog_coverage(recs, catalog_size=10)
    assert 0.0 <= cov <= 1.0
    assert cov == 3 / 10
