"""
Offline ranking metrics: NDCG@k, recall@k, precision@k, coverage, diversity.
"""
from __future__ import annotations

import numpy as np


def dcg_at_k(relevances: list[float], k: int) -> float:
    relevances = np.asarray(relevances[:k], dtype=np.float64)
    if relevances.size == 0:
        return 0.0
    discounts = np.log2(np.arange(2, relevances.size + 2))
    return float(np.sum(relevances / discounts))


def ndcg_at_k(ranked_relevances: list[float], k: int) -> float:
    """ranked_relevances: relevance scores (e.g. watch_ratio) in the order
    the model ranked them, for one user/request."""
    ideal = sorted(ranked_relevances, reverse=True)
    ideal_dcg = dcg_at_k(ideal, k)
    if ideal_dcg == 0:
        return 0.0
    return dcg_at_k(ranked_relevances, k) / ideal_dcg


def mean_ndcg_at_k(all_ranked_relevances: list[list[float]], k: int) -> float:
    scores = [ndcg_at_k(r, k) for r in all_ranked_relevances if r]
    return float(np.mean(scores)) if scores else 0.0


def recall_at_k(ranked_item_ids: list, relevant_item_ids: set, k: int) -> float:
    if not relevant_item_ids:
        return 0.0
    hit = len(set(ranked_item_ids[:k]) & relevant_item_ids)
    return hit / len(relevant_item_ids)


def precision_at_k(ranked_item_ids: list, relevant_item_ids: set, k: int) -> float:
    top = list(ranked_item_ids[:k])
    return sum(item in relevant_item_ids for item in top) / len(top) if top else 0.0


def catalog_coverage(all_recommended_item_ids: list[list], catalog_size: int) -> float:
    """Fraction of the full catalog that ever gets recommended across all
    requests — a low number means the model is only ever surfacing a small
    slice of content (a real risk with pure engagement-maximization)."""
    unique_recommended = {item for rec_list in all_recommended_item_ids for item in rec_list}
    return len(unique_recommended) / catalog_size if catalog_size else 0.0


def intra_list_diversity(item_embeddings: np.ndarray) -> float:
    """Average pairwise cosine distance among a single ranked list's item
    embeddings — higher means the top-N shown to one user is less
    repetitive/near-duplicate."""
    if len(item_embeddings) < 2:
        return 0.0
    normed = item_embeddings / (np.linalg.norm(item_embeddings, axis=1, keepdims=True) + 1e-8)
    sim_matrix = normed @ normed.T
    n = len(item_embeddings)
    off_diagonal_sum = sim_matrix.sum() - np.trace(sim_matrix)
    mean_sim = off_diagonal_sum / (n * (n - 1))
    return float(1 - mean_sim)
