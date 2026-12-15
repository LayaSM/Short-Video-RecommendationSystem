"""
Replay-based offline evaluation: a rough offline stand-in for A/B testing.

Real A/B testing needs live traffic. Offline, we can only score a new
ranking policy against interactions that actually happened, so this "replays"
held-out logged interactions and checks, for each request, whether the item
the user actually engaged with appears near the top of what the *new* policy
would have ranked. It is a screening step before an online test, not a
replacement for one: it cannot see how users would react to a new feed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.eval.metrics import mean_ndcg_at_k, precision_at_k, recall_at_k


@dataclass
class ReplayResult:
    k: int
    mean_ndcg: float
    mean_recall: float
    mean_precision: float
    num_requests: int


def replay_evaluate(
    logged_requests: list[dict],
    rank_fn,
    k: int = 10,
) -> ReplayResult:
    """
    logged_requests: list of dicts, each with:
        - "user_id": the requesting user
        - "candidate_item_ids": items shown to the model to rank (retrieval output)
        - "engaged_item_ids": items the user actually watched through (ground truth)
        - "relevance_by_item": {item_id: watch_ratio} for NDCG

    rank_fn: callable(user_id, candidate_item_ids) -> ranked list of item_ids,
        i.e. the policy under evaluation (e.g. wraps MMoERankingModel inference).
    """
    all_relevances = []
    recalls = []
    precisions = []

    for req in logged_requests:
        ranked = rank_fn(req["user_id"], req["candidate_item_ids"])
        relevances = [req["relevance_by_item"].get(item_id, 0.0) for item_id in ranked]
        all_relevances.append(relevances)
        engaged = set(req["engaged_item_ids"])
        recalls.append(recall_at_k(ranked, engaged, k))
        precisions.append(precision_at_k(ranked, engaged, k))

    return ReplayResult(
        k=k,
        mean_ndcg=mean_ndcg_at_k(all_relevances, k),
        mean_recall=float(np.mean(recalls)) if recalls else 0.0,
        mean_precision=float(np.mean(precisions)) if precisions else 0.0,
        num_requests=len(logged_requests),
    )
