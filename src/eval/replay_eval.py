"""
Replay-based offline evaluation: a rough offline stand-in for A/B testing.

Real A/B testing needs live traffic. Offline, we can only score a new
ranking policy against interactions that actually happened, so this "replays"
held-out logged interactions and checks, for each request, whether the item
the user actually engaged with appears near the top of what the *new* policy
would have ranked. This is directly useful to cite in interviews: it shows
you understand the gap between offline metrics and online impact, and one
common way teams bridge it before shipping a change.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.eval.metrics import mean_ndcg_at_k, recall_at_k


@dataclass
class ReplayResult:
    mean_ndcg_at_10: float
    mean_recall_at_10: float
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
        - "engaged_item_ids": items the user actually watched/liked/shared (ground truth)
        - "relevance_by_item": {item_id: watch_ratio} for NDCG

    rank_fn: callable(user_id, candidate_item_ids) -> ranked list of item_ids,
        i.e. the policy under evaluation (e.g. wraps MMoERankingModel inference).
    """
    all_relevances = []
    recalls = []

    for req in logged_requests:
        ranked = rank_fn(req["user_id"], req["candidate_item_ids"])
        relevances = [req["relevance_by_item"].get(item_id, 0.0) for item_id in ranked]
        all_relevances.append(relevances)
        recalls.append(recall_at_k(ranked, set(req["engaged_item_ids"]), k))

    return ReplayResult(
        mean_ndcg_at_10=mean_ndcg_at_k(all_relevances, k),
        mean_recall_at_10=float(np.mean(recalls)) if recalls else 0.0,
        num_requests=len(logged_requests),
    )
