"""
Offline evaluation of the trained system against simple baselines.

1. Retrieval, on held-out (later) big_matrix days: is the next video the user
   watched through among the top-k of the full catalog?
2. Ranking, on small_matrix: every user has watched (nearly) every video, so
   each recommendation has a known outcome instead of a guessed one.

Usage: python -m src.eval.evaluate   (after both training steps)
"""
from __future__ import annotations

import json

import numpy as np
import torch

from src.config import artifacts_dir, load_config
from src.data.dataset import InteractionDataset
from src.data.preprocessing import load_interactions, load_matrix
from src.eval.metrics import catalog_coverage, intra_list_diversity
from src.eval.replay_eval import replay_evaluate
from src.pipeline import Recommender

MAX_RELEVANCE = 2.0  # watch_ratio has outliers in the hundreds; cap them for NDCG
RETRIEVAL_SAMPLE = 50_000


@torch.no_grad()
def evaluate_retrieval(rec: Recommender, df, train_mask: np.ndarray, cfg: dict, ks=(50, 100, 500)) -> dict:
    positive = (df["watch_ratio"] >= cfg["retrieval"]["positive_watch_ratio"]).to_numpy()
    rows = np.flatnonzero(~train_mask & positive)
    rows = np.sort(np.random.default_rng(0).choice(rows, min(RETRIEVAL_SAMPLE, len(rows)), replace=False))
    dataset = InteractionDataset(df, cfg["data"]["session_window"])
    # The service never re-recommends videos from the current session, so skip those targets.
    history, _ = dataset.history(rows)
    rows = rows[~(history == dataset.item_hash[rows][:, None]).any(axis=1)]
    target = np.searchsorted(rec.video_ids, df["video_id"].to_numpy()[rows])
    in_training = rec.impressions[target] > 0

    popular = np.argsort(-rec.impressions, kind="stable")
    rank_of = np.empty(len(popular), dtype=np.int64)
    rank_of[popular] = np.arange(len(popular))
    ranks = {"popularity": rank_of[target]}

    for name, use_session in (("two_tower_no_session", False), ("two_tower", True)):
        out = []
        for i in range(0, len(rows), 4096):
            b = dataset.__getitems__(rows[i : i + 4096])
            length = b["session_len"] if use_session else torch.zeros_like(b["session_len"])
            scores = rec.two_tower.encode_user(b["user_hash"], b["session_history"], length) @ rec.item_vec.T
            own = scores.gather(1, torch.from_numpy(target[i : i + 4096]).unsqueeze(1))
            out.append((scores > own).sum(1).numpy())
        ranks[name] = np.concatenate(out)

    return {
        "requests": len(rows),
        "share_of_targets_seen_in_training": float(in_training.mean()),
        **{
            name: {
                **{f"recall@{k}": float((r < k).mean()) for k in ks},
                **{f"recall@{k}_seen_items": float((r[in_training] < k).mean()) for k in ks},
            }
            for name, r in ranks.items()
        },
    }


def evaluate_ranking(rec: Recommender, small, cfg: dict, k: int = 10) -> dict:
    small = small.assign(item=np.searchsorted(rec.video_ids, small["video_id"].to_numpy()))
    threshold = 1.0  # a "hit" is a video watched past its full length
    requests = []
    for user, group in small.groupby("user_id"):
        items, wr = group["item"].to_numpy(copy=True), group["watch_ratio"].to_numpy()
        requests.append(
            {
                "user_id": user,
                "candidate_item_ids": items,
                "engaged_item_ids": items[wr > threshold],
                "relevance_by_item": dict(zip(items, np.minimum(wr, MAX_RELEVANCE))),
            }
        )

    rng = np.random.default_rng(0)
    vecs = {r["user_id"]: rec.embed_user(r["user_id"]) for r in requests}
    by_score = lambda items, s: items[np.argsort(-s, kind="stable")]

    def two_stage(user, items):
        near = by_score(items, rec.embeddings[items] @ vecs[user])
        head = near[: cfg["retrieval"]["top_k_candidates"]]
        return np.concatenate([by_score(head, rec.score(user, vecs[user], head)), near[len(head) :]])

    policies = {
        "random": lambda u, items: rng.permutation(items),
        "popularity": lambda u, items: by_score(items, rec.impressions[items]),
        "item_mean_watch_ratio": lambda u, items: by_score(items, rec.item_dense.numpy()[items, 0]),
        "retrieval_only": lambda u, items: by_score(items, rec.embeddings[items] @ vecs[u]),
        "ranker_only": lambda u, items: by_score(items, rec.score(u, vecs[u], items)),
        "retrieval_then_ranker": two_stage,
    }
    catalog = small["item"].nunique()
    results = {"requests": len(requests), "catalog": catalog}
    for name, policy in policies.items():
        tops = []

        def recording(user, items, policy=policy):
            ranked = policy(user, items)
            tops.append(ranked[:k])
            return ranked

        r = replay_evaluate(requests, recording, k)
        results[name] = {
            f"ndcg@{k}": r.mean_ndcg,
            f"precision@{k}": r.mean_precision,
            f"coverage@{k}": catalog_coverage(tops, catalog),
            f"diversity@{k}": float(np.mean([intra_list_diversity(rec.embeddings[t]) for t in tops])),
        }
    return results


def main() -> None:
    cfg = load_config()
    rec = Recommender.load(cfg)
    df, train_mask = load_interactions(cfg)
    results = {
        "retrieval": evaluate_retrieval(rec, df, train_mask, cfg),
        "ranking": evaluate_ranking(rec, load_matrix(cfg, "small_matrix"), cfg),
    }
    (artifacts_dir(cfg) / "metrics.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
