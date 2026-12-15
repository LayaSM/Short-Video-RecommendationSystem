"""
The full recommendation path: retrieval (FAISS) -> ranking (MMoE) ->
exploration re-ranking. Offline evaluation and the API both run this class,
so the offline numbers describe what is actually served.
"""
from __future__ import annotations

import pathlib

import numpy as np
import torch

from src.config import artifacts_dir
from src.data.features import ranking_features
from src.data.preprocessing import hash_id
from src.models.ranking_mmoe import MMoERankingModel, combine_score
from src.models.two_tower import TwoTowerModel, load_two_tower
from src.retrieval.faiss_index import ItemIndex

ARTIFACT_FILES = ("two_tower.pt", "ranking.pt", "items.npz", "users.npz")


def explore(
    item_idx: np.ndarray, scores: np.ndarray, n: int, epsilon: float, rng: np.random.Generator
) -> np.ndarray:
    """Epsilon-greedy over a ranked list: each of the top n slots is, with
    probability epsilon, given to a random candidate from below the cut.
    Returns positions into item_idx; never repeats an item."""
    order = np.argsort(-scores, kind="stable")
    top, rest = order[:n].copy(), order[n:]
    slots = np.flatnonzero(rng.random(len(top)) < epsilon)[: len(rest)]
    top[slots] = rng.choice(rest, size=len(slots), replace=False) if len(slots) else top[slots]
    return top


class Recommender:
    def __init__(self, cfg: dict, two_tower: TwoTowerModel, ranker: MMoERankingModel, items: dict, users: dict):
        self.cfg = cfg
        self.two_tower, self.ranker = two_tower.eval(), ranker.eval()
        self.video_ids = items["video_id"]
        self.embeddings = items["embedding"]
        self.impressions = items["impressions"]
        self.item_vec = torch.from_numpy(items["embedding"])
        self.item_dense = torch.from_numpy(items["dense"])
        self.user_dense = torch.from_numpy(users["dense"])
        self.user_row = {int(u): i for i, u in enumerate(users["user_id"])}
        self.item_row = {int(v): i for i, v in enumerate(self.video_ids)}
        self.weights = {t: c["weight"] for t, c in cfg["ranking"]["tasks"].items()}
        self.index = ItemIndex(self.embeddings.shape[1], cfg["retrieval"].get("index_backend", "auto"))
        self.index.build(self.embeddings, np.arange(len(self.video_ids)))
        # Column 0 of the item features: smoothed mean watch ratio in training.
        self.quality = items["dense"][:, 0]
        self.quality_order = np.argsort(-self.quality, kind="stable")

    @classmethod
    def load(cls, cfg: dict, directory: pathlib.Path | None = None) -> "Recommender":
        directory = directory or artifacts_dir(cfg)
        missing = [f for f in ARTIFACT_FILES if not (directory / f).exists()]
        if missing:
            raise FileNotFoundError(f"Missing {', '.join(missing)} in {directory}; run the training steps first.")
        two_tower = load_two_tower(directory / "two_tower.pt", cfg["embeddings"]["hash_buckets"], cfg["embeddings"]["dim"])
        saved = torch.load(directory / "ranking.pt", map_location="cpu")
        ranker = MMoERankingModel(saved["in_dim"], cfg["ranking"]["num_experts"], cfg["ranking"]["hidden_dims"])
        ranker.load_state_dict(saved["state_dict"])
        return cls(
            cfg, two_tower, ranker, dict(np.load(directory / "items.npz")), dict(np.load(directory / "users.npz"))
        )

    def _user_row(self, user_id) -> int:
        """Row in the user table; the last row holds defaults for unknown users."""
        try:
            return self.user_row.get(int(user_id), len(self.user_dense) - 1)
        except ValueError:
            return len(self.user_dense) - 1

    @torch.no_grad()
    def embed_user(self, user_id, session_item_ids=()) -> np.ndarray:
        buckets, window = self.cfg["embeddings"]["hash_buckets"], self.cfg["data"]["session_window"]
        known = self._user_row(user_id) < len(self.user_dense) - 1
        history = [hash_id(i, buckets) for i in list(session_item_ids)[-window:]]
        return self.two_tower.encode_user(
            torch.tensor([hash_id(user_id, buckets) if known else 0]),
            torch.tensor([history + [0] * (window - len(history))]),
            torch.tensor([len(history)]),
        )[0].numpy()

    def candidates(self, user_vec: np.ndarray, exclude=(), pool: np.ndarray | None = None) -> np.ndarray:
        """Item rows for the ranker to score, from two sources:

        - the two-tower model's nearest videos to the user, and
        - `quality_candidates` of the best-watched videos overall, which the
          tower (trained on what the feed showed next) tends to miss even
          though they are what the ranker rates highest.

        Videos in `exclude` (the current session) are skipped. `pool` limits
        the choice to those item rows, as offline evaluation needs.
        """
        rc = self.cfg["retrieval"]
        k = rc["top_k_candidates"]
        quota = min(rc.get("quality_candidates", 0), k)
        seen = {self.item_row[int(v)] for v in exclude if str(v).isdigit() and int(v) in self.item_row}
        if pool is None:
            tower = self.index.search(user_vec, k + len(seen))[0][0]
            by_quality = self.quality_order
        else:
            pool = np.asarray(pool)
            tower = pool[np.argsort(-(self.embeddings[pool] @ user_vec), kind="stable")]
            by_quality = pool[np.argsort(-self.quality[pool], kind="stable")]

        picked: dict[int, None] = {}  # insertion-ordered set
        tower = [int(i) for i in tower if i not in seen]
        for source, limit in ((tower, k - quota), (by_quality, k), (tower, k)):
            for i in source:
                if len(picked) >= limit:
                    break
                if int(i) not in seen:
                    picked.setdefault(int(i))
        return np.fromiter(picked, dtype=np.int64)

    @torch.no_grad()
    def score(self, user_id, user_vec: np.ndarray, item_idx: np.ndarray) -> np.ndarray:
        idx, n = torch.from_numpy(item_idx), len(item_idx)
        features = ranking_features(
            torch.from_numpy(user_vec).expand(n, -1),
            self.item_vec[idx],
            self.user_dense[self._user_row(user_id)].expand(n, -1),
            self.item_dense[idx],
        )
        return combine_score(self.ranker(features), self.weights).numpy()

    def recommend(
        self, user_id, session_item_ids=(), n: int = 30, user_vec=None, rng: np.random.Generator | None = None
    ) -> list[tuple[str, float]]:
        if user_vec is None:
            user_vec = self.embed_user(user_id, session_item_ids)
        candidates = self.candidates(user_vec, exclude=session_item_ids)
        explore_cfg = self.cfg["exploration"]
        cold = self.impressions[candidates] < explore_cfg["cold_start_max_impressions"]
        scores = self.score(user_id, user_vec, candidates) + explore_cfg["cold_start_boost"] * cold
        picked = explore(candidates, scores, n, explore_cfg["epsilon"], rng or np.random.default_rng())
        return [(str(self.video_ids[candidates[p]]), float(scores[p])) for p in picked]
