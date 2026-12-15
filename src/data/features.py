"""
Per-user and per-item side features for the ranker, computed from training
interactions only, plus the function that assembles ranking inputs. Training,
evaluation and serving all build features through here so they cannot drift.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

SMOOTHING = 20.0  # pseudo-count pulling rarely seen users/items to the global mean


def _aggregate(df: pd.DataFrame, key: str) -> tuple[pd.DataFrame, np.ndarray]:
    wr = df["watch_ratio"]
    signals = pd.DataFrame(
        {key: df[key], "watch": wr.clip(0, 2), "rewatch": wr > 1.0, "skip": wr < 0.3}
    ).astype({"rewatch": np.float32, "skip": np.float32})
    prior = signals[["watch", "rewatch", "skip"]].mean()
    grouped = signals.groupby(key)
    count = grouped.size()
    stats = (grouped.sum() + SMOOTHING * prior).div(count + SMOOTHING, axis=0)
    stats["log_count"] = np.log1p(count) / 10
    default = np.append(prior.to_numpy(), 0.0).astype(np.float32)
    return stats.astype(np.float32), default


def build_item_table(df: pd.DataFrame, train_mask: np.ndarray) -> dict[str, np.ndarray]:
    """One row per video in the catalog; unseen-in-training videos get priors."""
    catalog = df.groupby("video_id").agg(item_hash=("item_hash", "first"), duration=("video_duration", "median"))
    train = df[train_mask]
    stats, default = _aggregate(train, "video_id")
    stats = stats.reindex(catalog.index).fillna(dict(zip(stats.columns, default)))
    log_duration = np.log1p(catalog["duration"].to_numpy() / 1000) / 5
    return {
        "video_id": np.array(catalog.index, dtype=np.int64),
        "item_hash": np.array(catalog["item_hash"], dtype=np.int64),
        "dense": np.column_stack([stats.to_numpy(), log_duration]).astype(np.float32),
        "impressions": train["video_id"].value_counts().reindex(catalog.index, fill_value=0).to_numpy(np.int64),
    }


def build_user_table(df: pd.DataFrame, train_mask: np.ndarray) -> dict[str, np.ndarray]:
    """One row per training user, plus a final fallback row for unknown users."""
    stats, default = _aggregate(df[train_mask], "user_id")
    return {
        "user_id": np.array(stats.index, dtype=np.int64),
        "dense": np.vstack([stats.to_numpy(), default]).astype(np.float32),
    }


def ranking_features(
    user_vec: torch.Tensor, item_vec: torch.Tensor, user_dense: torch.Tensor, item_dense: torch.Tensor
) -> torch.Tensor:
    """All inputs are (batch, dim). The product exposes per-dimension affinity."""
    return torch.cat([user_vec, item_vec, user_vec * item_vec, user_dense, item_dense], dim=-1)
