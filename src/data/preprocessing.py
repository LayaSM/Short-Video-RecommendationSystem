"""
Preprocessing for KuaiRec: loading, hashing-trick ID encoding, sessionization,
and multi-task label construction from raw interaction rows.
"""
from __future__ import annotations

import hashlib
import pathlib

import numpy as np
import pandas as pd

from src.config import ROOT

COLUMNS = ["user_id", "video_id", "video_duration", "timestamp", "date", "watch_ratio"]


def hash_id(raw_id: int | str, num_buckets: int) -> int:
    """Hashing-trick embedding index for a high-cardinality raw ID.

    Avoids maintaining a growing vocab table for millions of user/video IDs,
    accepting a small, tunable collision rate in exchange for a fixed-size
    embedding table. Returns a value in [1, num_buckets): bucket 0 is reserved
    for padding / unknown.
    """
    digest = hashlib.md5(str(raw_id).encode()).hexdigest()
    return 1 + int(digest, 16) % (num_buckets - 1)


def build_labels(watch_ratio: np.ndarray) -> dict[str, np.ndarray]:
    """Multi-task labels, all derived from watch_ratio (watch time / length)."""
    wr = np.asarray(watch_ratio, dtype=np.float32)
    return {
        "watch_completion": np.clip(wr, 0.0, 1.0),
        "rewatch": (wr > 1.0).astype(np.float32),       # looped at least once
        "high_rewatch": (wr > 2.0).astype(np.float32),  # looped multiple times
        "skip": (wr < 0.3).astype(np.float32),          # bailed early
    }


def build_sessions(interactions: pd.DataFrame, session_gap_seconds: int = 1800) -> pd.DataFrame:
    """Sorts by user and time and splits each user's history into sessions.

    A new session starts whenever the gap between consecutive interactions
    exceeds `session_gap_seconds`. Every row is kept; the dataset limits how
    much history it looks back on.
    """
    df = interactions.sort_values(["user_id", "timestamp"], kind="stable").reset_index(drop=True)
    new_user = df["user_id"].ne(df["user_id"].shift())
    starts = new_user | (df["timestamp"].diff() > session_gap_seconds)
    df["session_id"] = starts.cumsum()
    df["position_in_session"] = df.groupby("session_id").cumcount()
    return df


def encode_ids(df: pd.DataFrame, num_buckets: int) -> pd.DataFrame:
    df = df.copy()
    for raw, hashed in (("user_id", "user_hash"), ("video_id", "item_hash")):
        mapping = {x: hash_id(x, num_buckets) for x in df[raw].unique()}
        df[hashed] = df[raw].map(mapping).astype(np.int64)
    return df


def load_matrix(cfg: dict, name: str) -> pd.DataFrame:
    """name: 'big_matrix' (training log) or 'small_matrix' (dense test set)."""
    base = pathlib.Path(cfg["data"]["kuairec_dir"])
    base = base if base.is_absolute() else ROOT / base
    # The official zip nests the CSVs, e.g. "KuaiRec 2.0/data/big_matrix.csv".
    for pattern in (f"{name}.csv", f"data/{name}.csv", f"*/data/{name}.csv"):
        hits = sorted(base.glob(pattern))
        if hits:
            return pd.read_csv(hits[0], usecols=COLUMNS)
    raise FileNotFoundError(f"{name}.csv not found under {base}. Run data/download_kuairec.py first.")


def load_interactions(cfg: dict) -> tuple[pd.DataFrame, np.ndarray]:
    """Returns sessionized big_matrix and a boolean mask of its training rows."""
    # KuaiRec logs ~970k rows twice. Left in, the "next" video is often just the
    # previous one again, which inflates session-based metrics.
    raw = load_matrix(cfg, "big_matrix").drop_duplicates(["user_id", "video_id", "timestamp"])
    df = build_sessions(raw, cfg["data"]["session_gap_seconds"])
    df = encode_ids(df, cfg["embeddings"]["hash_buckets"])
    return df, (df["date"] < cfg["data"]["holdout_start_date"]).to_numpy()
