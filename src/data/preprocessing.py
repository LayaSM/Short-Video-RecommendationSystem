"""
Preprocessing for KuaiRec: hashing-trick ID encoding, session windowing,
and multi-task label construction from raw interaction rows.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd


def hash_id(raw_id: int | str, num_buckets: int) -> int:
    """Hashing-trick embedding index for a high-cardinality raw ID.

    Avoids maintaining a growing vocab table for millions of user/video IDs —
    mirrors how large-scale recommenders handle unbounded ID spaces
    (accepting a small, tunable collision rate in exchange for a fixed-size
    embedding table).
    """
    digest = hashlib.md5(str(raw_id).encode()).hexdigest()
    return int(digest, 16) % num_buckets


@dataclass
class InteractionLabels:
    watch_completion: float  # watch_ratio clipped to [0, 1]
    rewatch: int # watch_ratio > 1.0 — looped at least once
    high_rewatch: int # watch_ratio > 2.0 — looped multiple times
    skip: int  # watch_ratio < 0.3 — bailed early


def build_labels(row: pd.Series) -> InteractionLabels:
    watch_ratio = float(row.get("watch_ratio", 0.0))
    return InteractionLabels(
        watch_completion=min(watch_ratio, 1.0),
        rewatch=int(watch_ratio > 1.0),
        high_rewatch=int(watch_ratio > 2.0),
        skip=int(watch_ratio < 0.3),
    )


def build_sessions(
    interactions: pd.DataFrame,
    session_window: int = 20,
    session_gap_seconds: int = 1800,
) -> pd.DataFrame:
    """Groups a user's chronological interactions into sessions.

    A new session starts whenever the gap between consecutive interactions
    exceeds `session_gap_seconds`. Each row gets a `session_id` and its
    position within the trailing `session_window` interactions, which is what
    the session encoder consumes.
    """
    df = interactions.sort_values(["user_id", "timestamp"]).copy()
    gap = df.groupby("user_id")["timestamp"].diff().fillna(np.inf)
    df["session_id"] = (gap > session_gap_seconds).groupby(df["user_id"]).cumsum()
    df["session_id"] = df["user_id"].astype(str) + "_" + df["session_id"].astype(str)
    df["position_in_session"] = df.groupby("session_id").cumcount()
    df = df[df["position_in_session"] < session_window]
    return df


def encode_ids(df: pd.DataFrame, num_buckets: int) -> pd.DataFrame:
    df = df.copy()
    df["user_hash"] = df["user_id"].map(lambda x: hash_id(x, num_buckets))
    df["item_hash"] = df["video_id"].map(lambda x: hash_id(x, num_buckets))
    return df
