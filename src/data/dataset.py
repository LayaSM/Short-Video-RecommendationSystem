"""
PyTorch Dataset over preprocessed KuaiRec interactions, yielding
(user_hash, item_hash, session_item_hashes, labels) tuples.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.data.preprocessing import build_labels


class InteractionDataset(Dataset):
    def __init__(self, df: pd.DataFrame, session_window: int = 20):
        """
        df must already have `user_hash`, `item_hash`, `session_id`,
        `position_in_session` columns (see preprocessing.py).
        """
        self.df = df.reset_index(drop=True)
        self.session_window = session_window
        # Pre-group session history so __getitem__ stays O(1)-ish.
        self._session_history = (
            df.sort_values("position_in_session")
            .groupby("session_id")["item_hash"]
            .apply(list)
            .to_dict()
        )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        labels = build_labels(row)

        history = self._session_history.get(row["session_id"], [])
        history = history[: row["position_in_session"]]  # only prior items, no leakage
        history = history[-self.session_window :]
        padded = np.zeros(self.session_window, dtype=np.int64)
        if history:
            padded[-len(history) :] = history

        return {
            "user_hash": torch.tensor(row["user_hash"], dtype=torch.long),
            "item_hash": torch.tensor(row["item_hash"], dtype=torch.long),
            "session_history": torch.tensor(padded, dtype=torch.long),
            "session_len": torch.tensor(min(len(history), self.session_window), dtype=torch.long),
            "watch_completion": torch.tensor(labels.watch_completion, dtype=torch.float32),
            "rewatch": torch.tensor(labels.rewatch, dtype=torch.float32),
            "high_rewatch": torch.tensor(labels.high_rewatch, dtype=torch.float32),
            "skip": torch.tensor(labels.skip, dtype=torch.float32),
        }
