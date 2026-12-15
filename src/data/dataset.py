"""
PyTorch Dataset over preprocessed KuaiRec interactions. Whole batches are
assembled with numpy indexing (via `__getitems__`), since looking rows up one
at a time in pandas is far too slow for 12.5M interactions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.data.preprocessing import build_labels


class InteractionDataset(Dataset):
    def __init__(self, df: pd.DataFrame, session_window: int = 20, mask: np.ndarray | None = None):
        """
        df: output of build_sessions() + encode_ids(), in that row order.
        mask: which rows to serve as examples. History is still drawn from all
            of df, so masked-out rows (e.g. skips) stay visible as context.
        """
        self.session_window = session_window
        self.user_hash = df["user_hash"].to_numpy(np.int64)
        self.item_hash = df["item_hash"].to_numpy(np.int64)
        self.position = df["position_in_session"].to_numpy(np.int64)
        self.labels = build_labels(df["watch_ratio"].to_numpy())
        self.rows = np.arange(len(df)) if mask is None else np.flatnonzero(mask)

    def __len__(self) -> int:
        return len(self.rows)

    def history(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Right-padded in-session items strictly before each row, oldest first."""
        length = np.minimum(self.position[rows], self.session_window)
        offsets = np.arange(self.session_window)
        idx = (rows - length)[:, None] + offsets
        valid = offsets < length[:, None]
        return np.where(valid, self.item_hash[np.where(valid, idx, 0)], 0), length

    def __getitems__(self, indices) -> dict[str, torch.Tensor]:
        rows = self.rows[np.asarray(indices)]
        hist, length = self.history(rows)
        batch = {
            "row": rows,
            "user_hash": self.user_hash[rows],
            "item_hash": self.item_hash[rows],
            "session_history": hist,
            "session_len": length,
            **{k: v[rows] for k, v in self.labels.items()},
        }
        return {k: torch.from_numpy(v) for k, v in batch.items()}

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {k: v[0] for k, v in self.__getitems__([idx]).items()}

    def loader(self, batch_size: int, shuffle: bool = True) -> DataLoader:
        return DataLoader(self, batch_size=batch_size, shuffle=shuffle, collate_fn=lambda b: b)
