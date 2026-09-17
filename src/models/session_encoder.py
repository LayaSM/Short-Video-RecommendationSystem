"""
GRU-based encoder over a user's recent in-session interactions, producing a
short-term intent vector that gets concatenated onto the long-term user
embedding in the two-tower model. This is what lets ranking react to what
someone is doing *right now* in a session rather than only their static
profile.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class SessionEncoder(nn.Module):
    def __init__(self, num_buckets: int, embed_dim: int = 64, hidden_dim: int = 64):
        super().__init__()
        self.item_embedding = nn.Embedding(num_buckets, embed_dim, padding_idx=0)
        self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True)
        self.hidden_dim = hidden_dim

    def forward(self, session_history: torch.Tensor, session_len: torch.Tensor) -> torch.Tensor:
        """
        session_history: (batch, window) item-hash IDs, left-padded with 0
        session_len:      (batch,) number of real (non-pad) items per row
        returns:           (batch, hidden_dim) short-term intent vector
        """
        embedded = self.item_embedding(session_history)  # (batch, window, embed_dim)

        # Pack so the GRU ignores padding rather than treating it as signal.
        lengths_clamped = session_len.clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths_clamped, batch_first=True, enforce_sorted=False
        )
        _, h_n = self.gru(packed)  # h_n: (1, batch, hidden_dim)

        intent = h_n.squeeze(0)
        # Zero out sessions with no real history (cold session / first interaction).
        has_history = (session_len > 0).float().unsqueeze(-1)
        return intent * has_history
