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
        session_history: (batch, window) item-hash IDs, oldest first, RIGHT-padded with 0
        session_len:      (batch,) number of real (non-pad) items per row
        returns:           (batch, hidden_dim) short-term intent vector
        """
        outputs, _ = self.gru(self.item_embedding(session_history))  # (batch, window, hidden_dim)

        # Read the state at the last real item, so trailing padding has no effect.
        last = (session_len - 1).clamp(min=0).view(-1, 1, 1).expand(-1, 1, self.hidden_dim)
        intent = outputs.gather(1, last).squeeze(1)

        # Zero out sessions with no real history (cold session / first interaction).
        return intent * (session_len > 0).to(intent.dtype).unsqueeze(-1)
