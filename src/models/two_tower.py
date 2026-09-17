"""
Two-tower retrieval model: separate user and item encoders that project into
a shared embedding space, trained with in-batch negative sampling (each
other example's item in the batch serves as a negative for this user).

At serving time the item tower is pre-computed for the whole catalog and
indexed in FAISS (see src/retrieval/faiss_index.py); only the user tower
runs online, which is what makes retrieval fast enough to run before the
much more expensive ranking stage.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.session_encoder import SessionEncoder


class Tower(nn.Module):
    def __init__(self, in_dim: int, hidden_dims: list[int], out_dim: int):
        super().__init__()
        dims = [in_dim] + hidden_dims
        layers: list[nn.Module] = []
        for d_in, d_out in zip(dims, dims[1:]):
            layers += [nn.Linear(d_in, d_out), nn.ReLU(), nn.Dropout(0.1)]
        layers.append(nn.Linear(dims[-1], out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)  # unit-norm so dot product == cosine sim


class TwoTowerModel(nn.Module):
    def __init__(self, num_buckets: int, embed_dim: int = 64, tower_out_dim: int = 64):
        super().__init__()
        self.user_embedding = nn.Embedding(num_buckets, embed_dim, padding_idx=0)
        self.item_embedding = nn.Embedding(num_buckets, embed_dim, padding_idx=0)
        self.session_encoder = SessionEncoder(num_buckets, embed_dim)

        self.user_tower = Tower(embed_dim + self.session_encoder.hidden_dim, [128], tower_out_dim)
        self.item_tower = Tower(embed_dim, [128], tower_out_dim)

    def encode_user(
        self, user_hash: torch.Tensor, session_history: torch.Tensor, session_len: torch.Tensor
    ) -> torch.Tensor:
        long_term = self.user_embedding(user_hash)
        short_term = self.session_encoder(session_history, session_len)
        return self.user_tower(torch.cat([long_term, short_term], dim=-1))

    def encode_item(self, item_hash: torch.Tensor) -> torch.Tensor:
        return self.item_tower(self.item_embedding(item_hash))

    def forward(self, batch: dict) -> torch.Tensor:
        """Returns the (batch, batch) similarity matrix for in-batch-negative training."""
        user_vec = self.encode_user(batch["user_hash"], batch["session_history"], batch["session_len"])
        item_vec = self.encode_item(batch["item_hash"])
        return user_vec @ item_vec.T  # row i, col j = sim(user_i, item_j)


def in_batch_negative_loss(similarity_matrix: torch.Tensor) -> torch.Tensor:
    """Cross-entropy over each row, treating the diagonal (matching pair) as
    the positive class and every other item in the batch as a negative."""
    targets = torch.arange(similarity_matrix.size(0), device=similarity_matrix.device)
    return F.cross_entropy(similarity_matrix, targets)
