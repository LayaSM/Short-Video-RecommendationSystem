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
    def __init__(self, num_buckets: int, embed_dim: int = 64, tower_out_dim: int = 64, item_feature_dim: int = 0):
        """item_feature_dim: width of per-item side features (e.g. how well each
        video is usually watched) fed to the item tower beside its ID embedding."""
        super().__init__()
        self.user_embedding = nn.Embedding(num_buckets, embed_dim, padding_idx=0)
        self.item_embedding = nn.Embedding(num_buckets, embed_dim, padding_idx=0)
        self.session_encoder = SessionEncoder(num_buckets, embed_dim)

        self.user_tower = Tower(embed_dim + self.session_encoder.hidden_dim, [128], tower_out_dim)
        self.item_tower = Tower(embed_dim + item_feature_dim, [128], tower_out_dim)
        # Looked up by item hash; saved with the model so serving needs no extra file.
        self.register_buffer("item_features", torch.zeros(num_buckets, item_feature_dim))

    def set_item_features(self, item_hash: torch.Tensor, features: torch.Tensor) -> None:
        self.item_features[item_hash] = features.to(self.item_features)

    def encode_user(
        self, user_hash: torch.Tensor, session_history: torch.Tensor, session_len: torch.Tensor
    ) -> torch.Tensor:
        long_term = self.user_embedding(user_hash)
        short_term = self.session_encoder(session_history, session_len)
        return self.user_tower(torch.cat([long_term, short_term], dim=-1))

    def encode_item(self, item_hash: torch.Tensor) -> torch.Tensor:
        x = self.item_embedding(item_hash)
        if self.item_features.shape[1]:
            x = torch.cat([x, self.item_features[item_hash]], dim=-1)
        return self.item_tower(x)

    def forward(self, batch: dict) -> torch.Tensor:
        """Returns the (batch, batch) similarity matrix for in-batch-negative training."""
        user_vec = self.encode_user(batch["user_hash"], batch["session_history"], batch["session_len"])
        item_vec = self.encode_item(batch["item_hash"])
        return user_vec @ item_vec.T  # row i, col j = sim(user_i, item_j)


def save_two_tower(model: TwoTowerModel, path) -> None:
    torch.save({"item_feature_dim": model.item_features.shape[1], "state_dict": model.state_dict()}, path)


def load_two_tower(path, num_buckets: int, embed_dim: int) -> TwoTowerModel:
    saved = torch.load(path, map_location="cpu")
    model = TwoTowerModel(num_buckets, embed_dim, item_feature_dim=saved["item_feature_dim"])
    model.load_state_dict(saved["state_dict"])
    return model.eval()


def in_batch_negative_loss(
    similarity_matrix: torch.Tensor,
    item_hash: torch.Tensor | None = None,
    log_q: torch.Tensor | None = None,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Cross-entropy over each row, treating the diagonal (matching pair) as
    the positive class and every other item in the batch as a negative.

    temperature: cosine similarities only span [-1, 1], so without scaling the
        softmax stays almost flat and the model barely learns.
    log_q: log sampling probability of each item. Popular videos show up as
        negatives more often; subtracting this corrects for that bias.
    item_hash: masks other rows holding the same video, which are not negatives.
    """
    logits = similarity_matrix / temperature
    if log_q is not None:
        logits = logits - log_q.unsqueeze(0)
    if item_hash is not None:
        same = item_hash.unsqueeze(0) == item_hash.unsqueeze(1)
        same.fill_diagonal_(False)
        logits = logits.masked_fill(same, torch.finfo(logits.dtype).min)
    targets = torch.arange(logits.size(0), device=logits.device)
    return F.cross_entropy(logits, targets)
