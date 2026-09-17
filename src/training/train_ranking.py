"""
Training loop for the MMoE multi-task ranking model.

Usage: python -m src.training.train_ranking
"""
from __future__ import annotations

import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.dataset import InteractionDataset
from src.models.ranking_mmoe import MMoERankingModel


def train(df, feature_fn, config_path: str = "configs/config.yaml"):
    """
    feature_fn: callable(batch) -> torch.Tensor of shape (batch, in_dim),
        e.g. concatenating user/item embeddings from a trained two-tower model.
    """
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = InteractionDataset(df, session_window=cfg["data"]["session_window"])
    loader = DataLoader(dataset, batch_size=cfg["retrieval"]["batch_size"], shuffle=True)

    model = MMoERankingModel(
        in_dim=cfg["embeddings"]["dim"],
        num_experts=cfg["ranking"]["num_experts"],
        expert_hidden_dims=cfg["ranking"]["hidden_dims"],
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["ranking"]["lr"])
    bce = nn.BCELoss()

    model.train()
    for epoch in range(cfg["ranking"]["epochs"]):
        total_loss = 0.0
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            features = feature_fn(batch)

            optimizer.zero_grad()
            predictions = model(features)
            loss = sum(
                cfg["ranking"]["tasks"][task]["weight"] * bce(predictions[task], batch[task])
                for task in MMoERankingModel.TASKS
            )
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"[ranking] epoch {epoch + 1}/{cfg['ranking']['epochs']}  loss={total_loss / len(loader):.4f}")

    return model


if __name__ == "__main__":
    raise SystemExit(
        "Load a preprocessed interactions DataFrame, define feature_fn using "
        "the trained two-tower model's embeddings, and call train(df, feature_fn)."
    )
