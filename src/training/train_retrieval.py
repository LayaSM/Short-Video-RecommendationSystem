"""
Training loop for the two-tower retrieval model with in-batch negatives.

Usage: python -m src.training.train_retrieval
"""
from __future__ import annotations

import yaml
import torch
from torch.utils.data import DataLoader

from src.data.dataset import InteractionDataset
from src.models.two_tower import TwoTowerModel, in_batch_negative_loss


def train(df, config_path: str = "configs/config.yaml"):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = InteractionDataset(df, session_window=cfg["data"]["session_window"])
    loader = DataLoader(dataset, batch_size=cfg["retrieval"]["batch_size"], shuffle=True)

    model = TwoTowerModel(num_buckets=cfg["embeddings"]["hash_buckets"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["retrieval"]["lr"])

    model.train()
    for epoch in range(cfg["retrieval"]["epochs"]):
        total_loss = 0.0
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            similarity = model(batch)
            loss = in_batch_negative_loss(similarity)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"[retrieval] epoch {epoch + 1}/{cfg['retrieval']['epochs']}  loss={total_loss / len(loader):.4f}")

    return model


if __name__ == "__main__":
    # TODO: load preprocessed KuaiRec dataframe here (see src/data/preprocessing.py)
    raise SystemExit(
        "Load a preprocessed interactions DataFrame and call train(df) — "
        "see src/data/preprocessing.py for build_sessions()/encode_ids()."
    )
