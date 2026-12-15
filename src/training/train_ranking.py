"""
Trains the MMoE multi-task ranker on top of the frozen two-tower embeddings.

Usage: python -m src.training.train_ranking   (after train_retrieval)
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch
import torch.nn as nn

from src.config import artifacts_dir, get_device, load_config
from src.data.dataset import InteractionDataset
from src.data.features import ranking_features
from src.data.preprocessing import load_interactions
from src.models.ranking_mmoe import MMoERankingModel
from src.models.two_tower import load_two_tower


def train(df, train_mask, two_tower, items, users, cfg: dict, device: torch.device) -> MMoERankingModel:
    rc = cfg["ranking"]
    dataset = InteractionDataset(df, cfg["data"]["session_window"], mask=train_mask)
    loader = dataset.loader(rc["batch_size"])

    # video_id and user_id are sorted in the artifact tables.
    item_idx = torch.from_numpy(np.searchsorted(items["video_id"], df["video_id"].to_numpy()))
    user_idx = torch.from_numpy(np.searchsorted(users["user_id"], df["user_id"].to_numpy()))
    item_vec = torch.from_numpy(items["embedding"]).to(device)
    item_dense = torch.from_numpy(items["dense"]).to(device)
    user_dense = torch.from_numpy(users["dense"]).to(device)

    in_dim = 3 * item_vec.shape[1] + user_dense.shape[1] + item_dense.shape[1]
    model = MMoERankingModel(in_dim, rc["num_experts"], rc["hidden_dims"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=rc["lr"])
    bce = nn.BCELoss()

    model.train()
    for epoch in range(rc["epochs"]):
        start, total = time.time(), torch.zeros((), device=device)
        for batch in loader:
            rows = batch.pop("row")
            i, u = item_idx[rows].to(device), user_idx[rows].to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.no_grad():
                user_vec = two_tower.encode_user(
                    batch["user_hash"], batch["session_history"], batch["session_len"]
                )
            predictions = model(ranking_features(user_vec, item_vec[i], user_dense[u], item_dense[i]))
            loss = sum(
                rc["tasks"][task]["weight"] * bce(predictions[task], batch[task])
                for task in MMoERankingModel.TASKS
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.detach()
        print(
            f"[ranking] epoch {epoch + 1}/{rc['epochs']}  loss={total.item() / len(loader):.4f}"
            f"  ({time.time() - start:.0f}s)",
            flush=True,
        )
    return model.eval()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None, help="defaults to configs/config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config) if args.config else load_config()
    device = get_device()
    torch.manual_seed(0)
    out = artifacts_dir(cfg)
    two_tower = load_two_tower(out / "two_tower.pt", cfg["embeddings"]["hash_buckets"], cfg["embeddings"]["dim"])
    two_tower.to(device)
    items, users = dict(np.load(out / "items.npz")), dict(np.load(out / "users.npz"))

    df, train_mask = load_interactions(cfg)
    model = train(df, train_mask, two_tower, items, users, cfg, device)
    torch.save({"in_dim": model.experts[0].net[0].in_features, "state_dict": model.state_dict()}, out / "ranking.pt")
    print(f"Saved ranking model to {out / 'ranking.pt'}")


if __name__ == "__main__":
    main()
