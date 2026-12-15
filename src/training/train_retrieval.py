"""
Trains the two-tower retrieval model with in-batch negatives, then embeds the
whole catalog for the FAISS index.

Usage: python -m src.training.train_retrieval
"""
from __future__ import annotations

import time

import numpy as np
import torch

from src.config import artifacts_dir, get_device, load_config
from src.data.dataset import InteractionDataset
from src.data.features import build_item_table, build_user_table
from src.data.preprocessing import load_interactions
from src.models.two_tower import TwoTowerModel, in_batch_negative_loss


def train(df, train_mask: np.ndarray, cfg: dict, device: torch.device) -> TwoTowerModel:
    rc = cfg["retrieval"]
    positives = train_mask & (df["watch_ratio"] >= rc["positive_watch_ratio"]).to_numpy()
    dataset = InteractionDataset(df, cfg["data"]["session_window"], mask=positives)
    loader = dataset.loader(rc["batch_size"])

    counts = np.bincount(dataset.item_hash[dataset.rows], minlength=cfg["embeddings"]["hash_buckets"])
    log_q = torch.from_numpy(np.log(np.maximum(counts, 1) / len(dataset))).float().to(device)

    model = TwoTowerModel(cfg["embeddings"]["hash_buckets"], cfg["embeddings"]["dim"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=rc["lr"])

    model.train()
    for epoch in range(rc["epochs"]):
        start, total = time.time(), torch.zeros((), device=device)
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            # Hide some users so the tower also learns to serve unknown ones (bucket 0).
            known = torch.rand(len(batch["user_hash"]), device=device) >= rc["unknown_user_rate"]
            batch["user_hash"] = batch["user_hash"] * known

            optimizer.zero_grad()
            loss = in_batch_negative_loss(
                model(batch), batch["item_hash"], log_q[batch["item_hash"]], rc["temperature"]
            )
            loss.backward()
            optimizer.step()
            total += loss.detach()
        print(
            f"[retrieval] epoch {epoch + 1}/{rc['epochs']}  loss={total.item() / len(loader):.4f}"
            f"  ({time.time() - start:.0f}s)",
            flush=True,
        )
    return model.eval()


def main() -> None:
    cfg, device = load_config(), get_device()
    torch.manual_seed(0)
    out = artifacts_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)

    df, train_mask = load_interactions(cfg)
    print(f"{train_mask.sum():,} training rows, {(~train_mask).sum():,} held out; device={device}", flush=True)
    model = train(df, train_mask, cfg, device)

    items = build_item_table(df, train_mask)
    with torch.no_grad():
        items["embedding"] = model.encode_item(torch.from_numpy(items["item_hash"]).to(device)).cpu().numpy()
    torch.save(model.state_dict(), out / "two_tower.pt")
    np.savez(out / "items.npz", **items)
    np.savez(out / "users.npz", **build_user_table(df, train_mask))
    print(f"Saved two-tower model and {len(items['video_id']):,} item embeddings to {out}")


if __name__ == "__main__":
    main()
