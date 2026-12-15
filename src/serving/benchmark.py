"""
Measures /recommend latency over HTTP against a running server.

Usage: python -m src.serving.benchmark --url http://localhost:8000 --requests 1000
"""
from __future__ import annotations

import argparse
import time

import httpx
import numpy as np

from src.config import artifacts_dir, load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--requests", type=int, default=1000)
    args = parser.parse_args()

    cfg = load_config()
    out = artifacts_dir(cfg)
    users, videos = np.load(out / "users.npz")["user_id"], np.load(out / "items.npz")["video_id"]
    rng = np.random.default_rng(0)
    times = []
    with httpx.Client(base_url=args.url, timeout=10) as client:
        for _ in range(args.requests):
            body = {
                "user_id": str(rng.choice(users)),
                "session_item_ids": [str(v) for v in rng.choice(videos, rng.integers(0, 21))],
            }
            start = time.perf_counter()
            client.post("/recommend", json=body).raise_for_status()
            times.append((time.perf_counter() - start) * 1000)

    p50, p95, p99 = np.percentile(times, [50, 95, 99])
    target = cfg["serving"]["target_p95_ms"]
    print(f"{args.requests} sequential requests: p50={p50:.1f}ms p95={p95:.1f}ms p99={p99:.1f}ms")
    print(f"p95 target {target}ms: {'met' if p95 <= target else 'MISSED'}")


if __name__ == "__main__":
    main()
