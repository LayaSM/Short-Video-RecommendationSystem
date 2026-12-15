import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.data.preprocessing import build_sessions, encode_ids


@pytest.fixture
def cfg():
    cfg = load_config()
    cfg["embeddings"] = {"hash_buckets": 512, "dim": 8}
    cfg["retrieval"].update(batch_size=64, epochs=1, top_k_candidates=20, quality_candidates=5)
    cfg["ranking"].update(batch_size=64, epochs=1, hidden_dims=[16, 8], num_experts=2)
    return cfg


@pytest.fixture
def interactions(cfg):
    rng = np.random.default_rng(0)
    n = 600
    df = pd.DataFrame(
        {
            "user_id": rng.integers(0, 10, n),
            "video_id": rng.integers(0, 40, n),
            "video_duration": 10_000,
            "timestamp": np.sort(rng.integers(0, 200_000, n)).astype(float),
            "watch_ratio": rng.exponential(1.0, n),
        }
    )
    return encode_ids(build_sessions(df), cfg["embeddings"]["hash_buckets"])
