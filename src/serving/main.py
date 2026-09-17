"""
FastAPI ranking service: retrieval (FAISS) -> ranking (MMoE) -> exploration
re-ranking, with Redis-cached embeddings and a p95 latency budget tracked
per request.

Run with: uvicorn src.serving.main:app --reload
"""
from __future__ import annotations

import random
import time

import numpy as np
import torch
import yaml
from fastapi import FastAPI

from src.data.preprocessing import hash_id
from src.eval.metrics import ndcg_at_k  # noqa: F401  (used by future eval endpoints)
from src.models.ranking_mmoe import MMoERankingModel, combine_score
from src.models.two_tower import TwoTowerModel
from src.retrieval.faiss_index import ItemIndex
from src.serving.cache import EmbeddingCache
from src.serving.schemas import RankedItem, RecommendRequest, RecommendResponse

app = FastAPI(title="ForYou Ranking Service")

with open("configs/config.yaml") as f:
    CONFIG = yaml.safe_load(f)

# --- Model / index / cache loading -----------------------------------------
# These are placeholders: swap in real checkpoints once training is done.
# Kept as module-level globals (rather than re-loading per-request) since
# model load time is exactly the kind of thing that blows a p95 latency
# budget if done wrong.
_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_two_tower = TwoTowerModel(num_buckets=CONFIG["embeddings"]["hash_buckets"]).to(_device).eval()
_ranking_model = MMoERankingModel(in_dim=CONFIG["embeddings"]["dim"]).to(_device).eval()
_item_index: ItemIndex | None = None  # built offline, loaded here once available
_cache = EmbeddingCache(CONFIG["serving"]["redis_url"], CONFIG["serving"]["embedding_cache_ttl_s"])


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "device": str(_device)}


@app.post("/recommend", response_model=RecommendResponse)
def recommend(req: RecommendRequest) -> RecommendResponse:
    start = time.perf_counter()

    num_buckets = CONFIG["embeddings"]["hash_buckets"]
    window = CONFIG["data"]["session_window"]

    user_hash = torch.tensor([hash_id(req.user_id, num_buckets)], device=_device)
    session_hashes = [hash_id(i, num_buckets) for i in req.session_item_ids[-window:]]
    padded = np.zeros(window, dtype=np.int64)
    if session_hashes:
        padded[-len(session_hashes) :] = session_hashes
    session_tensor = torch.tensor(padded, device=_device).unsqueeze(0)
    session_len = torch.tensor([len(session_hashes)], device=_device)

    with torch.no_grad():
        user_vec = _two_tower.encode_user(user_hash, session_tensor, session_len)

    # --- Stage 1: retrieval -------------------------------------------------
    if _item_index is not None:
        candidate_ids, _ = _item_index.search(
            user_vec.cpu().numpy()[0], top_k=CONFIG["retrieval"]["top_k_candidates"]
        )
        candidate_ids = list(candidate_ids)
    else:
        # Index not built yet — placeholder so the endpoint is exercisable
        # end-to-end before training/indexing is done.
        candidate_ids = [f"placeholder_{i}" for i in range(CONFIG["retrieval"]["top_k_candidates"])]

    # --- Stage 2: ranking -----------------------------------------------------
    # TODO: replace with real per-candidate feature vectors once the item
    # feature pipeline exists; using random features so the endpoint runs.
    features = torch.randn(len(candidate_ids), CONFIG["embeddings"]["dim"], device=_device)
    with torch.no_grad():
        predictions = _ranking_model(features)
        scores = combine_score(
            predictions, {t: c["weight"] for t, c in CONFIG["ranking"]["tasks"].items()}
        )
    scored = list(zip(candidate_ids, scores.cpu().tolist()))
    scored.sort(key=lambda pair: pair[1], reverse=True)

    # --- Stage 3: exploration re-ranking --------------------------------------
    epsilon = CONFIG["exploration"]["epsilon"]
    top_n = scored[: req.n]
    if random.random() < epsilon and len(scored) > req.n:
        swap_idx = random.randrange(req.n, len(scored))
        top_n[-1] = scored[swap_idx]

    latency_ms = (time.perf_counter() - start) * 1000
    return RecommendResponse(
        user_id=req.user_id,
        items=[RankedItem(video_id=vid, score=score) for vid, score in top_n],
        latency_ms=latency_ms,
    )
