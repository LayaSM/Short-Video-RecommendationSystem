"""
FastAPI service around the recommendation pipeline, with Redis-cached user
embeddings and per-request latency reporting.

Run with: uvicorn src.serving.main:app
"""
from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from src.config import artifacts_dir, load_config
from src.pipeline import Recommender
from src.serving.cache import EmbeddingCache
from src.serving.schemas import RankedItem, RecommendRequest, RecommendResponse

log = logging.getLogger("uvicorn.error")
CONFIG = load_config()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Models load once at startup: doing it per request would blow the latency budget.
    app.state.recommender = app.state.cache = None
    try:
        app.state.recommender = Recommender.load(CONFIG)
        version = str(int((artifacts_dir(CONFIG) / "two_tower.pt").stat().st_mtime))
        app.state.cache = EmbeddingCache(
            os.environ.get("REDIS_URL", CONFIG["serving"]["redis_url"]),
            CONFIG["serving"]["embedding_cache_ttl_s"],
            version,
        )
        app.state.recommender.recommend("warmup")
    except FileNotFoundError as e:
        log.warning("Serving without a model: %s", e)
    yield


app = FastAPI(title="ForYou Ranking Service", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": app.state.recommender is not None}


@app.post("/recommend", response_model=RecommendResponse)
def recommend(req: RecommendRequest) -> RecommendResponse:
    recommender, cache = app.state.recommender, app.state.cache
    if recommender is None:
        raise HTTPException(503, "No trained model found. Run the training steps in the README first.")

    start = time.perf_counter()
    key = cache.user_key(req.user_id, req.session_item_ids)
    user_vec = cache.get(key)
    if user_vec is None:
        user_vec = recommender.embed_user(req.user_id, req.session_item_ids)
        cache.set(key, user_vec)
    items = recommender.recommend(req.user_id, req.session_item_ids, req.n, user_vec)

    return RecommendResponse(
        user_id=req.user_id,
        items=[RankedItem(video_id=vid, score=score) for vid, score in items],
        latency_ms=(time.perf_counter() - start) * 1000,
    )
