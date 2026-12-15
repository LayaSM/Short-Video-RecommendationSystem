"""Trains tiny models on synthetic data, then exercises the pipeline and API."""
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from src.data.features import build_item_table, build_user_table
from src.pipeline import Recommender, explore
from src.serving import main as serving
from src.serving.cache import EmbeddingCache
from src.training import train_ranking, train_retrieval


@pytest.fixture(params=[False, True], ids=["id_only", "item_features"])
def recommender(cfg, interactions, request):
    cfg["retrieval"]["item_features"] = request.param
    device, mask = torch.device("cpu"), np.ones(len(interactions), dtype=bool)
    items, users = build_item_table(interactions, mask), build_user_table(interactions, mask)
    two_tower = train_retrieval.train(interactions, mask, cfg, device, items)
    with torch.no_grad():
        items["embedding"] = two_tower.encode_item(torch.from_numpy(items["item_hash"])).numpy()
    ranker = train_ranking.train(interactions, mask, two_tower, items, users, cfg, device)
    return Recommender(cfg, two_tower, ranker, items, users)


def test_recommendations_are_unique_and_skip_the_current_session(recommender):
    session = ["1", "2", "3"]
    ids = [v for v, _ in recommender.recommend("4", session, n=10)]
    assert len(ids) == len(set(ids)) == 10
    assert not set(ids) & set(session)


def test_session_changes_the_user_embedding(recommender):
    assert not np.allclose(recommender.embed_user("4", ["1"]), recommender.embed_user("4", ["2"]))


def test_unknown_users_and_videos_still_get_recommendations(recommender):
    assert len(recommender.recommend("not-a-user", ["not-a-video", "999999"], n=5)) == 5


def test_explore():
    scores = np.arange(10.0)
    rng = np.random.default_rng(0)
    assert explore(np.arange(10), scores, 3, 0.0, rng).tolist() == [9, 8, 7]
    picked = explore(np.arange(10), scores, 3, 1.0, rng)
    assert len(set(picked)) == 3 and not set(picked) & {7, 8, 9}
    assert len(explore(np.arange(2), scores[:2], 5, 1.0, rng)) == 2


def test_api_without_redis(recommender, monkeypatch):
    monkeypatch.setattr(serving.Recommender, "load", lambda cfg: recommender)
    monkeypatch.setenv("REDIS_URL", "redis://localhost:1/0")
    monkeypatch.setattr(serving, "artifacts_dir", lambda cfg: _FakeDir())
    with TestClient(serving.app) as client:
        assert client.get("/health").json() == {"status": "ok", "model_loaded": True}
        body = client.post("/recommend", json={"user_id": "4", "n": 5}).json()
        assert len(body["items"]) == 5 and body["latency_ms"] > 0
        assert client.post("/recommend", json={"user_id": "4", "n": 0}).status_code == 422


def test_api_without_a_model_returns_503(monkeypatch):
    def missing(cfg):
        raise FileNotFoundError("no artifacts")

    monkeypatch.setattr(serving.Recommender, "load", missing)
    with TestClient(serving.app) as client:
        assert client.get("/health").json()["model_loaded"] is False
        assert client.post("/recommend", json={"user_id": "4"}).status_code == 503


def test_cache_round_trip_and_session_aware_keys():
    cache = EmbeddingCache("redis://localhost:1/0")
    store = {}
    cache.client = type("R", (), {"get": store.get, "set": lambda self, k, v, ex: store.update({k: v})})()
    key = cache.user_key("1", ["a"])
    assert key != cache.user_key("1", ["b"])
    cache.set(key, np.array([1.0, 2.0]))
    assert cache.get(key).tolist() == [1.0, 2.0]


class _FakeDir:
    """Stands in for the artifacts directory; only a file's mtime is read."""

    def __truediv__(self, name):
        import pathlib

        return pathlib.Path(__file__)


def test_candidates_reserve_slots_for_the_best_watched_videos(recommender):
    recommender.cfg["retrieval"].update(top_k_candidates=10, quality_candidates=3)
    vec = recommender.embed_user("4")
    picked = recommender.candidates(vec)
    assert len(picked) == len(set(picked)) == 10
    assert set(recommender.quality_order[:3]) <= set(picked)

    pool = np.arange(0, 30, 2)
    restricted = recommender.candidates(vec, pool=pool)
    assert len(restricted) == 10 and set(restricted) <= set(pool)

    best = recommender.video_ids[recommender.quality_order[0]]
    assert recommender.quality_order[0] not in recommender.candidates(vec, exclude=[str(best)])


def test_without_a_quota_candidates_are_the_towers_nearest(recommender):
    recommender.cfg["retrieval"].update(top_k_candidates=10, quality_candidates=0)
    vec = recommender.embed_user("4")
    assert recommender.candidates(vec).tolist() == recommender.index.search(vec, 10)[0][0].tolist()
