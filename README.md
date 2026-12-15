# ForYou — Multi-Stage Short-Video Recommendation Engine

A candidate-generation → ranking → re-ranking recommendation pipeline built on
real short-video interaction data (KuaiRec), designed to mirror the core
problems in production short-video recommenders: multi-task engagement
prediction, high-cardinality sparse embeddings, session-level intent shifts,
and low-latency serving.

## Architecture

```
                     ┌─────────────────────────┐
  user_id, session   │   Two-Tower Retrieval    │   top-K candidates (~500)
  ─────────────────▶ │  (user tower / item      │ ─────────────────────────┐
                      │   tower + FAISS ANN)     │                          │
                      └─────────────────────────┘                          ▼
                                                              ┌───────────────────────┐
                                                              │  MMoE Ranking Model    │
                                                              │  (watch-completion,    │  top-N ranked
                                                              │   rewatch, skip)       │ ─────────────┐
                                                              └───────────────────────┘               │
                                                                                                        ▼
                                                                                        ┌───────────────────────────┐
                                                                                        │  Exploration re-ranking   │
                                                                                        │  (epsilon-greedy +        │
                                                                                        │   cold-start boost)       │
                                                                                        └───────────────────────────┘
```

1. **Retrieval** (`src/models/two_tower.py`, `src/retrieval/faiss_index.py`) —
   user and item towers trained with in-batch negatives (temperature-scaled,
   with popularity (logQ) correction and same-video masking). Item vectors
   are precomputed and searched by inner product. Of the 500 candidates, 475
   come from the towers and 25 are the best-watched videos overall; see
   "What the numbers say" for why.
2. **Ranking** (`src/models/ranking_mmoe.py`) — Multi-gate Mixture-of-Experts
   predicting watch completion, rewatch (>1× length), high rewatch (>2×) and
   skip (<0.3×), all derived from watch_ratio. Inputs: both tower vectors,
   their product, and smoothed per-user / per-item engagement statistics.
   The task scores are combined with the weights in `configs/config.yaml`.
3. **Session encoder** (`src/models/session_encoder.py`) — GRU over the last
   20 videos of the current session (a new session starts after 30 minutes
   idle), giving the user tower a short-term intent vector.
4. **Exploration** (`src/pipeline.py`) — each of the top-N slots goes to a
   random lower-ranked candidate with probability ε, and videos with few
   training impressions get a score boost.
5. **Serving** (`src/serving/main.py`) — FastAPI service running the same
   `Recommender` class as offline evaluation, with session-aware user vectors
   cached in Redis. Redis is optional: if it is down, requests still succeed.
6. **Eval** (`src/eval/evaluate.py`) — retrieval recall@k and ranking
   NDCG / precision / coverage / diversity, against baselines.

## Dataset

[KuaiRec](https://kuairec.com/) — real short-video interaction data from
Kuaishou. Watch ratio (time watched / video length) is the feedback signal;
KuaiRec has no like or share labels per interaction.

- **Training:** `big_matrix` (7,176 users × 10,728 videos) before 2020-08-30,
  after dropping ~968k rows that KuaiRec logs twice.
- **Retrieval test:** `big_matrix` from 2020-08-30 on: the 7 held-out days.
- **Ranking test:** `small_matrix`, where 1,411 users each watched nearly all
  of the same 3,327 videos, so every ranked video has a known outcome. It
  shares no user-video pairs with `big_matrix`. Its users are split in half
  by a hash of their ID: settings were chosen on the validation half (703
  users), and the results below are from the test half (708 users).

## Setup and running

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python data/download_kuairec.py --zip-path <path-to-KuaiRec.zip>   # or symlink an unzipped copy to data/KuaiRec

python -m src.training.train_retrieval   # ~2.5 min on an M-series Mac (MPS)
python -m src.training.train_ranking     # ~1 min
python -m src.eval.evaluate              # test half; --split val while tuning. Writes artifacts/metrics_<split>.json
pytest

uvicorn src.serving.main:app --port 8000
curl -s localhost:8000/recommend -H 'content-type: application/json' \
  -d '{"user_id": "14", "session_item_ids": ["148", "183"], "n": 10}'
python -m src.serving.benchmark --url http://localhost:8000
```

With Docker, after training on the host (the image mounts `artifacts/`):
`docker compose up --build`.

Training writes to `artifacts/`, which is git-ignored. Set `DEVICE=cpu` (or
`cuda`) to override the automatic device choice.

## Results

Single run, seed 0, default config. Settings were chosen on the validation half only.

**Retrieval**: recall@k of the next video a user watched at least 70% of, on
the held-out days, ranked against the full 10,728-video catalog (48,725
requests; targets already in the current session are excluded, as the
service never re-recommends them).

| Model | recall@50 | recall@100 | recall@500 |
|---|---|---|---|
| Popularity (training impressions) | 0.004 | 0.010 | 0.054 |
| Two-tower, no session history | 0.006 | 0.015 | 0.075 |
| **Two-tower + session GRU** | **0.043** | **0.088** | **0.344** |

27% of held-out targets are videos never seen in training, which no model
here can retrieve; on the rest, the full model reaches recall@500 = 0.47.

**Ranking**: top 10 for each test-half `small_matrix` user out of the 3,327
videos. Relevance for NDCG is watch ratio capped at 2; a "hit" for precision
is a video watched past its full length.

| Policy | NDCG@10 | precision@10 | catalog coverage | diversity |
|---|---|---|---|---|
| Random | 0.424 | 0.339 | 88.5% | 0.71 |
| Popularity | 0.328 | 0.294 | 0.3% | 0.73 |
| Item mean watch ratio | 0.888 | 0.915 | 0.4% | 0.71 |
| Retrieval only | 0.363 | 0.195 | 2.2% | 0.62 |
| MMoE ranker over every video | 0.893 | 0.916 | 0.5% | 0.78 |
| Served path, tower candidates only (before) | 0.760 | 0.817 | 1.6% | 0.69 |
| **Served path, tower + 25 best-watched (now)** | **0.893** | **0.916** | 0.5% | 0.78 |

**Serving**: 1,000 sequential requests against a local uvicorn on an
M-series Mac, Redis off: p50 2.8 ms, p95 3.1 ms, p99 3.4 ms (target p95: 150 ms).

### What the numbers say

- **Session context is the strongest signal for retrieval:** it multiplies
  recall@500 about 4.6×. Part of this may reflect how Kuaishou's own feed
  chained videos within a session, not only user intent.
- **Retrieval and ranking wanted different things.** The towers learn which
  video the feed showed next; the ranker optimizes watch ratio. Taking only
  the towers' top 500 left out the videos the ranker rates highest, costing
  0.13 NDCG. Reserving 25 slots for the best-watched videos closes that gap
  completely without changing what the towers retrieve. On validation, 10
  slots already closed it; 25 kept the same NDCG and raised diversity from
  0.69 to 0.78.
- **Retraining the towers on watch quality was the worse fix.** Feeding each
  video's watch statistics to the item tower (and dropping the logQ
  correction) gained only 0.003 NDCG on validation once the 25 slots were in
  place, but cut held-out recall@500 from 0.344 to 0.288. That option stays
  in the config (`retrieval.item_features`, `retrieval.logq_correction`).
- **The ranker barely beats one number per video.** Watch ratio on KuaiRec is
  dominated by the video itself (short videos loop), so "average watch ratio
  per video" is already a strong ranker. The MMoE edges past it and is more
  diverse, but shows everyone nearly the same ~15 videos (0.5% coverage).
  Exploration (ε-greedy, cold-start boost) runs in serving but is left out of
  these offline numbers.
- **Note on popularity:** the most-shown videos in training are poor on the
  test set. Exposure counts reflect the logging feed, not preference.

### Next steps

- Make the ranker personal: give it its own user and video ID embeddings,
  and track per-user metrics rather than only aggregate NDCG.
- Calibrate exploration (ε, cold-start boost) against coverage targets.

## Notes

- **FAISS on macOS:** the macOS `faiss-cpu` and `torch` wheels each bundle
  `libomp`, and a process loading both aborts on its first search. The index
  therefore uses an exact numpy search on macOS and FAISS elsewhere
  (`retrieval.index_backend` in the config). Both return the same results.
- **Hashing:** user and video IDs are hashed into 262,144 buckets. Bucket 0 is
  reserved for padding and unknown users; 5% of training rows mask the user,
  so the model also serves brand-new users.
