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
                                                              │   like, share, skip)   │ ─────────────┐
                                                              └───────────────────────┘               │
                                                                                                        ▼
                                                                                        ┌───────────────────────────┐
                                                                                        │  Exploration re-ranking   │
                                                                                        │  (epsilon-greedy /        │
                                                                                        │   diversity injection)    │
                                                                                        └───────────────────────────┘
```

1. **Retrieval** (`src/models/two_tower.py`, `src/retrieval/faiss_index.py`) —
   user and item encoders trained with in-batch negative sampling; item
   embeddings indexed in FAISS for sub-linear top-K candidate generation
   instead of scoring the full catalog.
2. **Ranking** (`src/models/ranking_mmoe.py`) — Mixture-of-Experts multi-task
   head predicting watch-completion rate, like, share, and skip
   simultaneously from shared representations, combined into one ranking
   score with tunable task weights (see `configs/config.yaml`).
3. **Session encoder** (`src/models/session_encoder.py`) — GRU over the last
   N in-session interactions, feeding a short-term intent vector into both
   towers so the ranking reacts within a session, not just from a static
   long-term profile.
4. **Serving** (`src/serving/main.py`) — FastAPI service with Redis-cached
   user/item embeddings and batched inference, targeting a concrete p95
   latency budget.
5. **Eval** (`src/eval/metrics.py`, `src/eval/replay_eval.py`) — NDCG@k,
   recall@k, diversity/coverage, and a replay-based offline stand-in for
   A/B testing.

## Dataset

[KuaiRec](https://kuairec.com/) — real short-video interaction data from
Kuaishou with a fully-observed watch-ratio matrix, likes, comments, and
follow signals. Watch-ratio (time watched / video length) is used as the
primary implicit-feedback signal instead of an explicit star rating, which
is closer to what a short-video feed actually optimizes for.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python data/download_kuairec.py
docker compose up -d redis
```

## Build order (suggested)

1. `src/data/preprocessing.py` — load KuaiRec, build sessions, hash IDs
2. `src/models/two_tower.py` + `src/training/train_retrieval.py` — get
   retrieval working and sanity-check recall@k
3. `src/retrieval/faiss_index.py` — wire up ANN candidate generation
4. `src/models/ranking_mmoe.py` + `src/training/train_ranking.py` — multi-task
   ranking on top of retrieved candidates
5. `src/eval/metrics.py` + `src/eval/replay_eval.py` — establish a baseline
   before adding session modeling or exploration, so you can measure lift
6. `src/models/session_encoder.py` — stretch goal
7. `src/serving/main.py` + `src/serving/cache.py` — stretch goal, latency
   benchmarking

## Status

Scaffold stage — module interfaces and skeleton implementations are in
place; training loops and the serving layer need to be filled in against
real KuaiRec data.
