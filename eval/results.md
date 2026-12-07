# Eval results

Every retrieval/generation change is measured here before it is kept. Runners append
automatically: `eval.run_retrieval`, `eval.run_answers`, `eval.replay_cache`.

### Short questions — 2026-12-02 22:05 baseline
n=21, model openai/gpt-oss-20b, TOP_K=5, MIN_CONTEXT_SCORE=0.55, LLM errors=0

| answerable | absent | off-topic | avg tokens/question |
|---|---|---|---|
| 8/15 | 3/3 | 3/3 | 692 |

### Short questions — 2026-12-02 22:11 k=8, cutoff 0.35, new prompt
n=21, model openai/gpt-oss-20b, TOP_K=8, MIN_CONTEXT_SCORE=0.35, LLM errors=0

| answerable | absent | off-topic | avg tokens/question |
|---|---|---|---|
| 14/15 | 3/3 | 3/3 | 1554 |

### Short questions — 2026-12-02 22:16 + document mentions, citation styles; stricter set of 27 — INVALID: PDFs were removed from the shared database during the run
n=27, model openai/gpt-oss-20b, TOP_K=8, MIN_CONTEXT_SCORE=0.35, LLM errors=0

| answerable | absent | off-topic | avg tokens/question |
|---|---|---|---|
| 13/20 | 4/4 | 3/3 | 846 |

### Short questions — 2026-12-02 22:30 title page always in context, 36 questions, isolated DB
n=36, model openai/gpt-oss-20b, TOP_K=8, MIN_CONTEXT_SCORE=0.35, LLM errors=0

| answerable | absent | off-topic | avg tokens/question |
|---|---|---|---|
| 26/27 | 6/6 | 3/3 | 1317 |

### Cache replay — 2026-12-07 17:35 threshold 0.95
n=36 questions (19 distinct meanings), model openai/gpt-oss-20b, semantic threshold 0.95, price $0.17/$0.36 per M tokens in/out

| | count | p50 latency | p95 latency |
|---|---|---|---|
| miss | 27 | 694 ms | 1028 ms |
| exact | 6 | 3 ms | 6 ms |
| semantic | 3 | 69 ms | 79 ms |

Hit rate 9/36 = 25% (depends on the replay file's repeats). False semantic hits: 0.
LLM calls 27 instead of 36; avg 1024 tokens and $0.000194 per call ($0.194 per 1,000 uncached questions). Cost $0.005249 vs $0.006999 without caches.
Nearest cached rewording of the SAME question: min sim 0.746, max 0.992. Nearest cached DIFFERENT question: max sim 0.866.

