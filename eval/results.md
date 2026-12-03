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

