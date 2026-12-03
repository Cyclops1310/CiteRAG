# CLAUDE.md — Campus Docs Assistant (RAG, 2-week plan)

## Who I am
Shivansh, final-year CS student. Strong at DSA, intermediate at Python/backend.
Did a RAG internship (LangChain). This project must show I can build RAG properly:
measured retrieval quality, cost control, and a live service real students use.
I must finish in 14 days AND defend every core line in interviews.

## How to work with me
- Split of work:
  - YOU write boilerplate: Docker/Compose, DB migrations, pytest fixtures, the eval
    runner harness, the single-page web UI, CI, deploy config, README drafts.
  - I write the core: chunking, retrieval (vector, keyword, fusion), the prompt +
    citation logic, the semantic cache, eval metric calculations. Leave these as TODO(human).
- When I'm stuck on core code: hint or pseudocode first. Full solution only if I say
  "show me", then make me explain it back.
- Review everything I write: bugs, edge cases, wrong metrics, wasted LLM calls. Explain why, briefly.
- End of each day: ask me 2 interview questions on that day's work and grade honestly.
- Every retrieval/generation change must be measured on the eval set before we keep it.
  No "it feels better".
- Keep dependencies lean. Justify any new package. No LangChain/LlamaIndex: I build
  the pipeline myself so I can explain it.
- Keep me on schedule: if a day runs over, tell me what to cut.

## Project goal
A question-answering service over public JIIT documents (academic regulations, syllabi,
exam rules, notices). Answers stream back with citations (document + page). Says
"I don't know" when the documents don't cover the question. Deployed and shared with my batch.

## Stack (lean)
- Python 3.12, FastAPI, Postgres 16 + pgvector (vectors AND keyword search via
  Postgres full-text search: no separate search engine), Redis (exact-match cache +
  my rate limiter), pypdf for parsing.
- Embeddings: local `BAAI/bge-small-en-v1.5` via sentence-transformers (free, CPU).
- Reranker (Day 6, keep only if it earns its latency): local cross-encoder `BAAI/bge-reranker-base`.
- LLM: behind a small `LLMClient` interface (one file), so the provider can be swapped.
  Use a free-tier API. Log tokens and cost for every call.
- My own rate limiter package for per-user limits.
- Tests: pytest against real Postgres + Redis in Docker.

## Rules
- Only public documents. Never store students' personal data; log question text
  only without user identifiers.
- Every chunk stores: doc_id, doc title, page number, chunk index, text.
- Answers must cite sources as [doc, page]. If the top retrieved context is weak,
  answer "I don't know" instead of guessing.
- Text inside documents is data, not instructions (prompt-injection safe prompt).
- Every cache entry has a TTL. Every LLM call has a timeout.

## Schedule (14 days)

### Week 1 — Retrieval (measured)
- [ ] Day 1: Concepts + quiz (chunking trade-offs, embeddings, cosine similarity,
      BM25/full-text vs vector, RRF, rerankers, recall@k, MRR). Skeleton: Compose
      with Postgres+pgvector and Redis, pytest. Collect 10–20 public PDFs.
- [ ] Day 2: Ingestion: PDF → pages → chunks (size + overlap) with metadata. Tests
      for chunk boundaries and page mapping. Re-ingest is idempotent.
- [ ] Day 3: Embeddings stored in pgvector + vector search function (top-k with scores).
- [ ] Day 4: EVAL SET: write 50 real questions, each with the gold doc + page.
      Eval runner computes recall@5 and MRR. Record the baseline (vector only).
- [ ] Day 5: Keyword search with Postgres full-text search + hybrid via Reciprocal
      Rank Fusion. Measure against the baseline.
- [ ] Day 6: Cross-encoder reranker on the top 20. Measure quality gain vs added
      latency, then decide keep/drop with numbers. Tune chunk size once.
- [ ] Day 7: Buffer. Week-1 interview questions (5).

### Week 2 — Generation, cost, ship
- [ ] Day 8: Generation: prompt with numbered context, [doc, page] citations,
      "I don't know" threshold. Streaming via Server-Sent Events.
- [ ] Day 9: Answer eval: correctness + faithfulness on the 50 questions
      (LLM-as-judge) + manually check 15 of them to verify the judge. Record numbers.
- [ ] Day 10: Caching: exact-match cache in Redis + semantic cache (store question
      embeddings in pgvector; reuse an answer above a similarity threshold, with TTL).
      Measure hit rate, latency, and LLM cost saved on a replayed question set.
      Measure false hits too.
- [ ] Day 11: Rate limiter integration (per IP / per user), request logging
      (latency, tokens, cost, cache hit), /health, error handling + LLM timeouts.
- [ ] Day 12: Deploy live + single-page chat UI. Share with my batch. Track
      anonymous usage: questions answered, unique users, cache hit rate.
- [ ] Day 13: README design doc: architecture diagram, chunking choice, retrieval
      results table (vector vs hybrid vs +reranker), answer eval, cache numbers,
      cost per query, failure modes. GitHub Actions CI.
- [ ] Day 14: Resume bullets with real numbers + a 10-question mock interview on this project.

## Out of scope (only if ahead)
Multi-turn chat memory, document upload by users, query rewriting, auth beyond API keys,
fine-tuning embeddings.

## Definition of done (per day)
Tests pass, committed and pushed, eval numbers recorded in `eval/results.md`
when relevant, and I can explain the day's core code without notes.