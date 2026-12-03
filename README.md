# PDF Docs Assistant

Question answering over any set of text-based PDFs (reports, papers, notes, handbooks).
Answers stream back with `[document, page]` citations and say *"I don't know"*
when the documents don't cover the question. Built from scratch (no LangChain/LlamaIndex)
with measured retrieval quality and cost control.

> Numbers in this README are filled in from [`eval/results.md`](eval/results.md). TBD = not measured yet.

## Architecture

```mermaid
flowchart LR
    U[Browser chat UI] -- POST /ask --> API[FastAPI]
    API -- SSE tokens --> U
    API --> RL[Rate limiter<br/>Redis]
    API --> EC{Exact cache<br/>Redis}
    EC -- miss --> EMB[bge-small<br/>embed query once]
    EMB --> SC{Semantic cache<br/>pgvector}
    SC -- miss --> R[Hybrid retrieval]
    R --> V[Vector top-20<br/>pgvector HNSW]
    R --> K[Keyword top-20<br/>Postgres FTS]
    V & K --> F[RRF fusion]
    F --> RR[Cross-encoder rerank<br/>optional]
    RR --> T{confidence >= threshold?}
    T -- no --> IDK["I don't know" — no LLM call]
    T -- yes --> LLM[LLMClient<br/>OpenAI-compatible, timeout, cost log]
    LLM --> C[Citation resolver<br/>n → doc, page]
    subgraph Ingestion
      PDF[PDFs] --> P[pypdf pages] --> CH[chunk per page<br/>200 words / 40 overlap] --> E2[embed] --> PG[(Postgres + pgvector)]
    end
```

## Quick start

```powershell
docker compose up -d db redis
python -m venv .venv; .\.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cpu; .\.venv\Scripts\pip install -r requirements-dev.txt
copy .env.example .env          # set LLM_API_KEY (free tier: Groq, or any OpenAI-compatible API)
# put public PDFs in data/pdfs/
.\.venv\Scripts\python -m app.ingest
.\.venv\Scripts\uvicorn app.api:app --reload    # http://localhost:8000
```

If the model download fails with HTTP 401, a stale Hugging Face login is being sent: run
`huggingface-cli logout` or set `HF_HUB_DISABLE_IMPLICIT_TOKEN=1`.

The Docker Postgres is on host port **5433** (5432 is often taken by a native install).

Full stack in Docker: `docker compose --profile app up --build`.

Tests (real Postgres + Redis, fake embedder + fake LLM): `pytest`.

Add PDFs from the page with **Upload PDF** (needs `ENABLE_UPLOADS=true`; max 20 MB / 300 pages), or
put them in `data/pdfs/` and run `python -m app.ingest`. Uploading a file with the same name replaces
the old version. Use the
**Ask about** picker to question one PDF or all of them. Uploads are off by default because there is no login: on a public deployment anyone
could add or remove documents.

## Design decisions

| Decision | Why | Trade-off |
|---|---|---|
| Chunks never cross pages | every chunk has one page, so citations are always correct | sentence spanning a page break is cut |
| 200-word chunks, 40 overlap | well inside bge-small's 512-token window; overlap keeps boundary facts whole | TBD: tuned once on eval set |
| Postgres FTS instead of Elasticsearch | one database for vectors + keywords; fewer moving parts | no BM25 proper (ts_rank_cd), English stemming only |
| OR-ed tsquery | `plainto_tsquery` ANDs every word, which almost never matches a full question | more noisy matches; ranking handles it |
| RRF (k=60) | cosine and ts_rank scores aren't comparable; ranks are | ignores score magnitude |
| Low similarity cutoff (0.35) + LLM decides "I don't know" | short in-document questions and off-topic ones overlap in cosine (0.47-0.52), so no cutoff separates them | most off-topic questions now cost one LLM call |
| Model cites `[n]`, server maps to `[doc, page]` | numbers are hard to garble; invalid numbers are dropped | — |
| Exact cache key includes index version | re-ingest invalidates all answers with one `INCR` | stale keys linger until TTL |
| Semantic cache threshold 0.95, never caches IDK | false hits give a user someone else's answer | lower hit rate |
| `LLMClient` = plain httpx to OpenAI-compatible API | provider swap is a config change; no SDK | — |

## Results

### Retrieval (n = TBD questions, k = 5)
| config | recall@5 | MRR | p50 latency |
|---|---|---|---|
| vector | TBD | TBD | TBD |
| keyword | TBD | TBD | TBD |
| hybrid (RRF) | TBD | TBD | TBD |
| hybrid + reranker | TBD | TBD | TBD |

### Answers (LLM-as-judge, 15 checked by hand)
correctness TBD · faithfulness TBD · judge agreement with manual grading TBD

### Cache (replayed question set)
hit rate TBD · false semantic hits TBD · p50 latency hit/miss TBD · cost per query TBD

## Privacy & safety
- Only public documents. `request_log` stores question text with **no** user identifiers.
- Client IPs are salted-hashed and used only for rate limiting and an approximate
  unique-user count (Redis HyperLogLog), never stored next to questions.
- Document text is wrapped in `<document>` tags and treated as data; tag look-alikes are stripped.
- Every cache entry has a TTL; every LLM call has a timeout and a cost log line.

## Known failure modes
- Scanned PDFs (no text layer) are skipped: no OCR.
- Tables lose structure in pypdf extraction.
- Questions that need facts from several documents at once may miss one of them at k=5.
- The judge is the same model family as the generator (self-preference bias), hence the manual check.

## Layout
```
app/ingest/      pdf.py, chunking.py, pipeline.py, __main__.py (CLI)
app/retrieval/   vector.py, keyword.py, fusion.py, rerank.py, search.py
app/generation/  prompt.py, citations.py, answer.py
app/cache/       exact.py (Redis), semantic.py (pgvector)
app/llm.py       LLMClient interface + OpenAI-compatible + fake
app/api.py       FastAPI: /ask (SSE), /health, /stats, chat UI
eval/            metrics.py, run_retrieval.py, run_answers.py, replay_cache.py, results.md
```
