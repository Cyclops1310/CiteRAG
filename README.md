# CiteRAG

[![CI](https://github.com/Cyclops1310/CiteRAG/actions/workflows/ci.yml/badge.svg)](https://github.com/Cyclops1310/CiteRAG/actions/workflows/ci.yml)

Ask questions about your PDFs and get answers with **page citations**. CiteRAG answers only from
the loaded documents, streams the answer as it is written, and says *"I don't know"* when the
PDFs don't cover the question.

Built from scratch, without LangChain or LlamaIndex: hybrid search in PostgreSQL, two answer
caches, cost logging, and every change measured on a test set.

**Python · FastAPI · PostgreSQL 16 + pgvector · Redis · Docker · sentence-transformers**

## What it does

- **Upload PDFs** in the browser and choose whether to ask about one PDF or all of them.
- **Answers with sources:** every claim is cited as `[document, p. N]`.
- **Handles short, informal questions** such as "skills", "mail id" or "whom it belongs".
- **Says "I don't know"** instead of guessing when the documents don't have the answer.
- **Streams answers** word by word (Server-Sent Events).
- **Caches answers:** a repeated or reworded question is answered in milliseconds without an LLM call.
- **Rate limits** each user and logs latency, tokens and cost for every request.

## Results

All numbers come from [`eval/results.md`](eval/results.md), where every run is recorded.

### Answer quality (36 short, informal questions)

| Question type | Passed |
|---|---|
| Answerable from the PDF | 26 / 27 |
| Not in the PDF (must say so) | 6 / 6 |
| Off-topic (must refuse) | 3 / 3 |

On an earlier 21-question version of this set, the first version answered only 8 of 15 answerable
questions. Lowering the similarity cutoff, sending 8 passages instead of 5, always including the
document's first page, and rewriting the prompt raised that to 14 / 15. The set is small and was
used for tuning, so treat it as a regression check, not a benchmark.

### Caching and cost (36 replayed questions: repeats, rewordings and look-alikes)

| Answer comes from | Count | p50 latency | p95 latency |
|---|---|---|---|
| LLM (no cache hit) | 27 | 694 ms | 1,028 ms |
| Exact cache (Redis) | 6 | 3 ms | 6 ms |
| Semantic cache (pgvector) | 3 | 69 ms | 79 ms |

- **0 false semantic hits.** The most similar pair of *different* questions scored 0.866, below the 0.95 threshold.
- **About 1,000 tokens and $0.0002 per LLM call**, or about **$0.19 per 1,000 uncached questions**
  (`openai/gpt-oss-20b` on Groq at $0.17 / $0.36 per million input / output tokens).
- The hit rate (25%) depends on how many repeats the replay file contains, so it says nothing about real traffic.

### Retrieval (planned)

recall@5 and MRR for vector vs keyword vs hybrid vs hybrid + reranker need a 50-question set with a
gold page for each question. The runner is ready (`eval/run_retrieval.py`); the question set is not written yet.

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
    R --> V[Vector top-20<br/>pgvector]
    R --> K[Keyword top-20<br/>Postgres full-text]
    V & K --> F[RRF fusion]
    F --> RR[Cross-encoder rerank<br/>optional]
    RR --> T{best score >= 0.35?}
    T -- no --> IDK["I don't know" — no LLM call]
    T -- yes --> LLM[LLMClient<br/>OpenAI-compatible, timeout, cost log]
    LLM --> C[Citation resolver<br/>n → doc, page]
    subgraph Ingestion
      PDF[PDFs] --> P[pypdf pages] --> CH[chunks per page<br/>200 words / 40 overlap] --> E2[embed] --> PG[(Postgres + pgvector)]
    end
```

## Quick start (Windows PowerShell)

Needs Docker Desktop and Python 3.12+.

```powershell
docker compose up -d db redis
python -m venv .venv
.\.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\pip install -r requirements-dev.txt
copy .env.example .env    # then set LLM_API_KEY (Groq's free tier works, or any OpenAI-compatible API)
.\.venv\Scripts\python -m uvicorn app.api:app --port 8000
```

Open http://localhost:8000 and click **Upload PDF**, or put PDFs in `data/pdfs/` and run
`.\.venv\Scripts\python -m app.ingest`. Uploading a file with the same name replaces the old version.

- Docker Postgres is on host port **5433**, because 5432 is often taken by a local install.
- If the model download fails with HTTP 401, a stale Hugging Face login is being sent: set
  `HF_HUB_DISABLE_IMPLICIT_TOKEN=1` in `.env`.
- Full stack in Docker: `docker compose --profile app up --build`.
- Uploads are controlled by `ENABLE_UPLOADS`. There is no login, so keep it `false` on a public
  deployment, or anyone could add or remove documents.

### Tests and evals

```powershell
.\.venv\Scripts\python -m pytest            # 83 tests, real Postgres + Redis, fake embedder and LLM
.\.venv\Scripts\python -m eval.run_short    # answer check on the 36 short questions (real LLM)
.\.venv\Scripts\python -m eval.run_cache    # cache latency, cost and false hits (real LLM)
```

The evals use their own database (`rag_eval`) and Redis db 1, so they never touch the app's data.

## Design decisions

| Decision | Why | Trade-off |
|---|---|---|
| Chunks never cross pages | every chunk has one page, so citations are always correct | a sentence spanning a page break is cut |
| 200-word chunks, 40-word overlap | well inside bge-small's 512-token window; overlap keeps facts at a boundary whole | not yet tuned on a retrieval eval |
| Postgres full-text search, not Elasticsearch | one database for vectors and keywords; fewer moving parts | `ts_rank_cd` rather than true BM25; English stemming only |
| Keyword words OR-ed together | `plainto_tsquery` ANDs every word, which rarely matches a whole question | noisier matches; fusion handles it |
| Reciprocal Rank Fusion (k = 60) | cosine and full-text scores aren't comparable, but ranks are | ignores how far apart the scores are |
| Low similarity cutoff (0.35); the LLM decides "I don't know" | short in-document questions and off-topic ones overlap in cosine (about 0.47–0.52), so no cutoff separates them | most off-topic questions cost one LLM call |
| Document's first page always in context when one PDF is chosen | "whom it belongs" shares no words with the text that answers it | one passage of the 8 is used up |
| Model cites `[n]`, server maps it to `[doc, page]` | numbers are hard to garble; invalid numbers are dropped | — |
| Exact-cache key includes an index version | re-ingesting invalidates every cached answer with one `INCR` | stale keys linger until their TTL |
| Cache keys include model, prompt and retrieval settings | changing any of them never serves answers made the old way | the cache empties after each change |
| Semantic cache threshold 0.95; never caches "I don't know" | a false hit gives a user someone else's answer | rewordings at 0.75–0.92 still call the LLM |
| `LLMClient` is plain httpx to an OpenAI-compatible API | switching provider is a config change; no SDK | — |

## Privacy and safety

- The request log stores question text with **no** user identifiers.
- Client IPs are salted and hashed, used only for rate limiting and an approximate unique-user
  count (Redis HyperLogLog), and never stored next to questions.
- Document text is wrapped in `<document>` tags and treated as data, not instructions; tag look-alikes are stripped.
- Every cache entry has a TTL. Every LLM call has a timeout and a cost log line.

## Known limitations

- Scanned PDFs (no text layer) can't be read: there is no OCR.
- Tables lose their structure in pypdf extraction.
- Questions that need facts from several documents at once may miss one of them.
- The LLM can occasionally copy an exact value wrongly (seen once with an email address), so check
  important details on the cited page.
- No chat memory: each question is answered on its own.

## Layout

```
app/ingest/      pdf.py, chunking.py, pipeline.py, __main__.py (CLI)
app/retrieval/   vector.py, keyword.py, fusion.py, rerank.py, overview.py, search.py
app/generation/  prompt.py, citations.py, answer.py
app/cache/       exact.py (Redis), semantic.py (pgvector)
app/llm.py       LLMClient interface, OpenAI-compatible client, fake for tests
app/api.py       FastAPI: /ask (SSE), /documents, /health, /stats, chat UI
eval/            metrics.py, run_short.py, run_cache.py, run_retrieval.py, run_answers.py, results.md
```
