"""FastAPI app: POST /ask (Server-Sent Events), GET /health, GET /stats, GET / (chat UI),
GET/POST/DELETE /documents (PDF list, upload, remove)."""
import asyncio
import hashlib
import json
import logging
import time
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Iterator
from urllib.parse import unquote

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.cache.exact import bump_index_version
from app.config import Settings
from app.generation.answer import Event, Outcome, answer_stream
from app.ingest.pipeline import BadPdfError, delete_document, ingest_pdf
from app.migrate import migrate
from app.services import Services, build_services

log = logging.getLogger("api")
STATIC = Path(__file__).parent / "static"


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    doc_id: str | None = Field(default=None, min_length=1, max_length=300)  # None = all PDFs


def sse(event: Event) -> str:
    return f"event: {event.type}\ndata: {json.dumps(event.data)}\n\n"


def client_ip(request: Request, trust_proxy: bool) -> str:
    if trust_proxy and (fwd := request.headers.get("x-forwarded-for")):
        return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def anon_id(ip: str, salt: str) -> str:
    """One-way, salted. Used only for rate limiting and a unique-user COUNT; never stored
    next to question text."""
    return hashlib.sha256(f"{salt}:{ip}".encode()).hexdigest()[:16]


def log_request(svc: Services, question: str, out: Outcome) -> None:
    try:
        with svc.pool.connection() as conn:
            conn.execute(
                "INSERT INTO request_log (question, cache, outcome, latency_ms, prompt_tokens, completion_tokens, cost_usd) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s)",
                (question, out.cache, out.outcome, out.latency_ms, out.usage.prompt_tokens, out.usage.completion_tokens, out.usage.cost_usd),
            )
    except Exception:
        log.exception("failed to write request_log")  # logging must never break an answer
    log.info(json.dumps({"event": "ask", "cache": out.cache, "outcome": out.outcome, "latency_ms": out.latency_ms,
                         "prompt_tokens": out.usage.prompt_tokens, "completion_tokens": out.usage.completion_tokens,
                         "cost_usd": out.usage.cost_usd}))


def create_app(services: Services | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if services is None:
            s = Settings()
            migrate(s.database_url)
            app.state.svc = build_services(s)
            app.state.svc.embedder.embed_query("warm up")  # load model before first user waits on it
        else:
            app.state.svc = services
        yield
        if services is None:
            app.state.svc.pool.close()

    app = FastAPI(title="PDF Docs Assistant", lifespan=lifespan)

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/health")
    def health(request: Request):
        svc: Services = request.app.state.svc
        checks = {}
        try:
            with svc.pool.connection() as conn:
                conn.execute("SELECT 1")
            checks["postgres"] = "ok"
        except Exception as e:
            checks["postgres"] = f"error: {type(e).__name__}"
        try:
            svc.redis.ping()
            checks["redis"] = "ok"
        except Exception as e:
            checks["redis"] = f"error: {type(e).__name__}"
        ok = all(v == "ok" for v in checks.values())
        return JSONResponse({"status": "ok" if ok else "degraded", **checks}, status_code=200 if ok else 503)

    @app.post("/ask")
    def ask(body: AskRequest, request: Request):
        svc: Services = request.app.state.svc
        question = body.question.strip()
        if len(question) < 3:
            raise HTTPException(422, "question too short")
        uid = anon_id(client_ip(request, svc.settings.trust_proxy), svc.settings.usage_salt)
        decision = svc.rate_limiter.allow(uid)
        if not decision.allowed:
            raise HTTPException(429, "Too many questions, slow down.", headers={"Retry-After": str(decision.retry_after_s)})
        if body.doc_id:
            with svc.pool.connection() as conn:
                if not conn.execute("SELECT 1 FROM documents WHERE doc_id = %s", (body.doc_id,)).fetchone():
                    raise HTTPException(404, "That PDF is no longer loaded.")
        day_key = f"rag:users:{date.today().isoformat()}"
        try:
            svc.redis.pfadd(day_key, uid)  # HyperLogLog: approximate distinct count, ~12 KB max
            svc.redis.expire(day_key, 90 * 86400)
        except Exception:
            log.exception("usage counter failed")

        def gen() -> Iterator[str]:
            out = Outcome()
            try:
                for ev in answer_stream(svc, question, out, doc_id=body.doc_id):
                    yield sse(ev)
            except Exception:
                log.exception("ask failed")
                out.outcome = "error"
                yield sse(Event("error", {"message": "Something went wrong. Please try again."}))
            finally:
                log_request(svc, question, out)

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no",
                                          "X-RateLimit-Remaining": str(decision.remaining)})

    upload_lock = asyncio.Lock()  # one ingest at a time: embedding is CPU and memory heavy

    def uploads_enabled(request: Request) -> None:
        if not request.app.state.svc.settings.enable_uploads:
            raise HTTPException(403, "Adding and removing PDFs is turned off on this server.")

    @app.get("/documents")
    def list_documents(request: Request):
        svc: Services = request.app.state.svc
        with svc.pool.connection() as conn:
            rows = conn.execute("SELECT doc_id, title, num_pages FROM documents ORDER BY ingested_at DESC, doc_id").fetchall()
        return {"uploads_enabled": svc.settings.enable_uploads, "max_upload_mb": svc.settings.max_upload_mb,
                "documents": [{"doc_id": r[0], "title": r[1], "pages": r[2]} for r in rows]}

    @app.post("/documents", dependencies=[Depends(uploads_enabled)])
    async def upload_document(request: Request):
        """Body = the raw PDF bytes, file name in X-Filename (URL-encoded). Raw body instead of a
        multipart form: no extra package, and a page on another site can't send it without CORS."""
        svc: Services = request.app.state.svc
        s = svc.settings
        if request.headers.get("content-type", "").split(";")[0].strip() != "application/pdf":
            raise HTTPException(415, "Only PDF files can be uploaded.")
        uid = anon_id(client_ip(request, s.trust_proxy), s.usage_salt)
        decision = await run_in_threadpool(svc.rate_limiter.allow, f"upload:{uid}")
        if not decision.allowed:
            raise HTTPException(429, "Too many uploads, please wait a minute.", headers={"Retry-After": str(decision.retry_after_s)})
        limit, data = s.max_upload_mb * 1024 * 1024, bytearray()
        async for part in request.stream():  # count real bytes; Content-Length can lie
            data += part
            if len(data) > limit:
                raise HTTPException(413, f"This file is larger than {s.max_upload_mb} MB.")
        # Keep only the last path component. The file itself is never written to disk.
        filename = unquote(request.headers.get("x-filename", "")).replace("\\", "/").split("/")[-1].replace("\x00", "")[:200]
        async with upload_lock:
            try:
                res = await run_in_threadpool(ingest_pdf, svc.pool, svc.embedder, filename or "document.pdf", bytes(data),
                                              s.chunk_size_words, s.chunk_overlap_words, s.max_upload_pages)
            except BadPdfError as e:
                raise HTTPException(422, str(e)) from e
        if res.status == "empty":
            raise HTTPException(422, "No selectable text found. This looks like a scanned PDF, which isn't supported.")
        if res.status != "unchanged":
            await run_in_threadpool(bump_index_version, svc.redis)
        return {"doc_id": res.doc_id, "status": res.status, "chunks": res.chunks}

    @app.delete("/documents/{doc_id}", dependencies=[Depends(uploads_enabled)])
    def remove_document(doc_id: str, request: Request):
        svc: Services = request.app.state.svc
        if not delete_document(svc.pool, doc_id):
            raise HTTPException(404, "That PDF is not loaded.")
        bump_index_version(svc.redis)
        return {"deleted": doc_id}

    @app.get("/stats")
    def stats(request: Request):
        svc: Services = request.app.state.svc
        with svc.pool.connection() as conn:
            row = conn.execute(
                """
                SELECT count(*),
                       count(*) FILTER (WHERE outcome = 'answered'),
                       count(*) FILTER (WHERE outcome = 'idk'),
                       count(*) FILTER (WHERE cache <> 'miss'),
                       coalesce(sum(cost_usd), 0),
                       coalesce(percentile_cont(0.5) WITHIN GROUP (ORDER BY latency_ms), 0),
                       coalesce(percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms), 0)
                FROM request_log
                """
            ).fetchone()
            docs = conn.execute("SELECT count(*), (SELECT count(*) FROM chunks) FROM documents").fetchone()
        keys = list(svc.redis.scan_iter("rag:users:*"))
        total, answered, idk, cache_hits, cost, p50, p95 = row
        return {
            "requests": total, "answered": answered, "idk": idk,
            "cache_hit_rate": round(cache_hits / total, 3) if total else 0.0,
            "total_cost_usd": round(float(cost), 6),
            "latency_ms_p50": int(p50), "latency_ms_p95": int(p95),
            "unique_users_all_time_approx": svc.redis.pfcount(*keys) if keys else 0,
            "documents": docs[0], "chunks": docs[1],
        }

    return app


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
app = create_app()
