"""Fixtures: real Postgres (separate rag_test database) + real Redis (db 15).
Start them with `docker compose up -d db redis`. Pure-logic tests don't touch them."""
import dataclasses
import os
from urllib.parse import urlparse, urlunparse

import psycopg
import pytest
import redis

from app.config import Settings
from app.embeddings import HashingEmbedder
from app.llm import FakeLLM
from app.migrate import migrate
from app.services import build_services

ADMIN_URL = os.environ.get("TEST_ADMIN_DATABASE_URL", "postgresql://rag:rag@localhost:5433/rag")
TEST_REDIS_URL = os.environ.get("TEST_REDIS_URL", "redis://localhost:6379/15")


def _test_db_url() -> str:
    u = urlparse(ADMIN_URL)
    return urlunparse(u._replace(path="/rag_test"))


@pytest.fixture(scope="session")
def test_db_url() -> str:
    with psycopg.connect(ADMIN_URL, autocommit=True) as conn:
        if not conn.execute("SELECT 1 FROM pg_database WHERE datname = 'rag_test'").fetchone():
            conn.execute("CREATE DATABASE rag_test")
    url = _test_db_url()
    migrate(url)
    return url


@pytest.fixture(scope="session")
def pool(test_db_url):
    from app.db import make_pool
    p = make_pool(test_db_url, max_size=4)
    yield p
    p.close()


@pytest.fixture
def clean_db(pool):
    with pool.connection() as conn:
        conn.execute("TRUNCATE documents, chunks, semantic_cache, request_log RESTART IDENTITY CASCADE")
    return pool


@pytest.fixture
def redis_client():
    r = redis.Redis.from_url(TEST_REDIS_URL)
    r.flushdb()
    yield r
    r.flushdb()


@pytest.fixture
def embedder():
    return HashingEmbedder()


@pytest.fixture
def settings(test_db_url):
    return dataclasses.replace(
        Settings(), database_url=test_db_url, redis_url=TEST_REDIS_URL,
        chunk_size_words=30, chunk_overlap_words=5, top_k=3, min_context_score=0.2,
        rate_limit_per_min=1000, use_reranker=False,
    )


@pytest.fixture
def make_services(clean_db, redis_client, embedder, settings):
    def _make(llm=None, **overrides):
        s = dataclasses.replace(settings, **overrides)
        return build_services(s, pool=clean_db, redis_client=redis_client, embedder=embedder, llm=llm or FakeLLM())
    return _make


def make_pdf(pages: list[str], title: str | None = None) -> bytes:
    """Build a minimal valid PDF with one text line per page (Helvetica)."""
    def esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    objs: list[bytes] = []
    n_pages = len(pages)
    page_ids = [4 + 2 * i for i in range(n_pages)]
    info_id = 4 + 2 * n_pages
    objs.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objs.append(f"<< /Type /Pages /Kids [{' '.join(f'{p} 0 R' for p in page_ids)}] /Count {n_pages} >>".encode())
    objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for i, text in enumerate(pages):
        content = f"BT /F1 10 Tf 40 750 Td ({esc(text)}) Tj ET".encode()
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents {page_ids[i] + 1} 0 R >>".encode())
        objs.append(b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream")
    objs.append(f"<< /Title ({esc(title or '')}) >>".encode())

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R /Info {info_id} 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)
