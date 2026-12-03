"""Ingest PDFs into Postgres. Idempotent: unchanged files (same sha256) are skipped;
changed files are replaced atomically (delete + insert in one transaction)."""
import hashlib
import io
import logging
from dataclasses import dataclass
from pathlib import Path

from psycopg_pool import ConnectionPool

from app.db import to_vector
from app.embeddings import Embedder
from app.ingest.chunking import chunk_pages, normalize
from app.ingest.pdf import read_pdf, slugify, title_from_filename

log = logging.getLogger(__name__)


class BadPdfError(ValueError):
    """The file can't be used; the message is safe to show to the user."""


@dataclass
class IngestResult:
    doc_id: str
    status: str  # inserted | updated | unchanged | empty | failed
    chunks: int = 0


def ingest_document(
    pool: ConnectionPool,
    embedder: Embedder,
    *,
    doc_id: str,
    title: str,
    source_path: str,
    sha256: str,
    pages: list[str],
    chunk_size: int,
    chunk_overlap: int,
) -> IngestResult:
    with pool.connection() as conn:
        row = conn.execute("SELECT sha256 FROM documents WHERE doc_id = %s", (doc_id,)).fetchone()
        if row and row[0] == sha256:
            return IngestResult(doc_id, "unchanged")

    chunks = chunk_pages(pages, chunk_size, chunk_overlap)
    if not chunks:
        log.warning("%s: no extractable text (scanned PDF?) — skipped", doc_id)
        return IngestResult(doc_id, "empty")
    # Embed OUTSIDE the transaction: it's slow and doesn't need a DB connection.
    vectors = embedder.embed_documents([c.text for c in chunks])

    with pool.connection() as conn, conn.transaction():
        conn.execute("DELETE FROM documents WHERE doc_id = %s", (doc_id,))  # cascades to chunks
        conn.execute(
            "INSERT INTO documents (doc_id, title, source_path, sha256, num_pages) VALUES (%s, %s, %s, %s, %s)",
            (doc_id, title, source_path, sha256, len(pages)),
        )
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (doc_id, doc_title, page, chunk_index, text, embedding) "
                "VALUES (%s, %s, %s, %s, %s, %s::vector)",
                [(doc_id, title, c.page, c.chunk_index, c.text, to_vector(v)) for c, v in zip(chunks, vectors)],
            )
        # Cached answers may cite the old version of this document.
        conn.execute("TRUNCATE semantic_cache")
    return IngestResult(doc_id, "updated" if row else "inserted", len(chunks))


def ingest_pdf(
    pool: ConnectionPool, embedder: Embedder, filename: str, data: bytes,
    chunk_size: int, chunk_overlap: int, max_pages: int | None = None,
) -> IngestResult:
    """Same file name = same document, so a new version replaces the old one."""
    if not data.startswith(b"%PDF-"):
        raise BadPdfError("This file is not a PDF.")
    try:
        meta_title, pages = read_pdf(io.BytesIO(data))
    except Exception as e:  # pypdf raises many types on damaged or password-protected files
        log.warning("%s: unreadable PDF: %s", filename, e)
        raise BadPdfError("This PDF could not be read. It may be damaged or password-protected.") from e
    if max_pages and len(pages) > max_pages:
        raise BadPdfError(f"This PDF has {len(pages)} pages; the limit is {max_pages}.")
    sha256 = hashlib.sha256(data).hexdigest()
    path = Path(filename)
    doc_id = slugify(path.stem)
    if doc_id == "doc":  # nothing ASCII in the name (e.g. Hindi): don't let such files replace each other
        doc_id = f"doc-{sha256[:8]}"
    return ingest_document(
        pool, embedder, doc_id=doc_id, title=normalize(meta_title or "") or title_from_filename(path),
        source_path=path.name, sha256=sha256, pages=pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap,
    )


def ingest_dir(pool: ConnectionPool, embedder: Embedder, folder: Path, chunk_size: int, chunk_overlap: int) -> list[IngestResult]:
    results = []
    for path in sorted(folder.glob("*.pdf")):
        try:
            res = ingest_pdf(pool, embedder, path.name, path.read_bytes(), chunk_size, chunk_overlap)
        except BadPdfError as e:  # one bad file must not stop the rest
            log.warning("%s: %s", path.name, e)
            res = IngestResult(slugify(path.stem), "failed")
        log.info("%s: %s (%d chunks)", res.doc_id, res.status, res.chunks)
        results.append(res)
    return results


def delete_document(pool: ConnectionPool, doc_id: str) -> bool:
    with pool.connection() as conn, conn.transaction():
        deleted = conn.execute("DELETE FROM documents WHERE doc_id = %s", (doc_id,)).rowcount  # cascades to chunks
        if deleted:
            conn.execute("TRUNCATE semantic_cache")  # cached answers may cite it
    return bool(deleted)
