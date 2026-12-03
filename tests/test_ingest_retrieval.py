"""Ingestion + retrieval against real Postgres/pgvector."""
import hashlib

from app.ingest.pdf import read_pdf
from app.ingest.pipeline import ingest_dir, ingest_document
from app.retrieval.keyword import keyword_search
from app.retrieval.search import retrieve
from app.retrieval.vector import vector_search
from tests.conftest import make_pdf

REGS = [
    "Students must maintain a minimum attendance of 75 percent in every course to be eligible for the end semester examination.",
    "The SGPA is computed as the credit weighted average of grade points earned in a semester.",
    "Course 15B11CI111 Software Development Fundamentals carries four credits.",
]


def ingest(pool, embedder, pages=REGS, sha="a", doc_id="regs"):
    return ingest_document(pool, embedder, doc_id=doc_id, title="Academic Regulations", source_path="regs.pdf",
                           sha256=sha, pages=pages, chunk_size=30, chunk_overlap=5)


def test_ingest_stores_metadata(clean_db, embedder):
    res = ingest(clean_db, embedder)
    assert (res.status, res.chunks) == ("inserted", 3)
    with clean_db.connection() as conn:
        rows = conn.execute("SELECT doc_id, doc_title, page, chunk_index, text FROM chunks ORDER BY chunk_index").fetchall()
    assert [(r[0], r[1], r[2], r[3]) for r in rows] == [("regs", "Academic Regulations", p, p - 1) for p in (1, 2, 3)]
    assert rows[0][4].startswith("Students must")


def test_reingest_is_idempotent(clean_db, embedder):
    ingest(clean_db, embedder)
    assert ingest(clean_db, embedder).status == "unchanged"
    res = ingest(clean_db, embedder, pages=REGS[:1], sha="b")  # file changed: replaced, not appended
    assert (res.status, res.chunks) == ("updated", 1)
    with clean_db.connection() as conn:
        assert conn.execute("SELECT count(*) FROM chunks").fetchone()[0] == 1


def test_empty_pdf_is_skipped(clean_db, embedder):
    assert ingest(clean_db, embedder, pages=["", "  "]).status == "empty"


def test_pdf_roundtrip_and_ingest_dir(clean_db, embedder, tmp_path):
    data = make_pdf(["Hostel curfew is 10 pm.", "Library opens at 9 am."], title="Hostel Rules")
    (tmp_path / "hostel_rules.pdf").write_bytes(data)
    title, pages = read_pdf(tmp_path / "hostel_rules.pdf")
    assert title == "Hostel Rules" and "curfew" in pages[0] and "Library" in pages[1]
    res = ingest_dir(clean_db, embedder, tmp_path, 30, 5)
    assert res[0].doc_id == "hostel-rules" and res[0].chunks == 2
    assert ingest_dir(clean_db, embedder, tmp_path, 30, 5)[0].status == "unchanged"


def test_vector_search_ranks_relevant_chunk_first(clean_db, embedder):
    ingest(clean_db, embedder)
    hits = vector_search(clean_db, embedder.embed_query("minimum attendance percent for end semester examination"), 3)
    assert hits[0].page == 1
    assert hits[0].score > hits[1].score


def test_keyword_search_matches_exact_course_code_with_or_semantics(clean_db, embedder):
    ingest(clean_db, embedder)
    hits = keyword_search(clean_db, "how many credits is 15B11CI111 worth?", 3)
    assert hits[0].page == 3
    assert keyword_search(clean_db, "the and of", 3) == []  # only stop words -> empty query


def test_hybrid_retrieve_and_confidence(clean_db, embedder):
    ingest(clean_db, embedder)
    q = "SGPA grade points semester"
    r = retrieve(clean_db, q, embedder.embed_query(q), k=2, mode="hybrid")
    assert r.hits[0].page == 2 and len(r.hits) == 2
    assert 0 < r.confidence <= 1
    far = "quantum chromodynamics lattice"
    assert retrieve(clean_db, far, embedder.embed_query(far), k=2).confidence < r.confidence
