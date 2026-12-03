import pytest

from app.ingest.pipeline import ingest_document
from app.retrieval.overview import is_overview_question, mentions_document, overview_chunks, spread


@pytest.mark.parametrize("q", [
    "what is pdf about?", "What is this PDF about?", "what's the document about", "Summarize the document",
    "can you summarise this paper please", "give me a summary", "What does this paper cover?",
    "what is the main topic of this paper?", "who are the authors?", "explain this pdf", "tell me about the report",
])
def test_detects_overview_questions(q):
    assert is_overview_question(q)


@pytest.mark.parametrize("q", [
    "What problem does this paper address?", "summarize the attendance rules", "what is the capital of France?",
    "best laptop to buy", "what is blockchain about", "explain smart contracts", "who wrote Hamlet?",
])
def test_ignores_specific_questions(q):
    assert not is_overview_question(q)


def test_mentions_document():
    assert mentions_document("tell me more abouth this pdf and name to whom it belong")
    assert mentions_document("Who signed the report?")
    assert not mentions_document("report format") and not mentions_document("team members")


def test_spread():
    assert spread(0, 8) == [] and spread(3, 8) == [0, 1, 2]
    s = spread(17, 8)
    assert len(set(s)) == 8 and s[0] == 0 and s[-1] == 16


def _ingest(pool, embedder, doc_id, n):
    ingest_document(pool, embedder, doc_id=doc_id, title=doc_id, source_path="x", sha256="x",
                    pages=[f"page {i} text" for i in range(1, n + 1)], chunk_size=30, chunk_overlap=5)


def test_overview_chunks_one_doc_is_spread_many_docs_is_first_of_each(clean_db, embedder):
    assert overview_chunks(clean_db) == []
    _ingest(clean_db, embedder, "a", 17)
    pages = [h.page for h in overview_chunks(clean_db, 8)]
    assert len(pages) == 8 and pages[0] == 1 and pages[-1] == 17
    _ingest(clean_db, embedder, "b", 3)
    assert [(h.doc_id, h.page) for h in overview_chunks(clean_db)] == [("a", 1), ("b", 1)]
