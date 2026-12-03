"""Upload, list and remove PDFs through the API."""
import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from app.ingest.pipeline import ingest_document
from app.llm import FakeLLM
from app.ratelimit import FixedWindowRateLimiter
from app.retrieval.search import retrieve
from app.retrieval.vector import vector_search
from tests.conftest import make_pdf
from tests.test_api import ask, parse_sse

HOSTEL = make_pdf(["Hostel curfew is 10 pm for all residents."])


def upload(client, data=HOSTEL, name="hostel_rules.pdf", ctype="application/pdf"):
    return client.post("/documents", content=data, headers={"Content-Type": ctype, "X-Filename": name})


@pytest.fixture
def client_for(make_services):
    def _make(llm=None, **kw):
        svc = make_services(llm=llm, **{"enable_uploads": True, **kw})
        return svc, TestClient(create_app(svc))
    return _make


def titles(client):
    return [d["title"] for d in client.get("/documents").json()["documents"]]


def test_upload_ask_remove(client_for):
    _, client = client_for(llm=FakeLLM("10 pm [1]."))
    q = "hostel curfew for residents"
    with client:
        assert ask(client, q)[1][-1][1]["outcome"] == "idk"  # cached "I don't know"
        r = upload(client)
        assert r.status_code == 200 and r.json() == {"doc_id": "hostel-rules", "status": "inserted", "chunks": 1}
        assert titles(client) == ["Hostel Rules"]
        done = ask(client, q)[1][-1][1]  # upload must invalidate the cached IDK
        assert done["answer"] == "10 pm [Hostel Rules, p. 1]."
        assert upload(client).json()["status"] == "unchanged"

        assert client.delete("/documents/hostel-rules").status_code == 200
        assert titles(client) == []
        done = ask(client, q)[1][-1][1]  # and so must removal: neither cache may still answer
        assert done["outcome"] == "idk" and done["cache"] == "miss"
        assert client.delete("/documents/hostel-rules").status_code == 404


def test_rejects_unusable_files(client_for):
    _, client = client_for(max_upload_pages=2)
    with client:
        assert upload(client, ctype="text/plain").status_code == 415
        assert "not a PDF" in upload(client, b"hello").json()["detail"]
        assert "could not be read" in upload(client, b"%PDF-1.4 garbage").json()["detail"]
        assert "scanned" in upload(client, make_pdf([""])).json()["detail"]
        assert "limit is 2" in upload(client, make_pdf(["a", "b", "c"])).json()["detail"]
        assert titles(client) == []


def test_size_limit(client_for):
    _, client = client_for(max_upload_mb=1)
    with client:
        assert upload(client, b"%PDF-" + b"x" * 1024 * 1024).status_code == 413


def test_disabled_uploads(client_for):
    _, client = client_for(enable_uploads=False)
    with client:
        assert upload(client).status_code == 403
        assert client.delete("/documents/x").status_code == 403
        assert client.get("/documents").json()["uploads_enabled"] is False


def test_upload_rate_limit(client_for):
    svc, client = client_for()
    svc.rate_limiter = FixedWindowRateLimiter(svc.redis, limit=1, window_s=3600)
    with client:
        assert [upload(client).status_code for _ in range(2)] == [200, 429]


def test_filename_is_reduced_to_its_last_part_and_non_ascii_names_do_not_collide(client_for):
    _, client = client_for()
    with client:
        assert upload(client, name="..%2F..%5Cetc%2Fhostel_rules.pdf").json()["doc_id"] == "hostel-rules"
        a = upload(client, make_pdf(["alpha"]), name="%E0%A4%A8%E0%A4%BF%E0%A4%AF%E0%A4%AE.pdf").json()["doc_id"]
        b = upload(client, make_pdf(["beta"]), name="%E0%A4%AB%E0%A5%80%E0%A4%B8.pdf").json()["doc_id"]
        assert a != b and len(titles(client)) == 3


def ask_doc(client, q, doc_id):
    r = client.post("/ask", json={"question": q, "doc_id": doc_id})
    return parse_sse(r.text)[-1][1] if r.status_code == 200 else r.status_code


def test_question_limited_to_one_pdf(client_for):
    _, client = client_for(llm=FakeLLM("See [1]."))
    with client:
        upload(client, make_pdf(["The fee deadline is 10 July."]), name="alpha.pdf")
        upload(client, make_pdf(["The fee deadline is 20 August."]), name="beta.pdf")
        for q in ("what is the fee deadline", "what is this pdf about?"):  # similarity search and overview route
            for doc in ("alpha", "beta"):  # the second must not get the first one's cached answer
                done = ask_doc(client, q, doc)
                assert (done["cache"], [s["doc_id"] for s in done["sources"]]) == ("miss", [doc])
            assert ask_doc(client, q, "alpha")["cache"] == "exact"
            assert ask_doc(client, q, None)["cache"] == "miss"  # "all PDFs" is its own scope
        done = ask_doc(client, "the fee deadline is what", "beta")  # reworded: semantic cache, same scope only
        assert (done["cache"], done["sources"][0]["doc_id"]) == ("semantic", "beta")
        assert ask_doc(client, "what is the fee deadline", "missing") == 404


def test_one_pdf_search_works_when_other_pdfs_have_many_closer_chunks(clean_db, embedder):
    """An index-then-filter search would return nothing here: 60 closer chunks fill its candidate list."""
    def ingest(doc_id, pages):
        ingest_document(clean_db, embedder, doc_id=doc_id, title=doc_id, source_path="x", sha256="x",
                        pages=pages, chunk_size=30, chunk_overlap=5)
    ingest("big", ["blockchain supply chain transparency"] * 60)
    ingest("small", ["blockchain notes about something else entirely"])
    q = "blockchain supply chain transparency"
    vec = embedder.embed_query(q)
    assert [h.doc_id for h in vector_search(clean_db, vec, 5, "small")] == ["small"]
    assert {h.doc_id for h in retrieve(clean_db, q, vec, k=5, doc_id="small").hits} == {"small"}
    assert {h.doc_id for h in retrieve(clean_db, q, vec, k=5).hits} == {"big"}
