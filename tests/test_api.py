"""End-to-end through FastAPI with real Postgres + Redis, fake embedder and fake LLM."""
import json

import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from app.config import IDK_ANSWER
from app.ingest.pipeline import ingest_document
from app.llm import FakeLLM, LLMError
from app.ratelimit import FixedWindowRateLimiter
from app.retrieval.overview import title_chunk

PAGES = ["Students must maintain a minimum attendance of 75 percent in every course.",
         "Mobile phones are not allowed in the examination hall."]


def parse_sse(text: str) -> list[tuple[str, dict]]:
    events = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.split("\n"))
        events.append((lines["event"], json.loads(lines["data"])))
    return events


@pytest.fixture
def setup(make_services):
    def _setup(llm=None, **overrides):
        svc = make_services(llm=llm, **overrides)
        ingest_document(svc.pool, svc.embedder, doc_id="regs", title="Academic Regulations", source_path="r.pdf",
                        sha256="x", pages=PAGES, chunk_size=30, chunk_overlap=5)
        return svc, TestClient(create_app(svc))
    return _setup


def ask(client, q):
    r = client.post("/ask", json={"question": q})
    return r, (parse_sse(r.text) if r.status_code == 200 else [])


def test_health(setup):
    _, client = setup()
    with client:
        r = client.get("/health")
    assert r.status_code == 200 and r.json()["postgres"] == "ok" and r.json()["redis"] == "ok"


def test_ask_streams_with_citations_then_exact_cache(setup):
    llm = FakeLLM("Attendance must be 75 percent [1].")
    svc, client = setup(llm=llm)
    with client:
        r, events = ask(client, "What is the minimum attendance percent?")
        assert r.headers["content-type"].startswith("text/event-stream")
        types = [e[0] for e in events]
        assert types[0] == "sources" and types[-1] == "done" and "token" in types
        done = events[-1][1]
        assert done["answer"] == "Attendance must be 75 percent [Academic Regulations, p. 1]."
        assert done["sources"][0]["page"] == 1 and done["cache"] == "miss"

        _, events2 = ask(client, "  what is the MINIMUM attendance percent ")
        assert events2[-1][1]["cache"] == "exact"
        assert llm.calls == 1  # second answer cost nothing

        stats = client.get("/stats").json()
        assert stats["requests"] == 2 and stats["cache_hit_rate"] == 0.5 and stats["unique_users_all_time_approx"] == 1


def test_semantic_cache_hit_on_reordered_question(setup):
    llm = FakeLLM("75 percent [1].")
    _, client = setup(llm=llm)
    with client:
        ask(client, "minimum attendance percent required")
        _, events = ask(client, "required attendance percent minimum")  # same words -> same hashed vector
    assert events[-1][1]["cache"] == "semantic" and llm.calls == 1


def test_low_confidence_says_idk_without_llm_call(setup):
    llm = FakeLLM()
    _, client = setup(llm=llm, min_context_score=0.99)
    with client:
        _, events = ask(client, "who won the cricket world cup")
    assert events[-1][1]["answer"] == IDK_ANSWER and events[-1][1]["outcome"] == "idk"
    assert llm.calls == 0


def test_model_idk_is_normalised_and_not_semantically_cached(setup):
    svc, client = setup(llm=FakeLLM(IDK_ANSWER))
    with client:
        _, events = ask(client, "attendance rules for phones")
    assert events[-1][1]["outcome"] == "idk" and events[-1][1]["sources"] == []
    with svc.pool.connection() as conn:
        assert conn.execute("SELECT count(*) FROM semantic_cache").fetchone()[0] == 0


def test_llm_failure_returns_error_event_and_is_logged(setup):
    class Broken:
        model = "broken"
        def stream(self, messages, max_tokens=None):
            raise LLMError("timeout")
            yield  # pragma: no cover

    svc, client = setup(llm=Broken())
    with client:
        _, events = ask(client, "minimum attendance percent")
    assert events[-1][0] == "error"
    with svc.pool.connection() as conn:
        assert conn.execute("SELECT outcome FROM request_log").fetchone()[0] == "error"


def test_request_log_has_no_user_identifiers(setup):
    svc, client = setup()
    with client:
        ask(client, "minimum attendance percent")
    with svc.pool.connection() as conn:
        cols = {r[0] for r in conn.execute(
            "SELECT column_name FROM information_schema.columns WHERE table_name = 'request_log'")}
    assert not cols & {"ip", "user_id", "client", "user_agent", "anon_id"}


def test_rate_limit_returns_429(setup):
    svc, client = setup()
    svc.rate_limiter = FixedWindowRateLimiter(svc.redis, limit=2, window_s=60)
    with client:
        codes = [ask(client, "minimum attendance percent")[0].status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_validation(setup):
    _, client = setup()
    with client:
        assert client.post("/ask", json={"question": "hi"}).status_code == 422
        assert client.post("/ask", json={"question": "x" * 501}).status_code == 422


def test_overview_question_is_answered_despite_low_similarity(setup):
    llm = FakeLLM("It covers attendance [1] and exam hall rules [2].")
    _, client = setup(llm=llm, min_context_score=0.99)  # similarity alone would refuse everything
    with client:
        _, events = ask(client, "what is pdf about?")
    done = events[-1][1]
    assert done["outcome"] == "answered" and llm.calls == 1
    assert [s["page"] for s in done["sources"]] == [1, 2]


def test_semantic_cache_is_not_shared_between_models(make_services, embedder):
    svc = make_services()
    vec = embedder.embed_query("minimum attendance")
    svc.semantic_cache.set("minimum attendance", vec, "fake answer", [])
    assert svc.semantic_cache.get(vec)["answer"] == "fake answer"
    svc.semantic_cache.model = "real-model"
    assert svc.semantic_cache.get(vec) is None


def test_question_mentioning_the_pdf_always_gets_its_first_page(setup):
    _, client = setup(llm=FakeLLM("It belongs to X [1]."), min_context_score=0.99)
    with client:
        _, events = ask(client, "tell me more abouth this pdf and name to whom it belong")
    assert events[-1][1]["outcome"] == "answered" and events[0][1]["sources"][0]["page"] == 1


def test_first_page_is_in_context_when_one_document_is_in_scope(setup):
    svc, client = setup(llm=FakeLLM("X [1]."), top_k=1, min_context_score=0.0)
    with client:
        _, events = ask(client, "mobile phones examination hall")  # best match is page 2
        assert [s["page"] for s in events[0][1]["sources"]] == [1]
    assert [h.page for h in title_chunk(svc.pool, "regs")] == [1]
    ingest_document(svc.pool, svc.embedder, doc_id="other", title="Other", source_path="o.pdf", sha256="o",
                    pages=["other text"], chunk_size=30, chunk_overlap=5)
    assert title_chunk(svc.pool) == []  # several documents: which one's title page is unknown


def test_changing_settings_does_not_reuse_old_cached_answers(setup, make_services):
    svc, client = setup(llm=FakeLLM("75 percent [1]."))
    with client:
        ask(client, "minimum attendance percent")
    assert svc.exact_cache.get("minimum attendance percent")
    assert make_services(top_k=svc.settings.top_k + 1).exact_cache.get("minimum attendance percent") is None
