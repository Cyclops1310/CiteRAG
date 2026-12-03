"""OpenAICompatClient against a fake HTTP transport (no network)."""
import dataclasses
import json

import httpx
import pytest

from app.config import Settings
from app.llm import LLMError, OpenAICompatClient, complete


def client_for(chunks, status=200):
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    s = dataclasses.replace(Settings(), llm_api_key="test", llm_price_in_per_m=1.0, llm_price_out_per_m=2.0)
    c = OpenAICompatClient(s)
    c.http = httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(status, text=body)))
    return c


def delta(**kw):
    return {"choices": [{"delta": kw}]}


def test_streams_content_ignores_reasoning_and_costs_usage():
    c = client_for([delta(reasoning="hmm"), delta(content="75 "), delta(content="percent [1]"),
                    {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 50}}])
    text, usage = complete(c, [{"role": "user", "content": "q"}])
    assert text == "75 percent [1]"
    assert usage.cost_usd == pytest.approx(200 / 1e6) and not usage.estimated


def test_empty_answer_is_an_error():
    with pytest.raises(LLMError, match="empty"):
        complete(client_for([delta(reasoning="thinking forever")]), [{"role": "user", "content": "q"}])


def test_http_error_is_llm_error():
    with pytest.raises(LLMError, match="401"):
        complete(client_for([], status=401), [{"role": "user", "content": "q"}])
