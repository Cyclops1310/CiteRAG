"""LLMClient: the ONLY file that knows about the LLM provider.

Talks to any OpenAI-compatible /chat/completions endpoint (Groq, OpenRouter, Gemini's
OpenAI endpoint, Together, local Ollama ...) with plain httpx, so swapping provider is a
config change. Every call: has a timeout, logs tokens + cost.

stream() yields str deltas, then exactly one final `Usage` object.
"""
import json
import logging
import time
from dataclasses import dataclass
from typing import Iterator, Protocol

import httpx

from app.config import Settings

log = logging.getLogger("llm")


class LLMError(RuntimeError):
    pass


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: int = 0
    estimated: bool = False  # True when the provider didn't report usage


class LLMClient(Protocol):
    model: str
    def stream(self, messages: list[dict], max_tokens: int | None = None) -> Iterator["str | Usage"]: ...


def complete(client: LLMClient, messages: list[dict], max_tokens: int | None = None) -> tuple[str, Usage]:
    parts, usage = [], Usage()
    for item in client.stream(messages, max_tokens):
        if isinstance(item, Usage):
            usage = item
        else:
            parts.append(item)
    return "".join(parts), usage


class OpenAICompatClient:
    def __init__(self, s: Settings):
        if not s.llm_api_key:
            raise LLMError("LLM_API_KEY is not set")
        self.model = s.llm_model
        self.url = s.llm_base_url.rstrip("/") + "/chat/completions"
        self.headers = {"Authorization": f"Bearer {s.llm_api_key}"}
        self.max_tokens = s.llm_max_tokens
        self.price_in, self.price_out = s.llm_price_in_per_m, s.llm_price_out_per_m
        self.deadline_s = s.llm_timeout_s
        # connect + per-read timeout; the overall deadline is enforced in the loop below
        self.http = httpx.Client(timeout=httpx.Timeout(s.llm_timeout_s, connect=5.0))

    def stream(self, messages: list[dict], max_tokens: int | None = None) -> Iterator["str | Usage"]:
        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens or self.max_tokens,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        start = time.monotonic()
        usage_raw: dict | None = None
        out_chars = 0
        try:
            with self.http.stream("POST", self.url, json=body, headers=self.headers) as resp:
                if resp.status_code != 200:
                    resp.read()
                    raise LLMError(f"LLM HTTP {resp.status_code}: {resp.text[:300]}")
                for line in resp.iter_lines():
                    if time.monotonic() - start > self.deadline_s:
                        raise LLMError(f"LLM exceeded {self.deadline_s}s deadline")
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    chunk = json.loads(data)
                    # OpenAI puts usage on the last chunk; Groq under x_groq.usage
                    usage_raw = chunk.get("usage") or (chunk.get("x_groq") or {}).get("usage") or usage_raw
                    for choice in chunk.get("choices") or []:
                        delta = (choice.get("delta") or {}).get("content")
                        if delta:
                            out_chars += len(delta)
                            yield delta
        except httpx.TimeoutException as e:
            raise LLMError(f"LLM timeout: {e}") from e
        except httpx.HTTPError as e:
            raise LLMError(f"LLM transport error: {e}") from e

        if out_chars == 0:  # e.g. a reasoning model spent the whole token budget thinking
            raise LLMError("LLM returned an empty answer (try raising LLM_MAX_TOKENS)")

        if usage_raw:
            usage = Usage(usage_raw.get("prompt_tokens", 0), usage_raw.get("completion_tokens", 0))
        else:  # ~4 chars/token rough estimate, flagged as such
            in_chars = sum(len(m["content"]) for m in messages)
            usage = Usage(in_chars // 4, out_chars // 4, estimated=True)
        usage.cost_usd = (usage.prompt_tokens * self.price_in + usage.completion_tokens * self.price_out) / 1e6
        usage.latency_ms = int((time.monotonic() - start) * 1000)
        log.info(json.dumps({"event": "llm_call", "model": self.model, **usage.__dict__}))
        yield usage


class FakeLLM:
    """Deterministic stand-in for tests/offline dev: quotes the start of context [1], and says so."""
    model = "fake"

    def __init__(self, reply: str | None = None):
        self.reply = reply
        self.calls = 0

    def stream(self, messages: list[dict], max_tokens: int | None = None) -> Iterator["str | Usage"]:
        self.calls += 1
        text = self.reply
        if text is None:
            user = messages[-1]["content"]
            snippet = user.split("<document", 1)[-1].split(">", 1)[-1].split("</document>", 1)[0].strip() if "<document" in user else ""
            if len(snippet) > 300:
                snippet = snippet[:300].rsplit(" ", 1)[0] + " ..."
            text = f"(Demo mode: no LLM connected, showing retrieved text.) {snippet} [1]"
        for word in text.split(" "):
            yield word + " "
        yield Usage(prompt_tokens=sum(len(m["content"]) for m in messages) // 4, completion_tokens=len(text) // 4)


def make_llm(s: Settings) -> LLMClient:
    if s.llm_provider == "fake":
        return FakeLLM()
    return OpenAICompatClient(s)
