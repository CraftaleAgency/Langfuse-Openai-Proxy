"""Regression tests for `_ollama_native_stream` reasoning passthrough.

When an Ollama thinking model (qwen35, gemma4) emits its output entirely on
`message.reasoning` (tool-bearing turns trigger `reasoning-budget: activated`
even under `think:false`), the native stream path used to collapse that into an
empty delta `{}`. The Anthropic translator reads `delta.reasoning` to emit
`thinking_delta` blocks, so it starved and Claude Code saw an empty response.

These tests drive `TracingService.stream_chat_completion` with `think=False`
(which triggers `_wants_ollama_native`) and a fake httpx stream client, so no
network/backend is required.
"""

from __future__ import annotations

import contextlib
import json
from contextlib import asynccontextmanager
from typing import Any

import pytest

from langfuse_openai_proxy.domain import services
from langfuse_openai_proxy.domain.models import ChatRequest

_CREDENTIALS = type("Creds", (), {"public_key": "pk", "secret_key": "sk"})()


def _native_line(
    message: dict[str, Any], done: bool = False, done_reason: str | None = None
) -> str:
    """Build one Ollama /api/chat NDJSON line."""
    payload: dict[str, Any] = {"message": message, "done": done}
    if done:
        payload["done_reason"] = done_reason or "stop"
        payload["prompt_eval_count"] = 5
        payload["eval_count"] = 3
    return json.dumps(payload)


class _FakeStreamResponse:
    """Minimal stand-in for the httpx stream response used by `_ollama_native_stream`."""

    def __init__(self, lines: list[str], status: int = 200):
        self._lines = list(lines)
        self.status_code = status

    async def aiter_lines(self):
        while self._lines:
            yield self._lines.pop(0)

    async def aread(self) -> bytes:
        return b""

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class _FakeHttpStream:
    """Returns a scripted stream response from `.stream(...)`."""

    def __init__(self, lines: list[str]):
        self._lines = lines

    @asynccontextmanager
    async def stream(self, method, url, **kwargs):
        assert method == "POST"
        yield _FakeStreamResponse(self._lines)


class _NoopGen:
    def update(self, **kwargs):
        pass

    def end(self):
        pass


def _make_service(reasoning_as_content: bool) -> services.TracingService:
    def langfuse_factory(public_key, secret_key, host):
        class _Lf:
            def start_observation(self, **kwargs):
                return _NoopGen()

            def flush(self):
                pass

        return _Lf()

    return services.TracingService(
        langfuse_client_factory=langfuse_factory,
        openai_client=None,
        upstream_base_url="http://ollama:11434/v1",
        upstream_api_key="",
        reasoning_as_content=reasoning_as_content,
        strip_thinking_tags=False,
    )


def _request() -> ChatRequest:
    # `think=False` triggers _wants_ollama_native() routing.
    return ChatRequest(
        model="qwythos:9b",
        messages=[{"role": "user", "content": "use the tool"}],
        stream=True,
        extra_params={"think": False},
    )


def _parse_sse_events(generator):
    payloads = []
    for line in generator:
        if line.startswith("data: ") and "[DONE]" not in line:
            with contextlib.suppress(json.JSONDecodeError):
                payloads.append(json.loads(line[len("data: ") :]))
    return payloads


@pytest.mark.asyncio
async def test_native_reasoning_passthrough_when_not_folding(monkeypatch):
    """Reasoning-only chunks must surface as delta.reasoning for the Anthropic
    translator to emit thinking_delta blocks. Was previously dropped to {}."""
    lines = [
        _native_line({"role": "assistant", "content": "", "reasoning": "thinking..."}),
        _native_line({"role": "assistant", "content": "", "reasoning": "more thought"}, done=True),
    ]
    monkeypatch.setattr(services, "get_http_client", lambda: _FakeHttpStream(lines))

    service = _make_service(reasoning_as_content=False)
    events = _parse_sse_events(
        [c async for c in service.stream_chat_completion(_CREDENTIALS, _request(), "host")]
    )

    reasoning_deltas = [
        ev["choices"][0]["delta"].get("reasoning")
        for ev in events
        if ev.get("choices") and ev["choices"][0].get("delta", {}).get("reasoning")
    ]
    assert reasoning_deltas == ["thinking...", "more thought"]
    # And content was NOT fabricated:
    assert all(not ev["choices"][0]["delta"].get("content") for ev in events if ev.get("choices"))


@pytest.mark.asyncio
async def test_native_reasoning_folded_when_folding(monkeypatch):
    """Inverse: when reasoning_as_content=True the existing fold branch copies
    reasoning into content (unchanged behavior). Locks the asymmetry."""
    lines = [
        _native_line({"role": "assistant", "content": "", "reasoning": "thinking..."}),
        _native_line({"role": "assistant", "content": "answer"}, done=True),
    ]
    monkeypatch.setattr(services, "get_http_client", lambda: _FakeHttpStream(lines))

    service = _make_service(reasoning_as_content=True)
    events = _parse_sse_events(
        [c async for c in service.stream_chat_completion(_CREDENTIALS, _request(), "host")]
    )

    # First chunk folded into content, reasoning NOT also emitted.
    deltas = [ev["choices"][0]["delta"] for ev in events if ev.get("choices")]
    assert deltas[0].get("content") == "thinking..."
    assert deltas[0].get("reasoning") in (None, "", "thinking...")
    # Content chunk passes through.
    assert any(d.get("content") == "answer" for d in deltas)


@pytest.mark.asyncio
async def test_native_split_stream_tool_calls_finish_reason(monkeypatch):
    """Split-stream regression (OpenClaw/qwen3.5 class E): Ollama emits the
    tool call on an earlier chunk, then a terminal done chunk with
    done_reason="stop". The stream MUST close with finish_reason="tool_calls"
    or OpenAI-compat clients discard the call."""
    lines = [
        _native_line({"role": "assistant", "content": "I'll check."}),
        _native_line(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {"name": "craftlead__list_leads", "arguments": {"q": "uk"}}
                    }
                ],
            }
        ),
        _native_line({"role": "assistant", "content": ""}, done=True, done_reason="stop"),
    ]
    monkeypatch.setattr(services, "get_http_client", lambda: _FakeHttpStream(lines))

    service = _make_service(reasoning_as_content=False)
    events = _parse_sse_events(
        [c async for c in service.stream_chat_completion(_CREDENTIALS, _request(), "host")]
    )

    finishes = [
        ev["choices"][0].get("finish_reason")
        for ev in events
        if ev.get("choices") and ev["choices"][0].get("finish_reason")
    ]
    assert finishes == ["tool_calls"], f"expected single tool_calls finish, got {finishes}"

    tc_deltas = [
        ev["choices"][0]["delta"]["tool_calls"]
        for ev in events
        if ev.get("choices") and ev["choices"][0].get("delta", {}).get("tool_calls")
    ]
    assert tc_deltas and tc_deltas[0][0]["function"]["name"] == "craftlead__list_leads"


@pytest.mark.asyncio
async def test_native_done_reason_stop_without_tools_stays_stop(monkeypatch):
    """Plain stop stays stop — the saw_tool_calls override must not fire."""
    lines = [
        _native_line({"role": "assistant", "content": "hello"}),
        _native_line({"role": "assistant", "content": ""}, done=True, done_reason="stop"),
    ]
    monkeypatch.setattr(services, "get_http_client", lambda: _FakeHttpStream(lines))

    service = _make_service(reasoning_as_content=False)
    events = _parse_sse_events(
        [c async for c in service.stream_chat_completion(_CREDENTIALS, _request(), "host")]
    )
    finishes = [
        ev["choices"][0].get("finish_reason")
        for ev in events
        if ev.get("choices") and ev["choices"][0].get("finish_reason")
    ]
    assert finishes == ["stop"]
