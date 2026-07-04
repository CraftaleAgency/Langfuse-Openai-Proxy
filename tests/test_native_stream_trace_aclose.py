"""Regression test: native streaming trace must record output even when the
consumer tears the generator down early.

The Anthropic shim's translator ``break``\\ s out of its chunk loop as soon as it
sees ``finish_reason``, and the shim then ``aclose()``\\ s the
``stream_chat_completion`` generator. That throws ``GeneratorExit`` into the
yield, which exits the ``async for`` loop immediately — skipping any post-loop
code. ``GeneratorExit`` inherits from ``BaseException`` (not ``Exception``), so
the path's ``except Exception`` does not catch it; only the ``finally`` runs.

For a long time the ``generation.update(output=...)`` call lived AFTER the loop,
so every native streaming trace recorded ``output=NULL`` in Langfuse even though
the SSE itself delivered the content. This test drives the real shim-shaped
consumption path (translator + aclose) and asserts the output is recorded.
"""

from __future__ import annotations

import contextlib
import json
from contextlib import asynccontextmanager
from typing import Any

import pytest

from langfuse_openai_proxy.domain import services
from langfuse_openai_proxy.domain.anthropic_translator import openai_to_anthropic_stream
from langfuse_openai_proxy.domain.models import ChatRequest

_CREDENTIALS = type("Creds", (), {"public_key": "pk", "secret_key": "sk"})()


def _native_line(
    message: dict[str, Any], done: bool = False, done_reason: str | None = None
) -> str:
    payload: dict[str, Any] = {"message": message, "done": done}
    if done:
        payload["done_reason"] = done_reason or "stop"
        payload["prompt_eval_count"] = 5
        payload["eval_count"] = 3
    return json.dumps(payload)


class _FakeStreamResponse:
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
    def __init__(self, lines: list[str]):
        self._lines = lines

    @asynccontextmanager
    async def stream(self, method, url, **kwargs):
        assert method == "POST"
        yield _FakeStreamResponse(self._lines)


class _RecGen:
    """Records every update/end call so the test can assert what was traced."""

    def __init__(self) -> None:
        self.updates: list[dict[str, Any]] = []

    def update(self, **kwargs):
        self.updates.append(kwargs)

    def end(self):
        self.updates.append({"_end": True})


def _make_service_with_recording() -> tuple[services.TracingService, list[_RecGen]]:
    recorders: list[_RecGen] = []

    def langfuse_factory(public_key, secret_key, host):
        class _Lf:
            def start_observation(self, **kwargs):
                gen = _RecGen()
                recorders.append(gen)
                return gen

            def flush(self):
                pass

        return _Lf()

    service = services.TracingService(
        langfuse_client_factory=langfuse_factory,
        openai_client=None,
        upstream_base_url="http://ollama:11434/v1",
        upstream_api_key="",
        reasoning_as_content=False,
        strip_thinking_tags=False,
    )
    return service, recorders


def _request() -> ChatRequest:
    return ChatRequest(
        model="qwythos:9b",
        messages=[{"role": "user", "content": "use the tool"}],
        stream=True,
        extra_params={"think": False},
    )


@pytest.mark.asyncio
async def test_native_stream_records_output_under_shim_shaped_aclose(monkeypatch):
    """The shim breaks on finish_reason and aclose()s the generator. The trace
    must still record the streamed content — was output=NULL before the fix."""
    lines = [
        _native_line({"role": "assistant", "content": "hello world"}),
        _native_line({"role": "assistant", "content": ""}, done=True, done_reason="stop"),
    ]
    monkeypatch.setattr(services, "get_http_client", lambda: _FakeHttpStream(lines))

    service, recorders = _make_service_with_recording()

    openai_sse = service.stream_chat_completion(_CREDENTIALS, _request(), "host")

    # Mirror the shim exactly: parse OpenAI chunks, feed the Anthropic translator,
    # consume its events until it finishes, then aclose the upstream generators.
    chunk_iter = _shim_chunk_adapter(openai_sse)
    translator = openai_to_anthropic_stream(
        chunk_iter, original_model="qwythos:9b", message_id="msg_test", input_tokens=5
    )
    async for _evt in translator:
        pass  # translator breaks on finish_reason, yields terminal events, returns
    await translator.aclose()
    await chunk_iter.aclose()
    await openai_sse.aclose()

    assert recorders, "no generation observation was created"
    gen = recorders[0]
    output_updates = [u for u in gen.updates if "output" in u]
    assert output_updates, (
        f"output never recorded — trace would be NULL. updates were: {gen.updates}"
    )
    assert output_updates[-1]["output"] == "hello world"
    # Usage chunk is emitted AFTER finish_reason, so the consumer never reads
    # it in the loop — the finally must drain the upstream to capture it.
    usage_updates = [u for u in gen.updates if "usage_details" in u]
    assert usage_updates, (
        f"usage never recorded under early aclose. updates were: {gen.updates}"
    )
    assert usage_updates[-1]["usage_details"] == {"input_tokens": 5, "output_tokens": 3}


@pytest.mark.asyncio
async def test_native_stream_records_reasoning_as_output_when_only_reasoning(monkeypatch):
    """Reasoning-only turn (content empty, not folding) must surface reasoning
    as the trace output too, not just as delta.reasoning on the wire."""
    lines = [
        _native_line({"role": "assistant", "content": "", "reasoning": "planning..."}),
        _native_line({"role": "assistant", "content": ""}, done=True, done_reason="stop"),
    ]
    monkeypatch.setattr(services, "get_http_client", lambda: _FakeHttpStream(lines))

    service, recorders = _make_service_with_recording()

    openai_sse = service.stream_chat_completion(_CREDENTIALS, _request(), "host")
    chunk_iter = _shim_chunk_adapter(openai_sse)
    translator = openai_to_anthropic_stream(
        chunk_iter, original_model="qwythos:9b", message_id="msg_test", input_tokens=5
    )
    async for _evt in translator:
        pass
    await translator.aclose()
    await chunk_iter.aclose()
    await openai_sse.aclose()

    gen = recorders[0]
    output_updates = [u for u in gen.updates if "output" in u]
    assert output_updates, f"output never recorded. updates: {gen.updates}"
    assert output_updates[-1]["output"] == "planning..."


@pytest.mark.asyncio
async def test_native_stream_records_toolcall_and_usage_in_trace(monkeypatch):
    """A tool-call turn must record the tool call (not empty output) AND the
    real token usage. Was: output='' and usage_details absent on every
    streaming call, so tool turns looked empty and tokens read zero."""
    lines = [
        _native_line(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"function": {"name": "get_weather", "arguments": {"city": "Tokyo"}}}
                ],
            }
        ),
        _native_line({"role": "assistant", "content": ""}, done=True, done_reason="tool_calls"),
    ]
    monkeypatch.setattr(services, "get_http_client", lambda: _FakeHttpStream(lines))

    service, recorders = _make_service_with_recording()
    # Fully exhaust the generator so the finally (trace flush) runs naturally.
    [_ async for _ in service.stream_chat_completion(_CREDENTIALS, _request(), "host")]

    rec = recorders[0]
    outputs = [u.get("output") for u in rec.updates if "output" in u]
    usages = [u.get("usage_details") for u in rec.updates if "usage_details" in u]
    # Tool call surfaced in the output (not empty).
    assert outputs, f"no output recorded. updates: {rec.updates}"
    assert any("get_weather" in (o or "") and "Tokyo" in (o or "") for o in outputs), (
        f"tool call missing from trace output: {outputs}"
    )
    # Real usage recorded from the native done-line eval counts (5 / 3).
    assert usages, f"no usage_details recorded. updates: {rec.updates}"
    assert any(u == {"input_tokens": 5, "output_tokens": 3} for u in usages), (
        f"usage wrong: {usages}"
    )


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


class _shim_chunk_adapter:  # noqa: N801 - mirrors anthropic_routes._gen_openai_chunks
    """Adapt the SSE-string generator into parsed chunk dicts the translator
    consumes — same shape as ``anthropic_routes._gen_openai_chunks`` so this
    test exercises the real shim consumption contract (incl. early aclose)."""

    def __init__(self, sse_iter):
        self._sse_iter = sse_iter.__aiter__()

    def __aiter__(self):
        return self

    async def __anext__(self):
        while True:
            raw = await self._sse_iter.__anext__()
            for line in raw.splitlines():
                line = line.strip()
                if not line.startswith("data:"):
                    continue
                payload = line[len("data:") :].strip()
                if not payload or payload == "[DONE]":
                    continue
                try:
                    parsed = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if isinstance(parsed, dict):
                    return parsed

    async def aclose(self):
        with contextlib.suppress(RuntimeError, StopAsyncIteration):
            await self._sse_iter.aclose()
