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

Also covers Lever G (generation timeout guard): a stream that would run past
``max_generation_seconds`` is truncated with a synthetic length-finish chunk,
and the finally-drain still records output/usage.
"""

from __future__ import annotations

import asyncio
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
    assert usage_updates, f"usage never recorded under early aclose. updates were: {gen.updates}"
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


# --------------------------------------------------------------------------- #
# Lever G — generation timeout guard
# --------------------------------------------------------------------------- #


class _SlowFakeStreamResponse:
    """Fake stream that sleeps before yielding each line. Used to trip the
    generation-timeout guard (max_generation_seconds) deterministically."""

    def __init__(self, lines: list[str], per_line_delay: float = 0.05):
        self._lines = list(lines)
        self._delay = per_line_delay
        self.status_code = 200

    async def aiter_lines(self):
        while self._lines:
            await asyncio.sleep(self._delay)
            yield self._lines.pop(0)

    async def aread(self) -> bytes:
        return b""

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class _SlowFakeHttpStream:
    def __init__(self, lines: list[str], per_line_delay: float = 0.05):
        self._lines = lines
        self._delay = per_line_delay

    @asynccontextmanager
    async def stream(self, method, url, **kwargs):
        assert method == "POST"
        yield _SlowFakeStreamResponse(self._lines, per_line_delay=self._delay)


@pytest.mark.asyncio
async def test_generation_guard_truncates_long_stream_with_length_finish(monkeypatch):
    """A stream running past max_generation_seconds must emit a synthetic
    finish_reason='length' chunk and terminate cleanly, instead of running
    unbounded (the runaway → 12-min → 524 failure mode). Verifies Lever G."""
    # 100 lines, each delayed 0.1s → 10s of upstream content. With the guard
    # at 0.25s the upstream is truncated after the 3rd line at most.
    lines = [_native_line({"role": "assistant", "content": f"tok{i} "}) for i in range(100)]
    lines.append(_native_line({"role": "assistant", "content": ""}, done=True))
    monkeypatch.setattr(services, "get_http_client", lambda: _SlowFakeHttpStream(lines, 0.1))

    service, recorders = _make_service_with_recording()
    # Override the default max_generation_seconds (110) down to 0.25s.
    service._max_generation_seconds = 0.25

    openai_sse = service.stream_chat_completion(_CREDENTIALS, _request(), "host")

    chunks: list[dict] = []
    async for raw in openai_sse:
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
                chunks.append(parsed)

    # The guard must have emitted a length-finish chunk.
    finish_reasons = [
        (c.get("choices") or [{}])[0].get("finish_reason") for c in chunks if c.get("choices")
    ]
    assert "length" in finish_reasons, f"guard didn't emit length finish; reasons={finish_reasons}"
    # And the stream terminated ([DONE] reached — the for loop exited).
    # Some content was emitted before the trip (the first 2-3 lines).
    content_chunks = [
        c
        for c in chunks
        if c.get("choices") and (c["choices"][0].get("delta") or {}).get("content")
    ]
    assert content_chunks, "no content emitted before guard trip"


@pytest.mark.asyncio
async def test_generation_guard_does_not_trip_under_threshold(monkeypatch):
    """Under-threshold streams complete normally — the guard is a ceiling, not
    a tight timeout, so fast streams aren't falsely truncated."""
    lines = [
        _native_line({"role": "assistant", "content": "hello world"}),
        _native_line({"role": "assistant", "content": ""}, done=True, done_reason="stop"),
    ]
    # Fast stream (no delay).
    monkeypatch.setattr(services, "get_http_client", lambda: _FakeHttpStream(lines))

    service, _recorders = _make_service_with_recording()
    service._max_generation_seconds = 5.0  # generous

    openai_sse = service.stream_chat_completion(_CREDENTIALS, _request(), "host")
    chunks: list[dict] = []
    async for raw in openai_sse:
        for line in raw.splitlines():
            line = line.strip()
            if line.startswith("data:"):
                payload = line[len("data:") :].strip()
                if payload and payload != "[DONE]":
                    try:
                        p = json.loads(payload)
                        if isinstance(p, dict):
                            chunks.append(p)
                    except json.JSONDecodeError:
                        pass

    finish_reasons = [
        (c.get("choices") or [{}])[0].get("finish_reason") for c in chunks if c.get("choices")
    ]
    assert "stop" in finish_reasons
    assert "length" not in finish_reasons, "guard tripped on a fast stream"


@pytest.mark.asyncio
async def test_num_predict_caps_output_via_profile_options(monkeypatch):
    """Verify the profile's num_predict forwards into the native body's
    options (Lever B) — so Ollama caps total generation regardless of the
    max_tokens=32000 the client sends. The body must carry options.num_predict."""
    lines = [_native_line({"role": "assistant", "content": ""}, done=True)]
    captured_bodies: list[dict] = []

    class _CapturingHttpStream:
        @asynccontextmanager
        async def stream(self, method, url, **kwargs):
            captured_bodies.append(kwargs["json"])
            yield _FakeStreamResponse(lines)

    monkeypatch.setattr(services, "get_http_client", lambda: _CapturingHttpStream())

    service, _recorders = _make_service_with_recording()
    req = ChatRequest(
        model="gemma4-coder:latest",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        extra_params={
            # Simulate what the shim's _apply_thinking_profile produces.
            "think": "low",
            "options": {"num_predict": 6144},
            "max_tokens": 32000,  # what Claude Code sends
        },
    )
    [_ async for _ in service.stream_chat_completion(_CREDENTIALS, req, "host")]

    assert captured_bodies, "no native body was posted"
    body = captured_bodies[0]
    # num_predict must be the cap (6144), not the client's 32000.
    assert body.get("options", {}).get("num_predict") == 6144, (
        f"num_predict not forwarded as cap: {body.get('options')}"
    )
    # think level must survive as the string "low", not be coerced to True.
    assert body.get("think") == "low"
