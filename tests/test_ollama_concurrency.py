"""Option B: the proxy serializes concurrent Ollama generations via a shared
``asyncio.Semaphore`` on ``TracingService``.

Why: the 12GB GPU can't hold two large models at once (qwen3coder30b ~10GB +
gemma4-coder ~7.8GB > 12GB). Two generations overlapping forces Ollama into an
eviction/reload storm — the user's "two calls at once crash" symptom. With a
concurrency cap of 1, the second concurrent request queues until the first's
generation finishes, instead of contending for VRAM.

These tests drive the real ``stream_chat_completion`` (native /api/chat path)
with a fake http client that records each generation's open/close window, then
assert the windows do not overlap. A control test proves that with the cap
disabled (``ollama_concurrency=0``) generations DO overlap — i.e. the no-op
path doesn't accidentally serialize. And an error-path test proves a slot is
released even when the upstream fails, so a leaked slot can't hang later
requests.
"""

from __future__ import annotations

import asyncio
import json
import time
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest

from langfuse_openai_proxy.domain import services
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


class _SlowStreamResponse:
    """Yields the given native /api/chat lines, sleeping ``delay`` before each
    so a generation takes wall-clock time (giving a second concurrent request a
    window in which it could overlap if not serialized)."""

    def __init__(self, lines: list[str], delay: float):
        self._lines = list(lines)
        self._delay = delay
        self.status_code = 200

    async def aiter_lines(self):
        for line in self._lines:
            await asyncio.sleep(self._delay)
            yield line

    async def aread(self) -> bytes:
        return b""

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class _GenTrackingHttp:
    """Fake httpx client whose ``stream()`` records the [open, close] window of
    each upstream generation. Two non-overlapping windows => the proxy
    serialized the two generations; overlapping windows => it didn't."""

    def __init__(self, lines: list[str], delay: float = 0.04):
        self._lines = lines
        self._delay = delay
        self.windows: list[list[float]] = []  # [start, end] per generation

    @asynccontextmanager
    async def stream(self, method, url, **kwargs):
        start = time.monotonic()
        self.windows.append([start, float("inf")])
        idx = len(self.windows) - 1
        try:
            yield _SlowStreamResponse(self._lines, self._delay)
        finally:
            self.windows[idx][1] = time.monotonic()


class _ErroringHttp:
    """Fake httpx client whose stream() fails on connect — simulates an
    unreachable Ollama. _ollama_native_stream catches httpx.TransportError and
    yields an error frame, so the generator still completes + hits its
    finally (which must release the slot)."""

    @asynccontextmanager
    async def stream(self, method, url, **kwargs):
        raise httpx.ConnectError("simulated upstream down")
        yield  # pragma: no cover — makes this an async generator


class _RecGen:
    def update(self, **kwargs):
        pass

    def end(self):
        pass


def _make_service(
    ollama_concurrency: int = 1, openai_client: Any = None
) -> services.TracingService:
    def langfuse_factory(public_key, secret_key, host):
        class _Lf:
            def start_observation(self, **kwargs):
                return _RecGen()

            def flush(self):
                pass

        return _Lf()

    return services.TracingService(
        langfuse_client_factory=langfuse_factory,
        openai_client=openai_client,
        upstream_base_url="http://ollama:11434/v1",
        upstream_api_key="",
        reasoning_as_content=False,
        strip_thinking_tags=False,
        ollama_concurrency=ollama_concurrency,
    )


def _request() -> ChatRequest:
    # think=False routes through the native /api/chat path (the http.stream one).
    return ChatRequest(
        model="qwythos:9b",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        extra_params={"think": False},
    )


async def _drain(service: services.TracingService) -> None:
    async for _ in service.stream_chat_completion(_CREDENTIALS, _request(), "host"):
        pass


def _overlap(w1: list[float], w2: list[float]) -> bool:
    s1, e1 = w1
    s2, e2 = w2
    return s1 < e2 and s2 < e1


@pytest.mark.asyncio
async def test_concurrent_generations_are_serialized(monkeypatch):
    """With the cap at 1, two concurrent generations must NOT overlap on the
    upstream — the second waits for the first to release its slot."""
    services.TracingService.reset_ollama_concurrency()
    lines = [
        _native_line({"role": "assistant", "content": "first"}),
        _native_line({"role": "assistant", "content": ""}, done=True, done_reason="stop"),
    ]
    fake = _GenTrackingHttp(lines, delay=0.04)
    monkeypatch.setattr(services, "get_http_client", lambda: fake)

    service = _make_service(ollama_concurrency=1)
    assert type(service)._ollama_concurrency_sem is not None

    await asyncio.gather(_drain(service), _drain(service))

    assert len(fake.windows) == 2, f"expected 2 generations, got {fake.windows}"
    assert not _overlap(fake.windows[0], fake.windows[1]), (
        f"generations overlapped — slot was not held across the stream: {fake.windows}"
    )


@pytest.mark.asyncio
async def test_generation_slot_released_on_upstream_error(monkeypatch):
    """An upstream failure must still release the slot. Otherwise a single
    errored generation would exhaust the semaphore and hang every later
    request — worse than the crash we're preventing."""
    services.TracingService.reset_ollama_concurrency()
    monkeypatch.setattr(services, "get_http_client", lambda: _ErroringHttp())
    service = _make_service(ollama_concurrency=1)

    # Errored generation: consumes the error frame, generator returns, finally
    # runs and must release the slot.
    await _drain(service)

    # A subsequent healthy generation must complete promptly — it would block
    # forever if the error path had leaked the slot.
    good_lines = [
        _native_line({"role": "assistant", "content": "ok"}),
        _native_line({"role": "assistant", "content": ""}, done=True, done_reason="stop"),
    ]
    good_fake = _GenTrackingHttp(good_lines, delay=0.01)
    monkeypatch.setattr(services, "get_http_client", lambda: good_fake)
    await asyncio.wait_for(_drain(service), timeout=5)
    assert len(good_fake.windows) == 1, "follow-up generation never reached the upstream"


@pytest.mark.asyncio
async def test_concurrency_disabled_when_zero_allows_overlap(monkeypatch):
    """Control: with ollama_concurrency=0 the semaphore is absent, so two
    generations DO run concurrently (overlap). Proves the no-op path doesn't
    accidentally serialize — and documents the escape hatch."""
    services.TracingService.reset_ollama_concurrency()
    lines = [
        _native_line({"role": "assistant", "content": "x"}),
        _native_line({"role": "assistant", "content": ""}, done=True, done_reason="stop"),
    ]
    fake = _GenTrackingHttp(lines, delay=0.05)
    monkeypatch.setattr(services, "get_http_client", lambda: fake)

    service = _make_service(ollama_concurrency=0)
    assert type(service)._ollama_concurrency_sem is None

    await asyncio.gather(_drain(service), _drain(service))

    assert len(fake.windows) == 2
    assert _overlap(fake.windows[0], fake.windows[1]), (
        f"expected overlap when disabled, windows were serial: {fake.windows}"
    )


# --------------------------------------------------------------------------- #
# Non-stream chat_completion (native /api/chat) + /v1 openai-compat branch
# --------------------------------------------------------------------------- #


class _FakeHttpPostResponse:
    def __init__(self, payload: dict):
        self._payload = payload
        self.status_code = 200

    def raise_for_status(self) -> None:
        pass

    def json(self) -> dict:
        return self._payload


class _GenTrackingHttpPost:
    """Fake httpx client whose ``post()`` records the [start, end] window of
    each non-stream /api/chat generation (the call awaits the full response)."""

    def __init__(self, payload: dict, delay: float = 0.04):
        self._payload = payload
        self._delay = delay
        self.windows: list[list[float]] = []

    async def post(self, url, headers=None, json=None, timeout=None):
        start = time.monotonic()
        self.windows.append([start, float("inf")])
        idx = len(self.windows) - 1
        await asyncio.sleep(self._delay)
        self.windows[idx][1] = time.monotonic()
        return _FakeHttpPostResponse(self._payload)


@pytest.mark.asyncio
async def test_nonstream_chat_completion_serializes(monkeypatch):
    """The non-stream chat_completion path also holds the slot across the
    upstream ``post`` and releases it in its finally — two concurrent calls
    must not overlap. Covers the native /api/chat non-stream branch (the stream
    path is covered by test_concurrent_generations_are_serialized)."""
    services.TracingService.reset_ollama_concurrency()
    payload = {
        "message": {"role": "assistant", "content": "hello"},
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 5,
        "eval_count": 3,
    }
    fake = _GenTrackingHttpPost(payload, delay=0.04)
    monkeypatch.setattr(services, "get_http_client", lambda: fake)

    service = _make_service(ollama_concurrency=1)
    req = ChatRequest(
        model="qwythos:9b",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        extra_params={"think": False},
    )

    a, b = await asyncio.gather(
        service.chat_completion(_CREDENTIALS, req, "host"),
        service.chat_completion(_CREDENTIALS, req, "host"),
    )
    assert isinstance(a, dict) and isinstance(b, dict), "non-stream calls should return dicts"
    assert len(fake.windows) == 2, f"expected 2 upstream posts, got {fake.windows}"
    assert not _overlap(fake.windows[0], fake.windows[1]), (
        f"non-stream generations overlapped: {fake.windows}"
    )


class _FakeChunk:
    def __init__(self, data: dict):
        self._d = data

    def model_dump_json(self) -> str:
        return json.dumps(self._d)


class _FakeOpenAIStream:
    """Async-iterable of OpenAI-shaped chunks. Records its consumption window
    into ``windows`` so the test can assert two /v1 streams didn't overlap."""

    def __init__(self, chunks: list[dict], delay: float, windows: list[list[float]]):
        self._chunks = list(chunks)
        self._delay = delay
        self._windows = windows
        self._started = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._started:
            self._started = True
            self._windows.append([time.monotonic(), float("inf")])
        if not self._chunks:
            self._windows[-1][1] = time.monotonic()
            raise StopAsyncIteration
        await asyncio.sleep(self._delay)
        return _FakeChunk(self._chunks.pop(0))


class _GenTrackingOpenAI:
    """Fake AsyncOpenAI whose chat.completions.create returns a windowed fake
    stream. Drives the /v1 openai-compat branch of stream_chat_completion."""

    def __init__(self, chunks: list[dict], delay: float = 0.04):
        self._chunks = chunks
        self._delay = delay
        self.windows: list[list[float]] = []
        outer = self

        class _Completions:
            async def create(self, **kwargs):
                return _FakeOpenAIStream(outer._chunks, outer._delay, outer.windows)

        class _Chat:
            completions = _Completions()

        self.chat = _Chat()


@pytest.mark.asyncio
async def test_openai_compat_v1_stream_serializes():
    """The /v1 openai-compat branch (reached when no ``think`` is set, so
    _wants_ollama_native is False) also serializes. The shim always routes
    native so this path is rare in production, but it carries the same slot
    acquire/release — verify it holds across the stream consumption."""
    services.TracingService.reset_ollama_concurrency()
    chunks = [
        {"choices": [{"index": 0, "delta": {"content": "hello"}, "finish_reason": None}]},
        {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}},
    ]
    fake_openai = _GenTrackingOpenAI(chunks, delay=0.04)

    service = _make_service(ollama_concurrency=1, openai_client=fake_openai)
    # No `think` in extra_params => _wants_ollama_native False => /v1 branch.
    req = ChatRequest(
        model="qwythos:9b",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        extra_params={},
    )

    async def drain_v1():
        async for _ in service.stream_chat_completion(_CREDENTIALS, req, "host"):
            pass

    await asyncio.gather(drain_v1(), drain_v1())

    assert len(fake_openai.windows) == 2, f"expected 2 /v1 streams, got {fake_openai.windows}"
    assert not _overlap(fake_openai.windows[0], fake_openai.windows[1]), (
        f"/v1 streams overlapped: {fake_openai.windows}"
    )


@pytest.mark.asyncio
async def test_slot_released_on_mid_stream_client_disconnect(monkeypatch):
    """A client disconnecting mid-stream throws GeneratorExit into the yield.
    The slot must still release (the finally's first line) — otherwise one
    cancelled request would exhaust the semaphore and hang every later caller.
    This is the one cleanup path not covered by the full-drain / upstream-error
    tests: a raw client cancel while content is actively flowing."""
    services.TracingService.reset_ollama_concurrency()
    # Many slow lines so the stream is mid-flight when we tear it down.
    lines = [_native_line({"role": "assistant", "content": f"tok{i} "}) for i in range(50)]
    lines.append(_native_line({"role": "assistant", "content": ""}, done=True, done_reason="stop"))
    fake = _GenTrackingHttp(lines, delay=0.02)
    monkeypatch.setattr(services, "get_http_client", lambda: fake)

    service = _make_service(ollama_concurrency=1)
    gen = service.stream_chat_completion(_CREDENTIALS, _request(), "host")

    # Consume one chunk (mid-stream), then tear down like a client disconnect.
    ait = gen.__aiter__()
    await ait.__anext__()  # one SSE chunk consumed
    await gen.aclose()  # GeneratorExit at the next yield -> finally must release

    # Follow-up generation must complete promptly — it would block forever if
    # the aclose path had leaked the slot.
    good_lines = [
        _native_line({"role": "assistant", "content": "ok"}),
        _native_line({"role": "assistant", "content": ""}, done=True, done_reason="stop"),
    ]
    good_fake = _GenTrackingHttp(good_lines, delay=0.01)
    monkeypatch.setattr(services, "get_http_client", lambda: good_fake)
    await asyncio.wait_for(_drain(service), timeout=5)
    assert len(good_fake.windows) == 1, "follow-up never reached upstream — slot leaked on aclose"
