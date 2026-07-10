"""Path-aware generation guard: local callers get a generation-only cap that
excludes cold model-load time; the cloud path keeps the total stream-open cap.

Why: a cold qwen3coder30b (opus) load takes ~88s before the first token. The
generation guard (MAX_GENERATION_SECONDS=110) counts from stream-open, so on the
localhost path (no Cloudflare 524 ceiling) that load eats the budget and a long
turn is truncated with finish_reason="length" for no good reason. With
``guard_from_first_token=True`` the guard clock resets on the first emitted
token, so only generation time is capped. The flag is wired from
``is_local_request`` (Host header ∈ LOCAL_GUARD_HOSTS) in the API layer; default
False preserves the total-cap behavior the cloud path needs to stay under 120s.

These tests drive both stream paths with a fake upstream that sleeps a "cold
load" before the first token, then assert:
  - flag ON  → the cold load is excluded; the stream completes (no length trip);
  - flag OFF → same fake, the total cap trips to length (control);
plus unit tests for is_local_request and its safe empty-allowlist default.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from typing import Any

import pytest

from langfuse_openai_proxy.api.dependencies import is_local_request
from langfuse_openai_proxy.domain import services
from langfuse_openai_proxy.domain.models import ChatRequest
from langfuse_openai_proxy.infrastructure.config import Settings

_CREDENTIALS = type("Creds", (), {"public_key": "pk", "secret_key": "sk"})()

# Timings: cold load (0.4s) deliberately exceeds the guard threshold (0.25s), so
# a total-cap guard trips on the first token while a generation-only guard
# (reset on first token) does not.
_COLD_DELAY = 0.4
_THRESHOLD = 0.25


def _native_line(
    message: dict[str, Any], done: bool = False, done_reason: str | None = None
) -> str:
    payload: dict[str, Any] = {"message": message, "done": done}
    if done:
        payload["done_reason"] = done_reason or "stop"
        payload["prompt_eval_count"] = 5
        payload["eval_count"] = 3
    return json.dumps(payload)


class _ColdLoadNativeResponse:
    """Yields native /api/chat lines, sleeping cold_delay before the FIRST line
    (simulating model load) and gen_delay before each subsequent line."""

    def __init__(self, lines: list[str], cold_delay: float, gen_delay: float):
        self._lines = list(lines)
        self._cold = cold_delay
        self._gen = gen_delay
        self.status_code = 200

    async def aiter_lines(self):
        first = True
        for line in self._lines:
            await asyncio.sleep(self._cold if first else self._gen)
            first = False
            yield line

    async def aread(self) -> bytes:
        return b""

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class _ColdLoadHttp:
    def __init__(self, lines: list[str], cold_delay: float, gen_delay: float):
        self._lines = lines
        self._cold = cold_delay
        self._gen = gen_delay

    @asynccontextmanager
    async def stream(self, method, url, **kwargs):
        yield _ColdLoadNativeResponse(self._lines, self._cold, self._gen)


class _NoopGen:
    def update(self, **kwargs):
        pass

    def end(self):
        pass


def _make_service(max_generation_seconds: float = 110.0, openai_client: Any = None):
    def langfuse_factory(public_key, secret_key, host):
        class _Lf:
            def start_observation(self, **kwargs):
                return _NoopGen()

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
        max_generation_seconds=max_generation_seconds,
    )


def _native_request() -> ChatRequest:
    # think=False routes through the native /api/chat path.
    return ChatRequest(
        model="qwythos:9b",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        extra_params={"think": False},
    )


def _v1_request() -> ChatRequest:
    # No `think` => _wants_ollama_native False => /v1 openai-compat branch.
    return ChatRequest(
        model="qwythos:9b",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        extra_params={},
    )


def _finish_reasons(sse_chunks: list[str]) -> list[str | None]:
    reasons: list[str | None] = []
    for raw in sse_chunks:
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
            if isinstance(parsed, dict) and parsed.get("choices"):
                reasons.append(parsed["choices"][0].get("finish_reason"))
    return reasons


def _content_text(sse_chunks: list[str]) -> str:
    parts: list[str] = []
    for raw in sse_chunks:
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
            if isinstance(parsed, dict) and parsed.get("choices"):
                delta = parsed["choices"][0].get("delta") or {}
                if delta.get("content"):
                    parts.append(delta["content"])
    return "".join(parts)


_NATIVE_LINES = [
    _native_line({"role": "assistant", "content": "hello"}),
    _native_line({"role": "assistant", "content": " world"}),
    _native_line({"role": "assistant", "content": ""}, done=True, done_reason="stop"),
]


@pytest.mark.asyncio
async def test_native_guard_resets_on_first_token_excludes_cold_load(monkeypatch):
    """Flag ON: the 0.4s cold load exceeds the 0.25s cap, but because the guard
    skips enforcement until the first token arrives (and then resets the clock),
    the stream completes with real content — no length trip."""
    monkeypatch.setattr(
        services, "get_http_client", lambda: _ColdLoadHttp(_NATIVE_LINES, _COLD_DELAY, 0.02)
    )
    service = _make_service(max_generation_seconds=_THRESHOLD)

    chunks = [
        c
        async for c in service.stream_chat_completion(
            _CREDENTIALS, _native_request(), "host", guard_from_first_token=True
        )
    ]

    reasons = _finish_reasons(chunks)
    assert "length" not in reasons, f"guard tripped despite first-token reset: {reasons}"
    assert _content_text(chunks).startswith("hello"), "no content streamed"


@pytest.mark.asyncio
async def test_native_guard_total_cap_when_flag_off(monkeypatch):
    """Control: same cold load + threshold, flag OFF. The total cap trips on the
    first token (0.4s > 0.25s) → length. Proves the flag is what excludes the
    load, not the fake."""
    monkeypatch.setattr(
        services, "get_http_client", lambda: _ColdLoadHttp(_NATIVE_LINES, _COLD_DELAY, 0.02)
    )
    service = _make_service(max_generation_seconds=_THRESHOLD)

    chunks = [
        c
        async for c in service.stream_chat_completion(
            _CREDENTIALS,
            _native_request(),
            "host",  # flag defaults False
        )
    ]

    assert "length" in _finish_reasons(chunks), "total cap should have tripped on cold load"


# --------------------------------------------------------------------------- #
# /v1 openai-compat branch parity
# --------------------------------------------------------------------------- #


class _FakeChunk:
    def __init__(self, data: dict):
        self._d = data

    def model_dump_json(self) -> str:
        return json.dumps(self._d)


class _ColdLoadOpenAIStream:
    def __init__(self, chunks: list[dict], cold_delay: float, gen_delay: float):
        self._chunks = list(chunks)
        self._cold = cold_delay
        self._gen = gen_delay
        self._first = True

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._chunks:
            raise StopAsyncIteration
        await asyncio.sleep(self._cold if self._first else self._gen)
        self._first = False
        return _FakeChunk(self._chunks.pop(0))


class _ColdLoadOpenAI:
    def __init__(self, chunks: list[dict], cold_delay: float, gen_delay: float):
        self._chunks = list(chunks)
        self._cold = cold_delay
        self._gen = gen_delay
        outer = self

        class _Completions:
            async def create(self, **kwargs):
                return _ColdLoadOpenAIStream(outer._chunks, outer._cold, outer._gen)

        class _Chat:
            completions = _Completions()

        self.chat = _Chat()


_V1_CHUNKS = [
    {"choices": [{"index": 0, "delta": {"content": "hello"}, "finish_reason": None}]},
    {"choices": [{"index": 0, "delta": {"content": " world"}, "finish_reason": None}]},
    {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
    {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}},
]


@pytest.mark.asyncio
async def test_v1_guard_resets_on_first_token_excludes_cold_load():
    """The /v1 openai-compat branch carries the same reset. Flag ON: cold load
    excluded, stream completes with content, no length trip."""
    fake = _ColdLoadOpenAI(_V1_CHUNKS, _COLD_DELAY, 0.02)
    service = _make_service(max_generation_seconds=_THRESHOLD, openai_client=fake)

    chunks = [
        c
        async for c in service.stream_chat_completion(
            _CREDENTIALS, _v1_request(), "host", guard_from_first_token=True
        )
    ]

    reasons = _finish_reasons(chunks)
    assert "length" not in reasons, f"/v1 guard tripped despite reset: {reasons}"
    assert _content_text(chunks).startswith("hello")


@pytest.mark.asyncio
async def test_v1_guard_total_cap_when_flag_off():
    """Control: /v1 branch, flag OFF, cold load > threshold → length trip."""
    fake = _ColdLoadOpenAI(_V1_CHUNKS, _COLD_DELAY, 0.02)
    service = _make_service(max_generation_seconds=_THRESHOLD, openai_client=fake)

    chunks = [c async for c in service.stream_chat_completion(_CREDENTIALS, _v1_request(), "host")]

    assert "length" in _finish_reasons(chunks)


# --------------------------------------------------------------------------- #
# is_local_request + safe default
# --------------------------------------------------------------------------- #


class _FakeReq:
    def __init__(self, host: str | None):
        self.headers = {"host": host} if host is not None else {}


def _settings_with(hosts: list[str]) -> Settings:
    """Build a Settings with local_guard_hosts forced. Settings field defaults
    bind env at class-definition time, so os.environ tweaks after import don't
    reach them — force the parsed field directly (frozen dataclass)."""
    s = Settings()
    object.__setattr__(s, "local_guard_hosts", hosts)
    return s


def test_is_local_request_empty_allowlist_is_safe_default():
    """Unset → always False: the cloud path's total cap is never weakened by
    accident. This is the property that makes the whole feature cloud-safe."""
    settings = Settings()  # LOCAL_GUARD_HOSTS unset in the test environment
    assert settings.local_guard_hosts == []
    assert is_local_request(_FakeReq("localhost:8000"), settings) is False
    assert is_local_request(_FakeReq("openai.craftshost.com"), settings) is False


def test_is_local_request_matches_configured_hosts_case_insensitively():
    settings = _settings_with(["localhost:8000", "127.0.0.1:8000"])
    assert is_local_request(_FakeReq("localhost:8000"), settings) is True
    assert is_local_request(_FakeReq("127.0.0.1:8000"), settings) is True
    # Case-insensitive.
    assert is_local_request(_FakeReq("Localhost:8000"), settings) is True


def test_is_local_request_rejects_cloud_and_unknown_hosts():
    settings = _settings_with(["localhost:8000"])
    assert is_local_request(_FakeReq("openai.craftshost.com"), settings) is False
    assert is_local_request(_FakeReq("evil.example.com"), settings) is False
    assert is_local_request(_FakeReq(None), settings) is False  # no Host header
