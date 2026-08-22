"""Tests for NUM_CTX_MAP, MODEL_ALIAS, and upstream 400 surfacing.

Born from the 2026-08-22 openclaw incident on openai.craftshost.com:

1. Agent payloads (big prompt + big tool schemas) exceeded the runner's
   context. Ollama answered a clear 400 exceed_context_size_error, but the
   proxy let openai.BadRequestError escape as an unhandled exception → the
   client saw 500 (non-stream) or an aborted chunked response that
   Cloudflare rendered as 520 (stream).
2. The fix lane serves qwen3.5:9b, whose Modelfile has no baked num_ctx —
   without NUM_CTX_MAP it falls back to the small server default and large
   prompts fail again. NUM_CTX_MAP injects options.num_ctx when the caller
   didn't set one.
3. openclaw is still configured for qwythos:9b; MODEL_ALIAS remaps it to
   qwen3.5:9b server-side so the client needs zero changes.
"""

from __future__ import annotations

import json

import httpx
import pytest
from openai import BadRequestError

from langfuse_openai_proxy.api.dependencies import get_settings, get_tracing_service
from langfuse_openai_proxy.domain.errors import UpstreamError
from langfuse_openai_proxy.domain.services import (
    TracingService,
    _apply_num_ctx_default,
    _extract_upstream_error_message,
)
from langfuse_openai_proxy.infrastructure.config import (
    Settings,
    _parse_model_alias,
    _parse_num_ctx_map,
)

_CREDENTIALS = type("Creds", (), {"public_key": "pk", "secret_key": "sk"})()


# --- Config parsing --------------------------------------------------------- #


def test_parse_num_ctx_map_tagged_model():
    """A tagged model name keeps its colon; the trailing int is the value."""
    assert _parse_num_ctx_map("qwen3.5:9b:131072") == {"qwen3.5:9b": 131072}


def test_parse_num_ctx_map_multiple_entries():
    assert _parse_num_ctx_map("qwen3.5:9b:131072, coder14b:8192") == {
        "qwen3.5:9b": 131072,
        "coder14b": 8192,
    }


def test_parse_num_ctx_map_drops_invalid():
    """Non-numeric / zero values and empty segments are dropped, not fatal."""
    assert _parse_num_ctx_map("qwen3.5:9b:big, x:0, , y:-8, ok:4096") == {"ok": 4096}


def test_parse_num_ctx_map_empty():
    assert _parse_num_ctx_map("") == {}


def test_parse_model_alias_both_tagged():
    assert _parse_model_alias("qwythos:9b:qwen3.5:9b") == {"qwythos:9b": "qwen3.5:9b"}


def test_parse_model_alias_bare_left_side():
    """A bare alias stem also splits at the first valid position."""
    assert _parse_model_alias("qwythos:qwen3.5:9b") == {"qwythos": "qwen3.5:9b"}


def test_parse_model_alias_multiple_entries():
    assert _parse_model_alias("a:1b:x:2b, c:d:e:f") == {"a:1b": "x:2b", "c:d": "e:f"}


def test_parse_model_alias_drops_malformed():
    """Fewer than two colons can't be an alias:target pair — dropped."""
    assert _parse_model_alias("qwythos:9b, qwen3.5:9b, , only") == {}


def test_settings_parse_fields():
    s = Settings(
        num_ctx_map_raw="qwen3.5:9b:131072", model_alias_raw="qwythos:9b:qwen3.5:9b"
    )
    assert s.num_ctx_map == {"qwen3.5:9b": 131072}
    assert s.model_aliases == {"qwythos:9b": "qwen3.5:9b"}


# --- num_ctx default injection ---------------------------------------------- #


def test_num_ctx_injected_when_missing():
    out = _apply_num_ctx_default("qwen3.5:9b", {"temperature": 0.5}, {"qwen3.5:9b": 131072})
    assert out["options"]["num_ctx"] == 131072
    assert out["temperature"] == 0.5


def test_num_ctx_respects_caller_options():
    """Client-set options.num_ctx always wins — this is a default, not a floor."""
    out = _apply_num_ctx_default(
        "qwen3.5:9b", {"options": {"num_ctx": 8192}}, {"qwen3.5:9b": 131072}
    )
    assert out["options"]["num_ctx"] == 8192


def test_num_ctx_respects_bare_param():
    """A bare top-level num_ctx is caller intent — normalized into options
    (where downstream paths actually read it) and the map default defers."""
    out = _apply_num_ctx_default(
        "qwen3.5:9b", {"num_ctx": 4096}, {"qwen3.5:9b": 131072}
    )
    assert out["options"]["num_ctx"] == 4096
    # bare key consumed, not forwarded uselessly
    assert "num_ctx" not in out


def test_num_ctx_map_value_cap():
    """Absurd values (extra digit) are dropped at parse time."""
    assert _parse_num_ctx_map("qwen3.5:9b:1310720, ok:4096") == {"ok": 4096}


def test_num_ctx_no_map_noop():
    out = _apply_num_ctx_default("qwen3.5:9b", {"temperature": 1}, None)
    assert out == {"temperature": 1}


def test_num_ctx_model_not_in_map_noop():
    out = _apply_num_ctx_default("other:9b", {}, {"qwen3.5:9b": 131072})
    assert out == {}


def test_num_ctx_does_not_mutate_input():
    src = {"options": {"temperature": 1}}
    out = _apply_num_ctx_default("qwen3.5:9b", src, {"qwen3.5:9b": 131072})
    assert src == {"options": {"temperature": 1}}
    assert out["options"]["num_ctx"] == 131072
    assert out["options"]["temperature"] == 1


# --- Fakes ------------------------------------------------------------------ #


class _RecGen:
    def update(self, **kwargs):
        pass

    def end(self):
        pass


class _FakeStream:
    def __init__(self, chunks):
        self._chunks = chunks

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._chunks:
            raise StopAsyncIteration
        return self._chunks.pop(0)


class _FakeCompletion:
    """Minimal non-stream response for chat_completion()."""

    def __init__(self):
        msg = type("M", (), {"content": "ok", "tool_calls": None})()
        self.choices = [type("C", (), {"message": msg})()]
        self.usage = type("U", (), {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2})()

    def model_dump(self):
        return {"id": "x", "model": "m", "choices": [{"message": {"content": "ok"}}]}


class _CapturingOpenAI:
    """Captures create() kwargs; optionally raises on call.

    Returns a stream-shaped object when stream=True is requested (the
    streaming path iterates it) and a completion-shaped object otherwise
    (the non-stream path reads .choices[0].message / .usage).
    """

    def __init__(self, chunks=None, raise_exc=None):
        self.captured_kwargs = None
        self.calls = 0
        self._chunks = chunks or []
        self._raise = raise_exc

        class _Completions:
            async def create(inner_self, **kwargs):
                self.calls += 1
                self.captured_kwargs = kwargs
                if self._raise is not None:
                    raise self._raise
                if kwargs.get("stream"):
                    return _FakeStream(list(self._chunks))
                return _FakeCompletion()

        class _Chat:
            completions = _Completions()

        self.chat = _Chat()


def _make_service(openai_client, **kwargs):
    def langfuse_factory(public_key, secret_key, host):
        class _Lf:
            def start_observation(self, **kw):
                return _RecGen()

            def flush(self):
                pass

        return _Lf()

    return TracingService(
        langfuse_client_factory=langfuse_factory,
        openai_client=openai_client,
        upstream_base_url="http://upstream/v1",
        upstream_api_key="",
        **kwargs,
    )


def _request(extra_params, model="qwen3.5:9b"):
    return type(
        "Req",
        (),
        {
            "model": model,
            "messages": [{"role": "user", "content": "hi"}],
            "extra_params": extra_params,
        },
    )()


def _make_bad_request(inner_msg: str) -> BadRequestError:
    """Build a real BadRequestError with Ollama's double-encoded error body."""
    body = {
        "error": {
            "message": json.dumps(
                {"error": {"code": 400, "message": inner_msg, "type": "exceed_context_size_error"}}
            ),
            "type": "invalid_request_error",
        }
    }
    req = httpx.Request("POST", "http://upstream/v1/chat/completions")
    resp = httpx.Response(400, json=body, request=req)
    return BadRequestError("Error code: 400", response=resp, body=body)


# --- Upstream 400 surfacing ------------------------------------------------- #


def test_extract_message_decodes_ollama_double_encoded_body():
    e = _make_bad_request("request (24851 tokens) exceeds the available context size (16384)")
    assert (
        _extract_upstream_error_message(e)
        == "request (24851 tokens) exceeds the available context size (16384)"
    )


@pytest.mark.asyncio
async def test_chat_completion_converts_bad_request_to_upstream_400():
    """Non-stream: openai.BadRequestError → UpstreamError(400) with inner msg."""
    inner = "request (24851 tokens) exceeds the available context size (16384)"
    svc = _make_service(_CapturingOpenAI(raise_exc=_make_bad_request(inner)))
    with pytest.raises(UpstreamError) as ei:
        await svc.chat_completion(_CREDENTIALS, _request({}), "host")
    assert ei.value.status_code == 400
    assert inner in ei.value.message


@pytest.mark.asyncio
async def test_open_v1_stream_converts_bad_request_to_upstream_400():
    """Pre-open path (routes) converts the same way — before SSE headers."""
    inner = "request (135531 tokens) exceeds the available context size (131072)"
    svc = _make_service(_CapturingOpenAI(raise_exc=_make_bad_request(inner)))
    with pytest.raises(UpstreamError) as ei:
        await svc.open_v1_stream(_request({}))
    assert ei.value.status_code == 400
    assert inner in ei.value.message


@pytest.mark.asyncio
async def test_open_v1_stream_returns_none_for_native_routing():
    """Requests with explicit think route native; the route then passes
    preopened=None and the generator opens its own native stream."""
    svc = _make_service(_CapturingOpenAI())
    assert await svc.open_v1_stream(_request({"think": False})) is None


@pytest.mark.asyncio
async def test_open_v1_stream_injects_num_ctx():
    """NUM_CTX_MAP default reaches the upstream /v1 call."""
    fake = _CapturingOpenAI()
    svc = _make_service(fake, num_ctx_map={"qwen3.5:9b": 131072})
    await svc.open_v1_stream(_request({}))
    assert fake.captured_kwargs["extra_body"]["options"]["num_ctx"] == 131072


@pytest.mark.asyncio
async def test_chat_completion_injects_num_ctx():
    """Non-stream path also carries the NUM_CTX_MAP default upstream."""
    fake = _CapturingOpenAI()
    svc = _make_service(fake, num_ctx_map={"qwen3.5:9b": 131072})
    await svc.chat_completion(_CREDENTIALS, _request({}), "host")
    assert fake.captured_kwargs["extra_body"]["options"]["num_ctx"] == 131072


@pytest.mark.asyncio
async def test_stream_generator_uses_preopened_stream():
    """The generator consumes the route-opened stream instead of re-calling."""
    marker = _FakeStream([])
    fake = _CapturingOpenAI()
    svc = _make_service(fake, num_ctx_map={"qwen3.5:9b": 131072})

    async for _ in svc.stream_chat_completion(
        _CREDENTIALS, _request({}), "host", preopened_stream=marker
    ):
        pass

    assert fake.calls == 0  # pre-opened stream consumed; no second create()


# --- Route level ------------------------------------------------------------ #


class _FakeRouteService:
    def __init__(self):
        self.chat_requests = []
        self.preopened_for = []
        self.preopened_return = _FakeStream([])
        self.stream_seen_preopened = None

    async def validate_model(self, model):
        self.validated_model = model

    async def acquire_generation_slot(self, timeout):
        return None

    async def chat_completion(self, credentials, request, host, **kw):
        self.chat_requests.append(request)
        return {
            "id": "chatcmpl-test",
            "model": request.model,
            "choices": [{"index": 0, "message": {"content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }

    async def open_v1_stream(self, request, apply_max_tokens_floor=True):
        self.preopened_for.append(request)
        return self.preopened_return

    async def stream_chat_completion(
        self, credentials, request, host, *, preopened_stream=None, **kw
    ):
        self.stream_seen_preopened = preopened_stream
        yield 'data: {"choices": [{"delta": {"content": "ok"}}]}\n\n'
        yield "data: [DONE]\n\n"


def _override_deps(app, service, settings):
    app.dependency_overrides[get_tracing_service] = lambda: service
    app.dependency_overrides[get_settings] = lambda: settings


@pytest.mark.asyncio
async def test_route_alias_remaps_model_before_routing(client, app, auth_headers):
    """qwythos:9b in the request body reaches the service as qwen3.5:9b."""
    settings = Settings(model_alias_raw="qwythos:9b:qwen3.5:9b")
    svc = _FakeRouteService()
    _override_deps(app, svc, settings)

    resp = await client.post(
        "/v1/chat/completions",
        headers=auth_headers,
        json={"model": "qwythos:9b", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert resp.status_code == 200
    assert svc.validated_model == "qwen3.5:9b"
    assert svc.chat_requests[0].model == "qwen3.5:9b"
    # Response model field shows the RESOLVED target.
    assert resp.json()["model"] == "qwen3.5:9b"


@pytest.mark.asyncio
async def test_route_alias_leaves_unknown_models_alone(client, app, auth_headers):
    settings = Settings(model_alias_raw="qwythos:9b:qwen3.5:9b")
    svc = _FakeRouteService()
    _override_deps(app, svc, settings)

    resp = await client.post(
        "/v1/chat/completions",
        headers=auth_headers,
        json={"model": "gemma4-coder:latest", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert resp.status_code == 200
    assert svc.chat_requests[0].model == "gemma4-coder:latest"


@pytest.mark.asyncio
async def test_route_stream_uses_preopened_stream(client, app, auth_headers):
    settings = Settings()
    svc = _FakeRouteService()
    _override_deps(app, svc, settings)

    resp = await client.post(
        "/v1/chat/completions",
        headers=auth_headers,
        json={
            "model": "qwen3.5:9b",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        },
    )
    assert resp.status_code == 200
    assert svc.stream_seen_preopened is svc.preopened_return


@pytest.mark.asyncio
async def test_route_alias_applies_to_stream_requests(client, app, auth_headers):
    """Streaming alias: the pre-open and the generator both see the target."""
    settings = Settings(model_alias_raw="qwythos:9b:qwen3.5:9b")
    svc = _FakeRouteService()
    _override_deps(app, svc, settings)

    resp = await client.post(
        "/v1/chat/completions",
        headers=auth_headers,
        json={
            "model": "qwythos:9b",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        },
    )
    assert resp.status_code == 200
    assert svc.validated_model == "qwen3.5:9b"
    assert svc.preopened_for[0].model == "qwen3.5:9b"


@pytest.mark.asyncio
async def test_route_stream_upstream_400_is_real_http_400(client, app, auth_headers):
    """The incident case: streaming request whose payload exceeds the runner
    context must answer HTTP 400 JSON, not abort the chunked stream."""

    class _BoomService(_FakeRouteService):
        async def open_v1_stream(self, request, apply_max_tokens_floor=True):
            raise UpstreamError(
                "ollama /v1 400: request (24851 tokens) exceeds the available "
                "context size (16384)",
                status_code=400,
            )

    _override_deps(app, _BoomService(), Settings())
    resp = await client.post(
        "/v1/chat/completions",
        headers=auth_headers,
        json={
            "model": "qwythos:9b",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        },
    )
    assert resp.status_code == 400
    body = resp.json()
    assert body["error"]["type"] == "invalid_request_error"
    assert "exceeds the available context size" in body["error"]["message"]
