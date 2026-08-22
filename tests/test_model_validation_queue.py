"""Fast-fail behaviors driven by the MaCreo production report (2026-08-16):

1. Unknown model → immediate 404 (not_found_error), checked against a
   TTL-cached Ollama /api/tags catalog BEFORE queueing on the generation
   semaphore. Previously an unknown name queued silently behind an in-flight
   30-65s generation and then surfaced as a 500 — clients saw an "infinite
   hang".
2. Queue full → 429 (rate_limit_error) whose message says how long to wait,
   instead of waiting forever (OLLAMA_QUEUE_TIMEOUT).
3. /v1/models lists bare aliases (fast-nt alongside fast-nt:latest).
4. Fail-open: an unreachable catalog never blocks generation.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest

from langfuse_openai_proxy.domain import services
from langfuse_openai_proxy.domain.errors import UpstreamError
from langfuse_openai_proxy.domain.models import ChatRequest

_CREDENTIALS = type("Creds", (), {"public_key": "pk", "secret_key": "sk"})()


class _RecGen:
    def update(self, **kwargs):
        pass

    def end(self):
        pass


def _make_service(ollama_concurrency: int = 1) -> services.TracingService:
    def langfuse_factory(public_key, secret_key, host):
        class _Lf:
            def start_observation(self, **kwargs):
                return _RecGen()

            def flush(self):
                pass

        return _Lf()

    return services.TracingService(
        langfuse_client_factory=langfuse_factory,
        openai_client=None,
        upstream_base_url="http://ollama:11434/v1",
        upstream_api_key="",
        reasoning_as_content=False,
        strip_thinking_tags=False,
        ollama_concurrency=ollama_concurrency,
    )


class _TagsHttp:
    """Fake httpx client serving /api/tags with a fixed model list."""

    def __init__(self, names: list[str] | None):
        self._names = names
        self.calls = 0

    async def get(self, url, timeout=None):
        self.calls += 1
        if self._names is None:
            raise httpx.ConnectError("simulated ollama down")
        payload = {"models": [{"name": n} for n in self._names]}
        # A request must be attached or Response.raise_for_status() itself raises.
        return httpx.Response(200, json=payload, request=httpx.Request("GET", url))


def _install_tags(monkeypatch, names: list[str] | None) -> _TagsHttp:
    services.reset_model_catalog()
    fake = _TagsHttp(names)
    monkeypatch.setattr(services, "get_http_client", lambda: fake)
    return fake


# --------------------------------------------------------------------------- #
# validate_model — immediate 404 on unknown, catalog TTL, fail-open
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_validate_model_unknown_raises_404(monkeypatch):
    _install_tags(monkeypatch, ["fast-nt:latest", "gemma4:12b"])
    service = _make_service()
    with pytest.raises(UpstreamError) as ei:
        await service.validate_model("zzz-nonexistent")
    assert ei.value.status_code == 404


@pytest.mark.asyncio
async def test_validate_model_accepts_bare_stem_and_tagged(monkeypatch):
    fake = _install_tags(monkeypatch, ["fast-nt:latest"])
    service = _make_service()
    await service.validate_model("fast-nt")        # bare alias
    await service.validate_model("fast-nt:latest")  # fully qualified
    assert fake.calls == 1, "catalog should be fetched once and cached"


@pytest.mark.asyncio
async def test_validate_model_fails_open_when_catalog_unreachable(monkeypatch):
    fake = _install_tags(monkeypatch, None)
    service = _make_service()
    await service.validate_model("anything")  # no raise — Ollama will 404 itself
    await service.validate_model("anything")  # cached failure — no second hit
    assert fake.calls == 1


@pytest.mark.asyncio
async def test_catalog_ttl_refetches_after_expiry(monkeypatch):
    fake = _install_tags(monkeypatch, ["a:latest"])
    service = _make_service()
    await service.validate_model("a")
    # Force expiry without sleeping: rewind the cached timestamp.
    key = services._ollama_native_base_url("http://ollama:11434/v1")
    stamp, names = services._model_catalog_cache[key]
    services._model_catalog_cache[key] = (stamp - services._MODEL_CATALOG_TTL_SECONDS, names)
    await service.validate_model("a")
    assert fake.calls == 2


# --------------------------------------------------------------------------- #
# acquire_generation_slot — queue timeout → 429 with wait instruction in body
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_slot_timeout_raises_429(monkeypatch):
    _install_tags(monkeypatch, ["fast-nt:latest"])
    services.TracingService.reset_ollama_concurrency()
    service = _make_service(ollama_concurrency=1)
    assert type(service)._ollama_concurrency_sem is not None

    slot = await service.acquire_generation_slot(timeout=10)
    assert slot is not None
    with pytest.raises(UpstreamError) as ei:
        await service.acquire_generation_slot(timeout=0.05)
    assert ei.value.status_code == 429
    assert "wait" in ei.value.message.lower()
    slot.release()


@pytest.mark.asyncio
async def test_slot_none_when_limiting_disabled(monkeypatch):
    _install_tags(monkeypatch, ["fast-nt:latest"])
    services.TracingService.reset_ollama_concurrency()
    service = _make_service(ollama_concurrency=0)
    assert await service.acquire_generation_slot(timeout=10) is None


@pytest.mark.asyncio
async def test_slot_release_is_idempotent(monkeypatch):
    _install_tags(monkeypatch, ["fast-nt:latest"])
    services.TracingService.reset_ollama_concurrency()
    service = _make_service(ollama_concurrency=1)
    slot = await service.acquire_generation_slot(timeout=1)
    slot.release()
    slot.release()  # must not raise / over-release
    # Semaphore must be free again: a new acquire succeeds immediately.
    new_slot = await asyncio.wait_for(
        service.acquire_generation_slot(timeout=0.5), timeout=1
    )
    assert new_slot is not None
    new_slot.release()


@pytest.mark.asyncio
async def test_slot_released_when_handed_to_generator_that_errors(monkeypatch):
    """Route-level acquire → generator raises → slot must be free after."""
    _install_tags(monkeypatch, ["qwythos:9b"])
    services.TracingService.reset_ollama_concurrency()

    class _BoomHttp:
        async def stream(self, method, url, **kwargs):
            raise httpx.ConnectError("down")
            yield  # pragma: no cover

    monkeypatch.setattr(services, "get_http_client", lambda: _BoomHttp())
    service = _make_service(ollama_concurrency=1)
    slot = await service.acquire_generation_slot(timeout=1)
    req = ChatRequest(
        model="qwythos:9b",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        extra_params={"think": False},
    )
    with pytest.raises(Exception):
        async for _ in service.stream_chat_completion(_CREDENTIALS, req, "host", acquired_slot=slot):
            pass
    # A fresh acquire must succeed promptly — no leaked slot.
    fresh = await asyncio.wait_for(service.acquire_generation_slot(timeout=0.5), timeout=1)
    assert fresh is not None
    fresh.release()


# --------------------------------------------------------------------------- #
# /v1/models — bare aliases advertised
# --------------------------------------------------------------------------- #


class _FakeModels:
    class _Model:
        def __init__(self, mid):
            self.id = mid
            self.owned_by = "library"
            self.created = 1
            self.object = "model"

    class _List:
        def __init__(self, ids):
            self.data = [_FakeModels._Model(i) for i in ids]

        def model_dump(self):
            return {
                "object": "list",
                "data": [
                    {"id": m.id, "owned_by": m.owned_by, "created": m.created, "object": m.object}
                    for m in self.data
                ],
            }


@pytest.mark.asyncio
async def test_models_route_adds_bare_aliases(monkeypatch):
    from langfuse_openai_proxy.api import routes as routes_mod

    class _FakeOpenAI:
        class models:
            @staticmethod
            async def list():
                return _FakeModels._List(["fast-nt:latest", "gemma4:12b", "plain"])

    monkeypatch.setattr(routes_mod, "create_openai_client", lambda *a, **k: _FakeOpenAI())

    # Drive the route function directly with a stub Request/Settings.
    class _Req:
        query_params = {}

    settings = type(
        "S",
        (),
        {
            "upstream_base_url": "http://ollama:11434/v1",
            "upstream_api_key": "",
            "require_env_credentials": False,
            "langfuse_public_key": "",
            "langfuse_secret_key": "",
            "model_aliases": {},
        },
    )()

    from langfuse_openai_proxy.api.routes import list_models

    result = await list_models(
        request=_Req(),
        authorization="Bearer pk|sk",
        x_langfuse_public_key=None,
        settings=settings,
    )
    ids = [m["id"] for m in result["data"]]
    assert "fast-nt" in ids and "fast-nt:latest" in ids
    assert "gemma4" in ids and "gemma4:12b" in ids
    # A name without a tag contributes no duplicate.
    assert ids.count("plain") == 1
    assert len(ids) == 5
