"""Tests for per-request trace attribution (session/user/trace name/tags).

Attribution arrives via X-Langfuse-* headers and/or a body-level `langfuse`
object (body wins), is sanitized, stripped from upstream extra_params, and is
handed to TracingService where it wraps the root generation with the Langfuse
SDK propagate_attributes context manager.
"""

import pytest

from langfuse_openai_proxy.domain.models import merge_attribution, sanitize_attribution
from langfuse_openai_proxy.domain.services import _attribution_kwargs, _start_observation


# --- Pure parsing/sanitization ---

class TestSanitize:
    def test_full(self):
        a = sanitize_attribution(
            trace_name="openclaw", session_id="s1", user_id="u1",
            tags=["a", "b"], metadata={"k": "v"},
        )
        assert a.trace_name == "openclaw"
        assert a.tags == ("a", "b")
        assert a.metadata == {"k": "v"}

    def test_header_tags_string(self):
        assert sanitize_attribution(tags="a, b,,c").tags == ("a", "b", "c")

    def test_truncation_and_non_ascii(self):
        assert len(sanitize_attribution(trace_name="x" * 500).trace_name) == 200
        assert sanitize_attribution(user_id="café\n").user_id == "caf"

    def test_empty_returns_none(self):
        assert sanitize_attribution(trace_name="  ") is None
        assert sanitize_attribution() is None

    def test_metadata_coercion(self):
        a = sanitize_attribution(metadata={"k": 123, "": "v", "ok": "value"})
        assert a.metadata == {"ok": "value"}


class TestMerge:
    def test_body_overrides_headers(self):
        merged = merge_attribution(
            {"traceName": "hdr", "sessionId": "s-hdr", "tags": "h"},
            {"trace_name": "body", "userId": "u1"},
        )
        assert merged["trace_name"] == "body"
        assert merged["session_id"] == "s-hdr"
        assert merged["user_id"] == "u1"
        assert merged["tags"] == "h"

    def test_ignores_garbage(self):
        assert merge_attribution(None, "nope", 5) == {}


# --- Service plumbing ---

class TestServicePlumbing:
    def _attr(self):
        return sanitize_attribution(
            trace_name="t", session_id="s", user_id="u", tags=["x"]
        )

    def test_kwargs_mapping(self):
        k = _attribution_kwargs(self._attr())
        assert k == {
            "trace_name": "t", "session_id": "s",
            "user_id": "u", "tags": ["x"],
        }

    def test_none_is_noop(self):
        assert _attribution_kwargs(None) is None
        assert _attribution_kwargs(sanitize_attribution()) is None

    def test_start_observation_without_attribution(self):
        captured = {}

        class _Lf:
            def start_observation(self, **kw):
                captured.update(kw)
                return object()

        gen = _start_observation(_Lf(), None, name="n", as_type="generation")
        assert gen is not None
        assert captured["name"] == "n"


# --- HTTP surface ---

class TestHttpSurface:
    async def test_headers_and_body_parsed_and_stripped(
        self, client, auth_headers, monkeypatch
    ):
        captured = {}

        async def fake_chat(
            self, credentials, request, host, **kwargs
        ):
            captured["request"] = request
            captured["attribution"] = kwargs.get("attribution")
            return {"id": "ok", "choices": []}

        async def fake_validate(self, model):
            return None

        async def fake_slot(self, timeout):
            return None

        from langfuse_openai_proxy.domain.services import TracingService
        monkeypatch.setattr(TracingService, "chat_completion", fake_chat)
        monkeypatch.setattr(TracingService, "validate_model", fake_validate)
        monkeypatch.setattr(TracingService, "acquire_generation_slot", fake_slot)

        headers = {
            **auth_headers,
            "X-Langfuse-Trace-Name": "hdr-name",
            "X-Langfuse-Session-Id": "hdr-session",
            "X-Langfuse-User-Id": "hdr-user",
            "X-Langfuse-Tags": "openclaw,chat",
        }
        body = {
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "langfuse": {"traceName": "body-name", "metadata": {"src": "test"}},
        }
        resp = await client.post("/v1/chat/completions", headers=headers, json=body)
        assert resp.status_code == 200

        attr = captured["attribution"]
        assert attr is not None
        assert attr.trace_name == "body-name"  # body overrides header
        assert attr.session_id == "hdr-session"
        assert attr.user_id == "hdr-user"
        assert attr.tags == ("openclaw", "chat")
        assert attr.metadata == {"src": "test"}
        # `langfuse` key must NOT leak upstream as a model param
        assert "langfuse" not in (captured["request"].extra_params or {})

    async def test_absent_attribution_is_none(self, client, auth_headers, monkeypatch):
        captured = {}

        async def fake_chat(self, credentials, request, host, **kwargs):
            captured["attribution"] = kwargs.get("attribution")
            return {"id": "ok", "choices": []}

        async def fake_validate(self, model):
            return None

        async def fake_slot(self, timeout):
            return None

        from langfuse_openai_proxy.domain.services import TracingService
        monkeypatch.setattr(TracingService, "chat_completion", fake_chat)
        monkeypatch.setattr(TracingService, "validate_model", fake_validate)
        monkeypatch.setattr(TracingService, "acquire_generation_slot", fake_slot)

        resp = await client.post(
            "/v1/chat/completions",
            headers=auth_headers,
            json={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert resp.status_code == 200
        assert captured["attribution"] is None
