"""Vision through BOTH proxy lanes (2026-09-09 live repro).

Lane trace of the failing request: OpenAI-format body with one base64
image_url part + text, served by the proxy with "I cannot see any image
attached" while the SAME body direct to Ollama /v1 OCR'd the image. The
request carried a `think` key — the only trigger that routes
`_wants_ollama_native()` into the /api/chat lane, where
`_flatten_content_parts` reduced the image to a text placeholder. Direct
Ollama /v1 ignores the stray `think` key and serves vision natively, which
is why "identical" worked one way and not the other.

Fix: the native lane extracts data-URI images into Ollama's native
messages[].images field (tests in test_tool_first_and_content_flatten.py).
These tests pin the lane boundaries themselves:

- native lane triggers exactly on think/ollama_native (nothing else),
- the /v1 passthrough lane forwards multipart messages VERBATIM — no
  normalization may ever touch content on that lane.
"""

import json

from langfuse_openai_proxy.domain.services import _wants_ollama_native


class TestLaneSelection:
    def test_think_key_routes_native(self):
        """The failing request's lane: any explicit `think` (even False)
        routes to /api/chat — the lane whose flattening destroyed images."""
        assert _wants_ollama_native({"think": False}) is True
        assert _wants_ollama_native({"think": True}) is True

    def test_ollama_native_flag_routes_native(self):
        assert _wants_ollama_native({"ollama_native": True}) is True

    def test_everything_else_stays_on_v1_passthrough(self):
        """Ordinary OpenAI params (temperature, max_tokens, tools...) must
        NOT reroute: the /v1 lane forwards messages verbatim, and Ollama's
        OpenAI-compat layer handles image parts natively there."""
        for extra in (None, {}, {"temperature": 0.2}, {"max_tokens": 512},
                      {"tools": []}, {"ollama_native": False}):
            assert _wants_ollama_native(extra) is False, extra


class TestPassthroughLaneForwardsMultipartVerbatim:
    def _service_with_capture(self, monkeypatch):
        from langfuse_openai_proxy.domain.services import TracingService

        svc = TracingService.__new__(TracingService)
        captured: dict = {}

        class _Completions:
            @staticmethod
            async def create(**kwargs):
                captured.update(kwargs)
                # The passthrough lane reads the OpenAI SDK object shape
                # (attribute access on choices/message/usage).
                from types import SimpleNamespace as _NS

                resp = _NS(
                    choices=[_NS(message=_NS(content="ok", tool_calls=None))],
                    usage=_NS(prompt_tokens=1, completion_tokens=1, total_tokens=2),
                )
                resp.model_dump = lambda: {
                    "id": "x", "object": "chat.completion", "created": 0,
                    "model": "m",
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant", "content": "ok"}}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1,
                              "total_tokens": 2},
                }
                return resp

        class _Chat:
            completions = _Completions()

        class _OpenAI:
            chat = _Chat()

        svc._openai = _OpenAI()
        # Passthrough-lane config: chat_think_off OFF (an explicit think or a
        # deployment default would reroute to native), no floors/defaults.
        svc._chat_think_off = False
        svc._max_tokens_floor = None
        svc._num_ctx_map = {}
        svc._reasoning_as_content = False
        svc._reasoning_salvage_on_empty = False
        svc._strip_thinking_tags = True
        svc._max_generation_seconds = 0

        class _Generation:
            def update(self, *a, **k):
                pass

            def end(self):
                pass

        class _Langfuse:
            @staticmethod
            def start_observation(**kwargs):
                return _Generation()

        svc._create_langfuse = lambda *a, **k: _Langfuse()
        monkeypatch.setattr(
            "langfuse_openai_proxy.domain.services._schedule_flush", lambda lf: None
        )
        TracingService.reset_ollama_concurrency()
        return svc, captured

    async def test_multipart_messages_reach_the_v1_client_untouched(self, monkeypatch):
        """No think/ollama_native (and chat_think_off off) -> the OpenAI-compat
        client must receive the multipart message list byte-identical: array
        content with the image_url part, no flattening, no images extraction,
        no markers."""
        from langfuse_openai_proxy.domain.models import ChatRequest, Credentials

        messages = [
            {"role": "user", "content": [
                {"type": "text", "text": "ocr this"},
                {"type": "image_url",
                 "image_url": {"url": "data:image/png;base64,aGVsbG8="}},
            ]},
        ]
        svc, captured = self._service_with_capture(monkeypatch)
        out = await svc.chat_completion(
            Credentials(public_key="pk", secret_key="sk"),
            ChatRequest(model="gemma4-vision:latest", messages=messages,
                        stream=False, extra_params={"temperature": 0.1}),
            host="https://langfuse.example.com",
        )
        assert captured["messages"] == messages
        assert isinstance(captured["messages"][0]["content"], list)
        assert out["choices"][0]["message"]["content"] == "ok"

    async def test_chat_think_off_default_also_routes_native(self, monkeypatch):
        """Deployment reality (CHAT_THINK_OFF=true): even WITHOUT an explicit
        think key the request is injected think=False and routed to the
        native lane — which is exactly how a bare vision request lost its
        image on such deployments. Pins that the injection happens, so the
        native-lane image fix is what protects this configuration."""
        from langfuse_openai_proxy.domain.models import ChatRequest, Credentials

        svc, _ = self._service_with_capture(monkeypatch)
        svc._chat_think_off = True
        native_calls: list = []

        async def _fake_native(request, non_stream=True):
            native_calls.append(dict(request.extra_params or {}))
            return {
                "id": "x", "object": "chat.completion", "created": 0,
                "model": "m",
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": "ok"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1,
                          "total_tokens": 2},
            }

        svc._ollama_native_chat = _fake_native
        request = ChatRequest(model="m", messages=[{"role": "user", "content": "hi"}],
                              stream=False, extra_params=None)
        await svc.chat_completion(
            Credentials(public_key="pk", secret_key="sk"),
            request,
            host="https://langfuse.example.com",
        )
        assert request.extra_params.get("think") is False
        assert native_calls and native_calls[0].get("think") is False
