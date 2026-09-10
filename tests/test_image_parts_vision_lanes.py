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


class TestDataUriMimeGate:
    """S1/S3: only data:image/*;base64 URIs may feed the images field."""

    def test_pdf_data_uri_gets_marker_not_images(self):
        from langfuse_openai_proxy.domain.services import _ollama_native_messages

        msgs = [{"role": "user", "content": [
            {"type": "image_url",
             "image_url": {"url": "data:application/pdf;base64,aGVsbG8="}},
            {"type": "text", "text": "see"},
        ]}]
        out = _ollama_native_messages(msgs)
        assert "[remote image: data:application/pdf;base64,...]" in out[0]["content"].replace("aGVsbG8=", "...")
        assert out[0]["content"].startswith("[remote image: data:application/pdf")
        assert "images" not in out[0]

    def test_name_param_containing_base64_does_not_count(self):
        from langfuse_openai_proxy.domain.services import _ollama_native_messages

        msgs = [{"role": "user", "content": [
            {"type": "image_url",
             "image_url": {"url": "data:text/plain;name=base64.txt,aGk="}},
            {"type": "text", "text": "see"},
        ]}]
        out = _ollama_native_messages(msgs)
        assert "images" not in out[0]
        assert "[remote image: data:text/plain;name=base64.txt,aGk=]" == \
            out[0]["content"].split("\n")[0]

    def test_uppercase_data_uri_still_extracts(self):
        """S3: case-insensitive data:/;BASE64 matching."""
        from langfuse_openai_proxy.domain.services import _ollama_native_messages

        msgs = [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "DATA:image/png;BASE64,aGVsbG8="}},
        ]}]
        out = _ollama_native_messages(msgs)
        assert out[0]["images"] == ["aGVsbG8="]


class TestRemoteMarkerCap:
    def test_long_remote_url_marker_capped_at_256(self):
        from langfuse_openai_proxy.domain.services import _flatten_content_parts

        long_url = "https://h/" + "x" * 600
        text, images = _flatten_content_parts(
            [{"type": "image_url", "image_url": {"url": long_url}}]
        )
        assert images == []
        assert text.startswith("[remote image: https://h/")
        # marker = "[remote image: " + 256-char capped display + "]"
        assert len(text) == len("[remote image: ]") + 256
        assert text.endswith("...]")

    def test_short_url_marker_unchanged(self):
        from langfuse_openai_proxy.domain.services import _flatten_content_parts

        text, _ = _flatten_content_parts(
            [{"type": "image_url", "image_url": {"url": "https://h/i.png"}}]
        )
        assert text == "[remote image: https://h/i.png]"


class TestNativeImagesLastOnly:
    """W1: NATIVE_IMAGES_LAST_ONLY strips images from every message except
    the last user one (agentic loops resubmit full history; without this
    every round re-uploads every historical image). Default OFF."""

    B64 = "aGVsbG8="
    URI = "data:image/png;base64," + B64

    def _history(self):
        return [
            {"role": "user", "content": [
                {"type": "text", "text": "first"},
                {"type": "image_url", "image_url": {"url": self.URI}},
            ]},
            {"role": "assistant", "content": "saw it"},
            {"role": "user", "content": [
                {"type": "text", "text": "second"},
                {"type": "image_url", "image_url": {"url": self.URI}},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,aGVsbG8x"}},
            ]},
        ]

    def test_default_off_keeps_all_history_images(self, monkeypatch):
        monkeypatch.delenv("NATIVE_IMAGES_LAST_ONLY", raising=False)
        from langfuse_openai_proxy.domain.services import _ollama_native_messages

        out = _ollama_native_messages(self._history())
        assert out[0]["images"] == [self.B64]
        assert out[2]["images"] == [self.B64, "aGVsbG8x"]

    def test_last_only_keeps_exactly_the_last_user_images(self, monkeypatch):
        monkeypatch.setenv("NATIVE_IMAGES_LAST_ONLY", "true")
        from langfuse_openai_proxy.domain.services import _ollama_native_messages

        history = self._history()
        out = _ollama_native_messages(history)
        assert "images" not in out[0]  # historical image stripped
        assert "images" not in out[1]
        assert out[2]["images"] == [self.B64, "aGVsbG8x"]  # last user intact
        # Text content survives everywhere; caller input never mutated.
        assert out[0]["content"] == "first"
        assert "images" not in history[0]

    def test_last_only_no_user_message_strips_everything(self, monkeypatch):
        monkeypatch.setenv("NATIVE_IMAGES_LAST_ONLY", "1")
        from langfuse_openai_proxy.domain.services import _ollama_native_messages

        out = _ollama_native_messages([
            {"role": "system", "content": "sys"},
            {"role": "assistant", "content": [
                {"type": "image_url", "image_url": {"url": self.URI}},
                {"type": "text", "text": "hi"},
            ]},
        ])
        assert out[1]["content"] == "hi"
        assert "images" not in out[1]
