"""Array-content flattening + first-turn tool nudge (OpenClaw/qwen3.5 class A/D)."""
from langfuse_openai_proxy.domain.services import (
    _build_ollama_native_body,
    _flatten_content_parts,
    _ollama_native_messages,
)


B64 = "aGVsbG8="  # base64("hello")
PNG_URI = f"data:image/png;base64,{B64}"


class TestFlattenContentParts:
    def test_text_parts_joined(self):
        text, images = _flatten_content_parts(
            [{"type": "text", "text": "hello "}, {"type": "text", "text": "world"}]
        )
        assert text == "hello \nworld"
        assert images == []

    def test_remote_image_part_becomes_marker(self):
        """Ollama cannot fetch http(s) images: keep a VISIBLE marker, and
        never a silent drop. (Old behavior was the useless
        "[non-text part: image_url]" placeholder, which also swallowed
        data: URIs — see the data-URI tests below.)"""
        text, images = _flatten_content_parts(
            [{"type": "text", "text": "see"},
             {"type": "image_url", "image_url": {"url": "https://x/img.png"}}]
        )
        assert text == "see\n[remote image: https://x/img.png]"
        assert images == []

    def test_bare_strings_kept(self):
        assert _flatten_content_parts(["a", "b"]) == ("a\nb", [])


class TestNativeMessagesFlatten:
    def test_array_content_message_flattened(self):
        msgs = [
            {"role": "user", "content": [{"type": "text", "text": "do it"}]},
        ]
        out = _ollama_native_messages(msgs)
        assert out[0]["content"] == "do it"
        assert "images" not in out[0]  # never attach empty image lists

    def test_data_uri_image_becomes_native_images_field(self):
        """2026-09-09 live repro: an OpenAI image_url part with a data: URI
        used to flatten to "[non-text part: image_url]" — the model answered
        "I cannot see any image attached". /api/chat supports vision via the
        native messages[].images base64 list; the raw payload (prefix
        stripped) must land there."""
        msgs = [
            {"role": "user", "content": [
                {"type": "text", "text": "ocr this"},
                {"type": "image_url", "image_url": {"url": PNG_URI}},
            ]},
        ]
        out = _ollama_native_messages(msgs)
        assert out[0]["content"] == "ocr this"
        assert out[0]["images"] == [B64]

    def test_multiple_images_collected_in_order(self):
        msgs = [
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": PNG_URI}},
                {"type": "text", "text": "between"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,aGVsbG8x"}},
            ]},
        ]
        out = _ollama_native_messages(msgs)
        assert out[0]["content"] == "between"
        assert out[0]["images"] == [B64, "aGVsbG8x"]

    def test_text_order_preserved_with_images(self):
        msgs = [
            {"role": "user", "content": [
                {"type": "text", "text": "first"},
                {"type": "image_url", "image_url": {"url": PNG_URI}},
                {"type": "text", "text": "second"},
            ]},
        ]
        out = _ollama_native_messages(msgs)
        assert out[0]["content"] == "first\nsecond"
        assert out[0]["images"] == [B64]

    def test_remote_url_image_gets_marker_not_images_entry(self):
        msgs = [
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "https://h/i.png"}},
                {"type": "text", "text": "describe"},
            ]},
        ]
        out = _ollama_native_messages(msgs)
        assert out[0]["content"] == "[remote image: https://h/i.png]\ndescribe"
        assert "images" not in out[0]

    def test_non_base64_data_uri_gets_marker_not_images_entry(self):
        msgs = [
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:text/plain,hi"}},
                {"type": "text", "text": "see"},
            ]},
        ]
        out = _ollama_native_messages(msgs)
        assert out[0]["content"] == "[remote image: data:text/plain,hi]\nsee"
        assert "images" not in out[0]

    def test_empty_and_none_content_untouched(self):
        msgs = [
            {"role": "user", "content": None},
            {"role": "assistant", "content": ""},
        ]
        out = _ollama_native_messages(msgs)
        assert out[0]["content"] is None
        assert out[1]["content"] == ""
        assert "images" not in out[0]

    def test_existing_native_images_list_extended_not_replaced(self):
        msgs = [
            {"role": "user", "content": [
                {"type": "text", "text": "two"},
                {"type": "image_url", "image_url": {"url": PNG_URI}},
            ], "images": ["cHJlgw=="]},
        ]
        out = _ollama_native_messages(msgs)
        assert out[0]["images"] == ["cHJlgw==", B64]

    def test_history_resubmission_array_content_still_flattens(self):
        """The original 400 regression (Go parser rejects array content on
        resubmitted agentic history) must stay fixed: every message leaves
        the normalizer with STRING content."""
        msgs = [
            {"role": "user", "content": [{"type": "text", "text": "go"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "doing"}]},
            {"role": "user", "content": [{"type": "text", "text": "again"},
                                         {"type": "text", "text": "please"}]},
        ]
        out = _ollama_native_messages(msgs)
        assert all(isinstance(m["content"], str) for m in out)
        assert out[2]["content"] == "again\nplease"
        assert all("images" not in m for m in out)

    def test_string_content_untouched(self):
        msgs = [{"role": "user", "content": "plain"}]
        assert _ollama_native_messages(msgs) == msgs

    def test_tool_args_still_parsed(self):
        msgs = [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "t1", "function": {"name": "f", "arguments": '{"a": 1}'}}
                ],
            }
        ]
        out = _ollama_native_messages(msgs)
        assert out[0]["tool_calls"][0]["function"]["arguments"] == {"a": 1}


class TestToolFirstNudge:
    def _body(self, messages, tools=None, **extra):
        if tools is not None:
            extra["tools"] = tools
        return _build_ollama_native_body("m", messages, extra)

    def test_first_turn_with_tools_gets_nudge(self, monkeypatch):
        monkeypatch.delenv("TOOL_FIRST_NUDGE", raising=False)
        body = self._body(
            [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "find leads"},
            ],
            tools=[{"type": "function", "function": {"name": "list_leads"}}],
        )
        last = body["messages"][-1]
        assert last["role"] == "user"
        assert "MUST be a single" in last["content"]
        assert last["content"].startswith("find leads")

    def test_no_tools_no_nudge(self, monkeypatch):
        monkeypatch.delenv("TOOL_FIRST_NUDGE", raising=False)
        body = self._body([{"role": "user", "content": "hi"}])
        assert body["messages"][-1]["content"] == "hi"

    def test_after_assistant_turn_no_nudge(self, monkeypatch):
        monkeypatch.delenv("TOOL_FIRST_NUDGE", raising=False)
        body = self._body(
            [
                {"role": "user", "content": "find leads"},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": "more"},
            ],
            tools=[{"type": "function", "function": {"name": "list_leads"}}],
        )
        assert body["messages"][-1]["content"] == "more"

    def test_env_kill_switch(self, monkeypatch):
        monkeypatch.setenv("TOOL_FIRST_NUDGE", "false")
        body = self._body(
            [{"role": "user", "content": "find leads"}],
            tools=[{"type": "function", "function": {"name": "list_leads"}}],
        )
        assert body["messages"][-1]["content"] == "find leads"

    def test_nudge_applies_after_flatten(self, monkeypatch):
        """Array content must flatten BEFORE the nudge appends (string concat)."""
        monkeypatch.delenv("TOOL_FIRST_NUDGE", raising=False)
        body = self._body(
            [{"role": "user", "content": [{"type": "text", "text": "go"}]}],
            tools=[{"type": "function", "function": {"name": "go"}}],
        )
        content = body["messages"][-1]["content"]
        assert isinstance(content, str)
        assert content.startswith("go")
