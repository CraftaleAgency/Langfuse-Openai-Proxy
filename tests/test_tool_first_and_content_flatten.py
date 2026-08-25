"""Array-content flattening + first-turn tool nudge (OpenClaw/qwen3.5 class A/D)."""
from langfuse_openai_proxy.domain.services import (
    _build_ollama_native_body,
    _flatten_content_parts,
    _ollama_native_messages,
)


class TestFlattenContentParts:
    def test_text_parts_joined(self):
        assert (
            _flatten_content_parts(
                [{"type": "text", "text": "hello "}, {"type": "text", "text": "world"}]
            )
            == "hello \nworld"
        )

    def test_image_part_becomes_marker(self):
        out = _flatten_content_parts(
            [{"type": "text", "text": "see"}, {"type": "image_url", "image_url": {"url": "x"}}]
        )
        assert out == "see\n[non-text part: image_url]"

    def test_bare_strings_kept(self):
        assert _flatten_content_parts(["a", "b"]) == "a\nb"


class TestNativeMessagesFlatten:
    def test_array_content_message_flattened(self):
        msgs = [
            {"role": "user", "content": [{"type": "text", "text": "do it"}]},
        ]
        out = _ollama_native_messages(msgs)
        assert out[0]["content"] == "do it"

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
