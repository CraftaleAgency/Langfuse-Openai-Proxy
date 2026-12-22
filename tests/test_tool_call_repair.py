"""Repair of concatenated tool calls (`{...}{...}`) from small models."""
import json

import pytest

from langfuse_openai_proxy.domain.anthropic_translator import (
    openai_to_anthropic_response,
    openai_to_anthropic_stream,
    split_tool_args,
)

A = '{"file_path":"/a"}'
B = '{"file_path":"/b"}'


class TestSplit:
    def test_single_object_untouched(self):
        assert split_tool_args(A) == [A]

    def test_two_objects_split_verbatim(self):
        assert split_tool_args(A + B) == [A, B]

    def test_whitespace_between_objects(self):
        assert split_tool_args(f"{A}\n {B} ") == [A, B]

    @pytest.mark.parametrize("raw", ["", "  ", "{bad", A + "{bad", "[1][2]", "1 2"])
    def test_unrepairable_passes_through(self, raw):
        assert split_tool_args(raw) == [raw]


def test_non_stream_splits_into_two_tool_use_blocks():
    resp = {"choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [
        {"id": "toolu_1", "function": {"name": "Read", "arguments": A + B}}]}}]}
    blocks = openai_to_anthropic_response(resp, "m")["content"]
    assert [b["name"] for b in blocks] == ["Read", "Read"]
    assert [b["input"] for b in blocks] == [json.loads(A), json.loads(B)]
    assert len({b["id"] for b in blocks}) == 2


@pytest.mark.asyncio
async def test_stream_splits_into_two_tool_use_blocks():
    async def chunks():
        yield {"choices": [{"delta": {"tool_calls": [
            {"index": 0, "id": "toolu_1", "function": {"name": "Read", "arguments": A}}]}}]}
        yield {"choices": [{"delta": {"tool_calls": [
            {"index": 0, "function": {"arguments": B}}]}, "finish_reason": "tool_calls"}]}

    events = []
    async for evt in openai_to_anthropic_stream(chunks(), "m", "msg_1"):
        if not evt:
            continue
        name, data = evt.strip().split("\n", 1)
        events.append((name[7:], json.loads(data[6:])))

    starts = [e for n, e in events if n == "content_block_start"]
    assert [s["content_block"]["name"] for s in starts] == ["Read", "Read"]
    assert len({s["content_block"]["id"] for s in starts}) == 2
    args: dict[int, str] = {}
    for n, e in events:
        if n == "content_block_delta" and e["delta"]["type"] == "input_json_delta":
            args[e["index"]] = args.get(e["index"], "") + e["delta"]["partial_json"]
    assert [json.loads(args[s["index"]]) for s in starts] == [json.loads(A), json.loads(B)]
    stops = sorted(e["index"] for n, e in events if n == "content_block_stop")
    assert stops == sorted(s["index"] for s in starts)
    assert [e for n, e in events if n == "message_delta"][0]["delta"]["stop_reason"] == "tool_use"
