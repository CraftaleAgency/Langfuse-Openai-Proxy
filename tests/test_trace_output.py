"""Tests for the trace-output helpers that make tool-call turns visible and
streaming tool-call accumulation.

Tool-call turns have no text content (the call IS the deliverable), so the
Langfuse `output` field would record them as empty without _trace_output
appending a `[tool_call: name(args)]` summary. _accumulate_tool_call
reconstructs a full call from the per-index streaming deltas OpenAI emits.
"""

from __future__ import annotations

from langfuse_openai_proxy.domain.services import (
    _accumulate_tool_call,
    _trace_output,
)

# --- _trace_output ---------------------------------------------------------- #


def test_trace_output_empty_when_nothing():
    assert _trace_output("", {}) == ""


def test_trace_output_content_only_passthrough():
    assert _trace_output("hello world", {}) == "hello world"


def test_trace_output_tool_only():
    out = _trace_output("", {0: {"name": "get_weather", "arguments": '{"city":"Tokyo"}'}})
    assert out == '[tool_call: get_weather({"city": "Tokyo"})]'


def test_trace_output_content_plus_tool():
    out = _trace_output("answering", {0: {"name": "read_file", "arguments": '{"path":"a.txt"}'}})
    assert out == 'answering\n[tool_call: read_file({"path": "a.txt"})]'


def test_trace_output_multiple_tools_sorted_by_index():
    out = _trace_output(
        "",
        {
            1: {"name": "second", "arguments": '{"x":2}'},
            0: {"name": "first", "arguments": '{"x":1}'},
        },
    )
    # index 0 before index 1
    assert out.index("first") < out.index("second")


def test_trace_output_normalizes_and_keeps_raw_on_bad_json():
    # valid JSON args are normalized (spacing canonicalized)
    out = _trace_output("", {0: {"name": "f", "arguments": '{ "a" : 1 }'}})
    assert out == '[tool_call: f({"a": 1})]'
    # unparseable fragment is kept verbatim (mid-stream partial), paren still appended
    out2 = _trace_output("", {0: {"name": "f", "arguments": '{"city": "Tok'}})
    assert out2 == '[tool_call: f({"city": "Tok)]'


def test_trace_output_empty_args():
    out = _trace_output("", {0: {"name": "list_files", "arguments": ""}})
    assert out == "[tool_call: list_files()]"


# --- _accumulate_tool_call -------------------------------------------------- #


def test_accumulate_name_then_argument_fragments():
    """OpenAI streams a tool call across chunks: name first, args in pieces."""
    store: dict = {}
    _accumulate_tool_call(
        store, [{"index": 0, "function": {"name": "get_weather", "arguments": ""}}]
    )
    _accumulate_tool_call(store, [{"index": 0, "function": {"arguments": '{"city":'}}])
    _accumulate_tool_call(store, [{"index": 0, "function": {"arguments": ' "Tokyo"}'}}])
    assert store == {0: {"name": "get_weather", "arguments": '{"city": "Tokyo"}'}}


def test_accumulate_multiple_indices_kept_separate():
    store: dict = {}
    _accumulate_tool_call(store, [{"index": 0, "function": {"name": "a", "arguments": "{}"}}])
    _accumulate_tool_call(store, [{"index": 1, "function": {"name": "b", "arguments": "{}"}}])
    assert set(store.keys()) == {0, 1}
    assert store[0]["name"] == "a"
    assert store[1]["name"] == "b"


def test_accumulate_ignores_non_dict_entries():
    store: dict = {}
    _accumulate_tool_call(store, ["junk", None, {"index": 0, "function": {"name": "ok"}}])  # type: ignore[arg-type]
    assert store == {0: {"name": "ok", "arguments": ""}}


def test_accumulate_complete_tool_call_single_shot():
    """Non-streamed (complete) tool_calls also accumulate cleanly."""
    store: dict = {}
    _accumulate_tool_call(
        store,
        [{"index": 0, "function": {"name": "read_file", "arguments": '{"path":"x"}'}}],
    )
    assert store[0]["name"] == "read_file"
    assert store[0]["arguments"] == '{"path":"x"}'
