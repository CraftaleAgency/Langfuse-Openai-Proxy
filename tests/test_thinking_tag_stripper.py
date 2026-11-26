"""Tests for _ThinkingTagStripper — strips inline scaffolding tags (the
<thinking>/<analysis>/<reasoning>/<plan> blocks some finetunes emit into
streamed content) across chunk boundaries.

Think-style blocks are removed entirely; <plan> is unwrapped (tags dropped,
text kept). The stripper is stateful because Ollama streams content
token-by-token, so a tag can be split across many feed() calls.
"""

from __future__ import annotations

from langfuse_openai_proxy.domain.services import (
    _strip_thinking_tags,
    _ThinkingTagStripper,
)


def _feed_by_char(text: str) -> str:
    """Feed the text one character at a time, then flush — emulates streaming."""
    s = _ThinkingTagStripper()
    out = []
    for ch in text:
        out.append(s.feed(ch))
    out.append(s.flush())
    return "".join(out)


# --- block removal ---------------------------------------------------------- #


def test_thinking_block_removed_entirely():
    src = "before <thinking>secret reasoning here</thinking> after"
    assert _strip_thinking_tags(src) == "before  after"


def test_analysis_and_reasoning_and_think_removed():
    src = (
        "ok <analysis>drop me</analysis> mid <reasoning>and me</reasoning> end <think>too</think>."
    )
    out = _strip_thinking_tags(src)
    assert "drop me" not in out
    assert "and me" not in out
    assert "too" not in out
    assert out.startswith("ok")
    assert out.endswith("end .")  # 'end ' + '.' (the <think> block gone)


def test_malformed_closer_no_chevron():
    """Observed in the wild: gemma emits '</thinking' with no closing >."""
    src = "intro <thinking>the user wants X</thinking\n\n<plan>do it</plan>"
    out = _strip_thinking_tags(src)
    assert "the user wants X" not in out
    assert "<thinking" not in out
    assert "do it" in out  # plan content preserved
    assert "<plan>" not in out


# --- unwrap ----------------------------------------------------------------- #


def test_plan_unwrapped_content_kept():
    src = "lead-in <plan>step one\nstep two</plan> tail"
    out = _strip_thinking_tags(src)
    assert "step one\nstep two" in out
    assert "<plan>" not in out
    assert "</plan" not in out
    assert out.startswith("lead-in")
    assert out.endswith("tail") or out.rstrip().endswith("tail")


def test_plan_then_text():
    src = "<plan>the plan</plan> then more"
    out = _strip_thinking_tags(src)
    assert "the plan" in out
    assert "then more" in out
    assert "<plan>" not in out


# --- passthrough ------------------------------------------------------------ #


def test_no_tags_unchanged():
    src = "just a normal response with a <div> and a < b comparison"
    assert _strip_thinking_tags(src) == src


def test_empty_and_short():
    assert _strip_thinking_tags("") == ""
    assert _strip_thinking_tags("hi") == "hi"


def test_tag_with_attributes_and_case():
    src = "x <Thinking type='deep'>hidden</Thinking> y"
    out = _strip_thinking_tags(src)
    assert "hidden" not in out
    assert out.startswith("x")
    assert out.rstrip().endswith("y")


# --- streaming equivalence -------------------------------------------------- #


def test_streaming_by_char_matches_batch():
    """The stateful per-char feed must remove the same tags/content as one-shot.

    Whitespace at chunk boundaries can differ slightly (the tail-buffer holds
    back a few chars), so compare on tag-stripped, whitespace-collapsed text
    plus the functional properties — not raw byte equality.
    """
    import re

    def norm(s: str) -> str:
        return re.sub(r"\s+", " ", s).strip()

    src = (
        "I'll check each file.\n\n"
        "<thinking>\nThe user wants me to update all of them.\n</thinking\n\n"
        "<plan>\nExplore all files under src/components.\n</plan>\n"
        "That's the approach."
    )
    assert norm(_feed_by_char(src)) == norm(_strip_thinking_tags(src))
    # And the content is what we expect: intro + plan text, no thinking text.
    out = _strip_thinking_tags(src)
    assert "I'll check each file." in out
    assert "Explore all files under src/components." in out
    assert "The user wants me to update all of them." not in out
    assert "That's the approach." in out


def test_truncated_closer_dropped_at_flush():
    """Model started '</...' but hit max_tokens before finishing the closer.
    Mid-stream it's held back; at flush the incomplete closer must be dropped,
    not emitted as a stray '</' artifact. (Observed live on opus.)"""
    s = _ThinkingTagStripper()
    out = []
    out.append(s.feed("<plan>refactor step one: extract helpers</"))  # truncated closer
    out.append(s.flush())
    result = "".join(out)
    assert result == "refactor step one: extract helpers"
    assert "</" not in result


def test_unterminated_thinking_block_dropped_at_flush():
    """An opener with no closer before stream-end is dropped (muted at flush)."""
    s = _ThinkingTagStripper()
    assert s.feed("intro <thinking>and then...") == "intro "
    assert s.flush() == ""  # never closed → discarded


def test_held_back_tail_released_on_flush():
    """A trailing fragment that might be an opener is held then emitted."""
    s = _ThinkingTagStripper()
    out = []
    out.append(s.feed("hello world <thin"))  # '<thin' could be '<thinking'
    out.append(s.flush())  # no '>' came → it's plain text
    result = "".join(out)
    assert result == "hello world <thin"


# --- real captured opus output ---------------------------------------------- #


def test_real_captured_opus_output():
    """The exact 817-char output from the 55s opus turn that prompted this fix."""
    captured = (
        "I’ll check each file in the `src/components` folder, identify what "
        "needs updating, and then outline a clean implementation approach.\n\n"
        "<thinking>\n"
        'The user wants me to "update all of them," so I need to look at '
        "every file under `src/components`. I'll use one Explore agent with "
        "three specific tasks.\n"
        "</thinking\n\n"
        "<plan>\n"
        "Explore all files under `src/components` to find what needs updating, "
        "then implement a three-step refresh: keep existing functions, add "
        "newer ones as needed, and remove any that are no longer used.\n"
        "</plan>"
    )
    out = _strip_thinking_tags(captured)
    # Thinking block gone entirely.
    assert "Explore agent with" not in out
    assert "<thinking" not in out
    # Plan content preserved, tags gone.
    assert "three-step refresh" in out
    assert "keep existing functions" in out
    assert "<plan>" not in out
    assert "</plan" not in out
    # Original intro kept.
    assert "I’ll check each file" in out


# --- gemma4 channel sentinels ---------------------------------------------- #
# The composer2.5 finetune emits <|channel|> / <|end|> as output-channel
# markers; Ollama's gemma4 parser leaks them as literal text into content
# (observed live as "<channel|>I'll update one phrase..."). They are single
# sentinels, not paired blocks — delete the marker, keep the surrounding text
# (the visible answer rides after the final-channel marker). Stripping them
# also stops the markers being fed back into .Response on the next turn,
# which corrupts the model's view of its own history.


def test_channel_marker_live_leak_form():
    """Exact form from the captured opus transcript: '<channel|>' (one pipe)."""
    src = "<channel|>I'll update one phrase in the schema line."
    out = _strip_thinking_tags(src)
    assert out == "I'll update one phrase in the schema line."
    assert "<channel" not in out


def test_channel_marker_full_pipe_form():
    src = "lead <|channel|>final answer here"
    out = _strip_thinking_tags(src)
    assert out == "lead final answer here"
    assert "<|channel" not in out


def test_end_marker_dropped():
    src = "the answer<|end|>"
    assert _strip_thinking_tags(src) == "the answer"
    src2 = "a<end|>b"
    assert _strip_thinking_tags(src2) == "ab"


def test_channel_marker_between_sentences():
    src = "First sentence. <|channel|> Second sentence."
    out = _strip_thinking_tags(src)
    assert out == "First sentence.  Second sentence."
    assert "channel" not in out


def test_channel_inside_plan_unwrapped():
    """A channel sentinel inside a <plan> block: drop the marker, keep text."""
    src = "<plan><|channel|>step one<|end|> step two</plan>"
    out = _strip_thinking_tags(src)
    assert "step one" in out
    assert "step two" in out
    assert "<|channel" not in out
    assert "<|end" not in out
    assert "<plan>" not in out


def test_channel_marker_streaming_by_char():
    """Channel markers split across per-char feed() chunks must be removed."""
    src = "intro <|channel|>visible answer<|end|>"
    assert _feed_by_char(src) == "intro visible answer"


def test_channel_marker_no_pipes_streaming_by_char():
    """Pipe-less sentinels are NOT stripped. '<channel>'/'<end>' matched the
    plain word END inside Odysseus's mail delimiter <<<END>>>, corrupting the
    closer to <<>> (2026-11-25); a pipe on at least one side is required."""
    assert _feed_by_char("a<channel>b") == "a<channel>b"
    assert _feed_by_char("a<end>b") == "a<end>b"


def test_mail_delimiter_triple_end_untouched():
    """Regression (2026-11-25): Odysseus mail bodies close with <<<END>>>; the
    old regex ate the inner <END> and the validator rejected the reply."""
    src = "Here is your answer.\n<<<END>>>"
    out = _strip_thinking_tags(src)
    assert out == src
    assert "<<<END>>>" in out


# --- gemma4 tool_response sentinels ---------------------------------------- #
# The nudge-forced collapsed turns on Odysseus leaked <|tool_response|> as
# literal text into chat (2026-11-26). Same treatment as channel sentinels:
# drop the marker, keep the surrounding text.


def test_tool_response_marker_dropped():
    src = "a<|tool_response|>b"
    assert _strip_thinking_tags(src) == "ab"


def test_tool_response_marker_pipe_variants():
    assert _strip_thinking_tags("x<tool_response|>y") == "xy"
    assert _strip_thinking_tags("x<|tool_response>y") == "xy"


def test_tool_response_plain_form_kept():
    """No pipes, no strip — same rule as channel/end (mail-delimiter lesson)."""
    assert _strip_thinking_tags("a<tool_response>b") == "a<tool_response>b"


def test_tool_response_marker_streaming_by_char():
    src = "intro <|tool_response|>visible answer"
    assert _feed_by_char(src) == "intro visible answer"


# --- echoed <system-reminder> blocks --------------------------------------- #
# Claude Code injects them as conversation metadata; thinker14b on the
# claude-local lane sometimes regurgitated the whole block (skills list) as
# its reply to a bare 'hi' (2026-11-26). Never legitimate assistant content:
# strip tags + inner text, like thinking blocks.


def test_echoed_system_reminder_stripped_entirely():
    src = (
        "<system-reminder>\nAn attached file may provide extra context.\n"
        "- skill one\n- skill two\n</system-reminder>\nHello! How can I help?"
    )
    assert _strip_thinking_tags(src) == "\nHello! How can I help?"


def test_echoed_system_reminder_alone_leaves_empty():
    src = "<system-reminder>skills: a, b, c</system-reminder>"
    assert _strip_thinking_tags(src) == ""


def test_echoed_system_reminder_streaming_by_char():
    src = "<system-reminder>list of skills here</system-reminder>visible answer"
    assert _feed_by_char(src) == "visible answer"


def test_unclosed_system_reminder_swallows_rest():
    """Model echoes the opener but never closes it: mute to end-of-stream
    (same contract as an unclosed <thinking> block)."""
    s = _ThinkingTagStripper()
    out = s.feed("answer<system-reminder>skills and more text that never ends")
    out += s.flush()
    assert out == "answer"


def test_truncated_channel_marker_dropped_at_flush():
    """Model started '<|channel' but hit max_tokens mid-marker. Held mid-stream,
    then dropped at flush — no stray '<|' artifact."""
    s = _ThinkingTagStripper()
    out = []
    out.append(s.feed("the answer<|chan"))  # truncated sentinel
    out.append(s.flush())
    result = "".join(out)
    assert result == "the answer"
    assert "<|" not in result
    assert "<chan" not in result


def test_short_channel_prefix_released_as_text_at_flush():
    """A bare '<c' tail (could be '<code>', not '<channel') is too ambiguous to
    drop — released as literal text. Only '<|…' or '<chan'+ (>=4) get dropped."""
    s = _ThinkingTagStripper()
    out = []
    out.append(s.feed("text <c"))
    out.append(s.flush())
    assert "".join(out) == "text <c"


def test_real_captured_channel_leak_transcript():
    """Reconstructed fragment of the live failing opus turn: a coherent answer
    preceded by its leaked final-channel marker, plus a trailing <|end|>."""
    captured = (
        "<channel|>I'll update one phrase in the middle of the schema line — "
        "replacing two Supabase schema files with two Supabase schemas "
        "(public and quiz).<|end|>"
    )
    out = _strip_thinking_tags(captured)
    assert out.startswith("I'll update one phrase")
    assert "(public and quiz)" in out
    assert "<channel" not in out
    assert "<|end" not in out
