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
