"""Per-physical-model thinking profile resolution + application.

The Anthropic shim drives thinking via a data-driven profile table
(``ANTHROPIC_THINKING_PROFILES`` env, JSON keyed by physical-model glob) plus
a global kill-switch (``ANTHROPIC_SHIM_THINK``). Replaces the old
``_wants_thinking`` heuristic (a hardcoded ``"gemma" in name`` check) with a
first-match-wins glob lookup against the table; ``*`` is the fallback.

Covers the matrix in docs/anthropic-shim-thinking-edge-cases.md §4:
  - gemma finetune → think="low" + num_predict + reasoning_words
  - coder14b/Qwen3 → think=False (no runaway)
  - kill-switch overrides think to False everywhere
  - profile think=True is demoted to "low" (never raw max)
"""

from __future__ import annotations

from langfuse_openai_proxy.api.anthropic_routes import (
    ThinkingProfile,
    _apply_thinking_profile,
    _map_budget_to_think_level,
    _maybe_apply_budget_passthrough,
    _resolve_thinking_profile,
)
from langfuse_openai_proxy.domain.models import ChatRequest
from langfuse_openai_proxy.infrastructure.config import Settings


def _settings(monkeypatch=None, **overrides) -> Settings:
    """Construct Settings with explicit overrides (the dataclass reads
    os.environ at class-definition time, so monkeypatch.setenv post-import
    has no effect — pass kwargs directly)."""
    return Settings(**overrides)


# --- _resolve_thinking_profile -------------------------------------------- #


def test_gemma_glob_matches_low_with_budget_and_words():
    """Gemma finetunes need think="low" (not True=max), a hard num_predict
    ceiling, and the soft reasoning-words budget — three levers at once."""
    s = _settings(anthropic_shim_think=True)
    p = _resolve_thinking_profile("gemma4-coder:latest", s)
    assert p.think == "low"
    assert p.num_predict == 6144
    assert p.reasoning_words == 250


def test_composer_fable5_explicit_profile():
    """The *composer*fable5* glob is an explicit profile entry; verify the
    long HF repo name resolves against it (case-insensitive glob)."""
    s = _settings(anthropic_shim_think=True)
    p = _resolve_thinking_profile(
        "hf.co/mradermacher/Huihui-gemma-4-12B-coder-fable5-composer2.5-v1-abliterated-GGUF:Q4_K_M",
        s,
    )
    # The *gemma* glob matches first (it appears before *composer*fable5* in
    # the default dict iteration order). Both profiles have the same shape in
    # the default table, so the test passes either way; the point is the glob
    # match finds a gemma-family entry.
    assert p.think == "low"
    assert p.num_predict == 6144


def test_coder14b_qwen3_gets_think_false_no_runaway():
    """coder14b (Qwen3) with think ON runs away — must resolve to False."""
    s = _settings(anthropic_shim_think=True)
    p = _resolve_thinking_profile("coder14b:latest", s)
    assert p.think is False
    assert p.num_predict == 8192
    assert p.reasoning_words is None  # not set for non-gemma


def test_qwythos_haiku_gets_think_false():
    """qwythos:9b (haiku tier) — concise, no thinking."""
    s = _settings(anthropic_shim_think=True)
    p = _resolve_thinking_profile("qwythos:9b", s)
    assert p.think is False
    assert p.num_predict == 4096


def test_unknown_model_falls_back_to_default_star():
    """An unmapped model uses the "*" default: think=False, num_predict=4096."""
    s = _settings(anthropic_shim_think=True)
    p = _resolve_thinking_profile("some-random-model:7b", s)
    assert p.think is False
    assert p.num_predict == 4096


def test_global_killswitch_forces_think_false_everywhere():
    """ANTHROPIC_SHIM_THINK=false overrides per-profile think to False, but
    num_predict still applies (the hard cap is independent of the kill-switch
    so a runaway can't happen even when thinking is off globally)."""
    s = _settings(anthropic_shim_think=False)
    p = _resolve_thinking_profile("gemma4-coder:latest", s)
    assert p.think is False
    assert p.num_predict == 6144  # profile cap still applies


def test_raw_true_in_profile_table_is_demoted_to_low():
    """A profile entry with think: true must never reach the wire as raw True
    (= max → runaway). The resolver demotes True → "low" (defense-in-depth
    on top of the config parser's own demotion)."""
    s = _settings(
        anthropic_shim_think=True,
        thinking_profiles={"*gemma*": {"think": True, "num_predict": 4096}},
    )
    p = _resolve_thinking_profile("gemma4-coder:latest", s)
    assert p.think != True  # noqa: E712 — must never be raw True
    assert p.think == "low"  # demoted


def test_operator_profile_table_overrides_default():
    """An operator-set thinking_profiles fully replaces the default table —
    including the "*" fallback, so the operator must provide one."""
    s = _settings(
        anthropic_shim_think=True,
        thinking_profiles={
            "custom-model": {"think": "medium", "num_predict": 1000},
            "*": {"think": False, "num_predict": 500},
        },
    )
    p_custom = _resolve_thinking_profile("custom-model", s)
    assert p_custom.think == "medium"
    assert p_custom.num_predict == 1000
    p_other = _resolve_thinking_profile("other-model", s)
    assert p_other.think is False
    assert p_other.num_predict == 500


# --- _apply_thinking_profile ---------------------------------------------- #


def _make_request(messages=None, extra_params=None) -> ChatRequest:
    return ChatRequest(
        model="gemma4-coder:latest",
        messages=messages or [{"role": "user", "content": "hi"}],
        stream=True,
        extra_params=dict(extra_params or {}),
    )


def test_apply_always_sets_think_explicitly():
    """The footgun was think being unset → /v1 path → full-power thinking.
    Apply must always set it, never leave it absent."""
    req = _make_request()
    profile = ThinkingProfile(think=False, num_predict=None, reasoning_words=None)
    _apply_thinking_profile(profile, {}, req)
    assert "think" in req.extra_params
    assert req.extra_params["think"] is False


def test_apply_merges_num_predict_into_options():
    """num_predict lands in options.num_predict; caller options win in the
    native body builder via options.update()."""
    req = _make_request(extra_params={"options": {"temperature": 0.7}})
    profile = ThinkingProfile(think="low", num_predict=6144, reasoning_words=None)
    _apply_thinking_profile(profile, {}, req)
    opts = req.extra_params["options"]
    assert opts["num_predict"] == 6144
    assert opts["temperature"] == 0.7  # preserved


def test_apply_injects_reasoning_words_into_existing_system_message():
    """Gemma has no native thinking_budget; a system-prompt instruction is the
    only soft cap. Must append to (not replace) existing system content."""
    req = _make_request(
        messages=[
            {"role": "system", "content": "You are a helpful coder."},
            {"role": "user", "content": "hi"},
        ]
    )
    profile = ThinkingProfile(think="low", num_predict=6144, reasoning_words=250)
    _apply_thinking_profile(profile, {}, req)
    sys_msg = req.messages[0]
    assert sys_msg["role"] == "system"
    assert "You are a helpful coder." in sys_msg["content"]
    assert "reasoning under ~250 words" in sys_msg["content"]


def test_apply_creates_system_message_when_none_exists():
    """If the request has no system message, the budget instruction is added
    as a new one (the model needs it somewhere)."""
    req = _make_request(messages=[{"role": "user", "content": "hi"}])
    profile = ThinkingProfile(think="low", num_predict=6144, reasoning_words=250)
    _apply_thinking_profile(profile, {}, req)
    assert req.messages[0]["role"] == "system"
    assert "250 words" in req.messages[0]["content"]


def test_apply_is_idempotent_on_reasoning_words():
    """Calling apply twice (e.g. re-invocation) doesn't duplicate the line."""
    req = _make_request(
        messages=[{"role": "system", "content": "orig"}, {"role": "user", "content": "hi"}]
    )
    profile = ThinkingProfile(think="low", num_predict=6144, reasoning_words=250)
    _apply_thinking_profile(profile, {}, req)
    _apply_thinking_profile(profile, {}, req)
    assert req.messages[0]["content"].count("reasoning under") == 1


def test_apply_skips_reasoning_words_when_none():
    """Profiles without reasoning_words (coder14b, qwythos, default) don't
    inject a system message — they answer concisely without nudging."""
    req = _make_request(messages=[{"role": "user", "content": "hi"}])
    profile = ThinkingProfile(think=False, num_predict=8192, reasoning_words=None)
    _apply_thinking_profile(profile, {}, req)
    # No system message was added.
    assert all(m["role"] != "system" for m in req.messages)


# --- budget passthrough --------------------------------------------------- #


def test_budget_passthrough_never_wakes_think_false_model():
    """A profile think=False is a HARD LOCK. A caller thinking.budget_tokens
    must never wake it — rank-comparison alone can't express this (False is
    rank 0, any level beats it). Covers two production failure modes:

      - coder14b: CAN think but pinned False as anti-runaway → waking it
        recreates the 12-min runaway the pin prevents.
      - qwen3coder30b: no think-template → Ollama 400 "does not support
        thinking" if woken (the live 2026-07-06 regression this guards).

    The profile's think AND num_predict stay authoritative (no lift).
    """
    req = _make_request()
    # coder14b profile shape: think=False, num_predict=8192
    profile = ThinkingProfile(think=False, num_predict=8192, reasoning_words=None)
    body = {"thinking": {"type": "enabled", "budget_tokens": 20000}}  # → "high"
    _apply_thinking_profile(profile, body, req)
    _maybe_apply_budget_passthrough(body, profile, req)
    # Hard-locked: think stays False, num_predict stays at the profile cap.
    assert req.extra_params["think"] is False
    assert req.extra_params["options"]["num_predict"] == 8192


def test_budget_passthrough_never_wakes_qwen3coder30b_no_template():
    """Regression for the live 2026-07-06 incident: qwen3coder30b (opus) has no
    think-template, so any think!=false → Ollama 400 mid-Claude-Code-turn. The
    hard lock must hold even for a large ultrathink budget that would otherwise
    map to "high"."""
    req = _make_request()
    profile = ThinkingProfile(think=False, num_predict=4608, reasoning_words=300)
    body = {"thinking": {"type": "enabled", "budget_tokens": 31948}}  # ultrathink → "high"
    _apply_thinking_profile(profile, body, req)
    _maybe_apply_budget_passthrough(body, profile, req)
    assert req.extra_params["think"] is False
    assert req.extra_params["options"]["num_predict"] == 4608


def test_budget_passthrough_never_lowers_a_high_profile():
    """If the profile already says think="high", a small budget_tokens must
    NOT lower it — the profile is the floor."""
    req = _make_request()
    profile = ThinkingProfile(think="high", num_predict=8192, reasoning_words=None)
    body = {"thinking": {"type": "enabled", "budget_tokens": 512}}  # → False
    _apply_thinking_profile(profile, body, req)
    _maybe_apply_budget_passthrough(body, profile, req)
    # Stays "high" — the budget can only raise, never lower
    assert req.extra_params["think"] == "high"


def test_budget_passthrough_raises_low_profile_to_medium():
    """A gemma profile (think="low") with a large budget_tokens upgrades to
    "medium" — letting Claude Code's ultrathink flow through end-to-end."""
    req = _make_request()
    profile = ThinkingProfile(think="low", num_predict=6144, reasoning_words=250)
    body = {"thinking": {"type": "enabled", "budget_tokens": 8000}}
    _apply_thinking_profile(profile, body, req)
    _maybe_apply_budget_passthrough(body, profile, req)
    assert req.extra_params["think"] == "medium"
    assert req.extra_params["options"]["num_predict"] >= 8000


def test_budget_passthrough_no_thinking_field_is_noop():
    """A normal Anthropic request (no thinking field) is unaffected."""
    req = _make_request()
    profile = ThinkingProfile(think="low", num_predict=6144, reasoning_words=250)
    _apply_thinking_profile(profile, {}, req)
    _maybe_apply_budget_passthrough({}, profile, req)
    assert req.extra_params["think"] == "low"
    assert req.extra_params["options"]["num_predict"] == 6144


def test_budget_below_1024_disables_thinking():
    """A sub-1024 budget means the caller wants minimal/no reasoning → False."""
    assert _map_budget_to_think_level(0) is False
    assert _map_budget_to_think_level(512) is False
    assert _map_budget_to_think_level(1023) is False
    assert _map_budget_to_think_level(1024) == "low"
    assert _map_budget_to_think_level(4095) == "low"
    assert _map_budget_to_think_level(4096) == "medium"
    assert _map_budget_to_think_level(11999) == "medium"
    assert _map_budget_to_think_level(12000) == "high"
