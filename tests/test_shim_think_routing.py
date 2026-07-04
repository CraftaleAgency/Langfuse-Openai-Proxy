"""Per-physical-model think routing in the Anthropic shim.

Gemma finetunes need the thinking channel ON (they ramble incoherently without
it — [[composer-think-false-was-coherence-killer]]). Everything else, notably
Qwen3 coder14b, must get think=False: with it on, Qwen3 fills the whole
max_tokens budget with reasoning and a trivial turn takes 10–12 minutes.
"""

from __future__ import annotations

from types import SimpleNamespace

from langfuse_openai_proxy.api.anthropic_routes import _wants_thinking


def _settings(think: bool) -> SimpleNamespace:
    return SimpleNamespace(anthropic_shim_think=think)


def test_gemma_family_gets_thinking_when_enabled():
    assert _wants_thinking("gemma4-coder:latest", _settings(True)) is True
    assert (
        _wants_thinking(
            "hf.co/mradermacher/Huihui-gemma-4-12B-coder-fable5-composer2.5-v1-abliterated-GGUF:Q4_K_M",
            _settings(True),
        )
        is True
    )


def test_non_gemma_models_never_gets_thinking():
    # coder14b (Qwen3) with think ON runs away — must be False.
    assert _wants_thinking("coder14b:latest", _settings(True)) is False
    assert _wants_thinking("qwythos:9b", _settings(True)) is False
    assert _wants_thinking("qwen3:14b", _settings(True)) is False


def test_global_disable_overrides_gemma():
    """ANTHROPIC_SHIM_THINK=false disables thinking everywhere, incl. gemma."""
    assert _wants_thinking("gemma4-coder:latest", _settings(False)) is False
    assert _wants_thinking("coder14b:latest", _settings(False)) is False


def test_case_insensitive_and_empty():
    assert _wants_thinking("GEMMA4:12b", _settings(True)) is True
    assert _wants_thinking("", _settings(True)) is False
    assert _wants_thinking(None, _settings(True)) is False  # type: ignore[arg-type]
