"""Configuration from environment variables.

No framework imports — pure dataclass reading env vars.
"""

import json
import os
from dataclasses import dataclass, field

# Default per-physical-model thinking profile table.
# Keyed by physical-model glob (first match wins, "*" is the fallback).
#   think           — Ollama /api/chat level: false | "low" | "medium" | "high"
#                     NEVER raw True (= max → runaway reasoning). The shim always
#                     sets think explicitly from a profile, removing the
#                     "unset → /v1 → full-power" footgun.
#   num_predict     — Hard total-generation ceiling (thinking + answer share it).
#                     Overrides the max_tokens=32000 Claude Code sends, which
#                     would let a thinking model generate for 10+ minutes.
#   reasoning_words — Optional soft system-prompt reasoning budget (Lever D).
#                     Gemma has no native thinking_budget; an explicit instruction
#                     is the only soft cap. Honored by gemma, harmless to others.
# See docs/anthropic-shim-thinking-edge-cases.md §3 for the full rationale.
_DEFAULT_THINKING_PROFILES: dict[str, dict] = {
    "*gemma*": {"think": "low", "num_predict": 6144, "reasoning_words": 250},
    "*composer*fable5*": {
        "think": "low",
        "num_predict": 6144,
        "reasoning_words": 250,
    },  # explicit, in case the glob above is narrowed later
    "coder14b:latest": {"think": False, "num_predict": 8192},
    "qwythos:9b": {"think": False, "num_predict": 4096},
    "qwen-haiku:4b": {"think": False, "num_predict": 2048},
    "*": {"think": False, "num_predict": 4096},  # default: safe/concise
}


def _parse_thinking_profiles(raw: str) -> dict[str, dict]:
    """Parse the `ANTHROPIC_THINKING_PROFILES` env value (JSON) into a dict.

    Accepts the JSON object keyed by physical-model glob. On any parse failure,
    or when the env var is empty, returns the empty dict — the resolver falls
    back to the in-code defaults in that case (so a malformed env never breaks
    the shim; it just loses the operator override).
    """
    if not raw or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    if not isinstance(parsed, dict):
        return {}
    # Validate each profile entry minimally; drop malformed ones rather than
    # failing the whole env. A profile is a dict with at least `think` set.
    out: dict[str, dict] = {}
    for glob, profile in parsed.items():
        if not isinstance(glob, str) or not isinstance(profile, dict):
            continue
        if "think" not in profile:
            continue
        clean = dict(profile)
        # Coerce bool-vs-str sanity: think must be bool or one of the level
        # strings. Reject raw True at parse time so a config typo can't
        # re-trigger the runaway we built this to prevent.
        think = clean["think"]
        if think is True:
            clean["think"] = "low"  # demote a typo'd true → low
        out[glob] = clean
    return out


def _parse_anthropic_model_map(raw: str) -> dict[str, str]:
    """Parse a `ANTHROPIC_MODEL_MAP` env value into a {pattern: physical_model} dict.

    Format: comma-separated `pattern:physical` pairs. Whitespace trimmed.
    Empty segments are skipped. Example:
        "claude-sonnet-*:coder14b:latest, claude-haiku-*:gemma4:12b"
    """
    out: dict[str, str] = {}
    if not raw:
        return out
    for pair in raw.split(","):
        pair = pair.strip()
        if not pair or ":" not in pair:
            continue
        pattern, physical = pair.split(":", 1)
        pattern = pattern.strip()
        physical = physical.strip()
        if pattern and physical:
            out[pattern] = physical
    return out


def _parse_extra_authorized_keys(raw: str) -> dict[str, str]:
    """Parse EXTRA_AUTHORIZED_KEYS (comma-separated "pk|sk" pairs) to a dict.

    Malformed pairs (missing half, wrong prefix shape) are dropped, not fatal —
    an operator typo must not lock out every tenant or crash startup.
    """
    out: dict[str, str] = {}
    if not raw:
        return out
    for pair in raw.split(","):
        pair = pair.strip()
        if not pair or "|" not in pair:
            continue
        pk, sk = (part.strip() for part in pair.split("|", 1))
        if pk and sk:
            out[pk] = sk
    return out


def _parse_host_allowlist(raw: str) -> list[str]:
    """Parse LOCAL_GUARD_HOSTS (comma-separated) into a lowercased, de-blanked list.

    Empty → []. Identifies direct/local callers whose streaming generation guard
    resets on the first emitted token (excluding cold model-load time) rather than
    counting from stream-open. Matched against the incoming Host header.
    """
    if not raw:
        return []
    return [h.strip().lower() for h in raw.split(",") if h.strip()]


def _parse_num_ctx_map(raw: str) -> dict[str, int]:
    """Parse a `NUM_CTX_MAP` env value into a {model: num_ctx} dict.

    Format: comma-separated ``model:num_ctx`` pairs where the model name keeps
    its own colon tag (``qwen3.5:9b:131072`` → ``{"qwen3.5:9b": 131072}``).
    The value is taken from the LAST colon segment so the model name may
    contain one; entries whose tail isn't a positive integer within the
    1..1_000_000 range are dropped, not fatal — an operator typo (extra digit)
    must never break startup or size a runner's KV cache into a GPU OOM.
    """
    out: dict[str, int] = {}
    if not raw:
        return out
    for entry in raw.split(","):
        entry = entry.strip()
        if not entry or ":" not in entry:
            continue
        model, _, value = entry.rpartition(":")
        model = model.strip()
        value = value.strip()
        if model and value.isdigit() and 0 < int(value) <= 1_000_000:
            out[model] = int(value)
    return out


def _parse_model_alias(raw: str) -> dict[str, str]:
    """Parse a `MODEL_ALIAS` env value into an {alias: target} dict.

    Format: comma-separated ``alias:target`` pairs where BOTH sides are model
    names that may each carry their own ``:tag`` — e.g.
    ``qwythos:9b:qwen3.5:9b`` → ``{"qwythos:9b": "qwen3.5:9b"}``. Because the
    separator colon is ambiguous, the split is chosen as the first colon
    position where the left side is a bare stem (no colon) or a tagged name
    (exactly one colon) AND the right side is a tagged name (exactly one
    colon) — both non-empty. Anything else is dropped, not fatal.

    Limits (by design): a bare-STEM target is not expressible (targets must
    carry a tag), and a 3-part entry always parses as ``a → b:c`` — write
    tags on both sides to avoid ambiguity. Resolution is single-level (no
    chaining), so alias cycles cannot occur.
    """
    out: dict[str, str] = {}
    if not raw:
        return out
    for entry in raw.split(","):
        entry = entry.strip()
        if not entry or entry.count(":") < 2:
            continue
        parts = entry.split(":")
        # Try each internal split point: alias = parts[:i], target = parts[i:].
        for i in range(1, len(parts)):
            alias = ":".join(parts[:i])
            target = ":".join(parts[i:])
            if not alias or not target:
                continue
            if alias.count(":") > 1 or target.count(":") != 1:
                continue
            out[alias] = target
            break
    return out


@dataclass(frozen=True)
class Settings:
    """Application settings from environment variables."""

    upstream_base_url: str = os.environ.get("UPSTREAM_BASE_URL", "http://localhost:4000/v1")
    upstream_api_key: str = os.environ.get("UPSTREAM_API_KEY", "")
    langfuse_default_host: str = os.environ.get(
        "LANGFUSE_DEFAULT_HOST", "https://cloud.langfuse.com"
    )
    # Default Langfuse project credentials. Existing /v1/chat/completions traffic
    # still takes pk/sk per-request from headers. The Anthropic shim is a trusted
    # single-client (Claude Code), so it traces using these env credentials and
    # only validates a single shared token for auth.
    langfuse_public_key: str = os.environ.get("LANGFUSE_PUBLIC_KEY", "")
    langfuse_secret_key: str = os.environ.get("LANGFUSE_SECRET_KEY", "")
    # When True, the OpenAI routes (/v1/chat/completions, /v1/embeddings,
    # /v1/responses, /v1/models, passthrough) validate per-request Langfuse
    # credentials against LANGFUSE_PUBLIC_KEY/LANGFUSE_SECRET_KEY from this env
    # and reject mismatches with 401 BEFORE any upstream generation starts — the
    # same fail-closed contract the Anthropic shim already enforces. Default off
    # preserves multi-tenant tracing (any valid-shaped key pair proxies through);
    # enable on single-tenant deployments, especially internet-exposed ones, so
    # leaked or rotated-away keys cannot drive the upstream GPU.
    require_env_credentials: bool = os.environ.get("REQUIRE_ENV_CREDENTIALS", "").lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    # Extra explicit credential pairs allowed through REQUIRE_ENV_CREDENTIALS
    # enforcement, as comma-separated "pk|sk" pairs:
    #   EXTRA_AUTHORIZED_KEYS=pk-lf-a|sk-lf-1,pk-lf-b|sk-lf-2
    # Keeps enforcement fail-closed (anything not listed is still 401) while
    # letting named tenants — e.g. the Macreo workspace tracing to its own
    # Langfuse project — through without disabling the guard. Pairs whose
    # public key matches LANGFUSE_PUBLIC_KEY are ignored (the env pair is
    # always allowed); pairs missing either half are dropped.
    extra_authorized_keys_raw: str = os.environ.get("EXTRA_AUTHORIZED_KEYS", "")
    extra_authorized_keys: dict[str, str] = field(default_factory=dict)
    # Some upstreams (notably Ollama's /v1 endpoint serving reasoning models like
    # gemma4/qwen3) stream the model's output in the non-standard `delta.reasoning`
    # field, leaving `delta.content` empty. OpenAI-compatible clients that only read
    # `content` (e.g. OpenClaw's openai-completions adapter) then see an empty
    # response and abort with stop_reason=length. When enabled, the proxy copies
    # any `reasoning` text into `content` (keeping `reasoning` too) so every client
    # sees a normal content stream. Default off to preserve tracing fidelity for
    # clients that DO distinguish reasoning from content.
    reasoning_salvage_on_empty: bool = os.environ.get(
        "REASONING_SALVAGE_ON_EMPTY", "true"
    ).lower() in ("1", "true", "yes", "on")
    reasoning_as_content: bool = os.environ.get("REASONING_AS_CONTENT", "").lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    # Many OpenAI clients default to a small `max_tokens` (50 is common). Reasoning
    # models served via Ollama (qwen3, gemma4, thinker14b) burn ~100+ tokens on
    # `<think>...</think>` before any visible output emerges, so a 50-token budget
    # truncates thinking mid-stream and the client sees an empty response. When
    # set to a positive int, the proxy injects `max_tokens=floor` when the client
    # sends none, and raises `max_tokens` to the floor when the client sends less.
    # Leave unset (or 0) to disable — clients' own budgets are then honored.
    max_tokens_floor: int | None = (
        int(v) if (v := os.environ.get("MAX_TOKENS_FLOOR", "").strip()).isdigit() else None
    )
    # When True, generic /v1/chat/completions requests that don't already specify
    # `think` are routed through Ollama's native /api/chat with think=false — the
    # only endpoint that honors it (the OpenAI-compat /v1 silently ignores
    # `think`, letting reasoning models ramble and burn the whole token budget on
    # hidden reasoning). Gives non-shim clients the same concise, fast answers the
    # Anthropic shim gets by default. Default off: existing /v1 clients keep their
    # current (reasoning-as-content) behavior unless explicitly opted in.
    chat_think_off: bool = os.environ.get("CHAT_THINK_OFF", "").lower() in (
        "1",
        "true",
        "yes",
        "on",
    )

    # When True, requests that carry tools and are on their FIRST assistant turn
    # get a short directive appended to the last user message: call a tool now,
    # don't narrate. Small reasoning-capable models (qwen3.5:9b behind OpenClaw)
    # otherwise narrate intent instead of emitting tool_calls ~half the time,
    # and the client's retry path then breaks on Ollama's array-content 400
    # (fixed separately in _ollama_native_messages). Kills the need for a
    # tool_choice=required guard the upstream stack doesn't support. Default ON;
    # set TOOL_FIRST_NUDGE=false to disable.
    tool_first_nudge: bool = os.environ.get("TOOL_FIRST_NUDGE", "true").lower() not in (
        "0",
        "false",
        "no",
        "off",
    )
    # Strip inline scaffolding tags (<thinking>/<analysis>/<reasoning>/<plan>/…)
    # that some finetunes emit into streamed content. The thinking-style blocks
    # are removed entirely; <plan> is unwrapped (tags dropped, text kept).
    # Default ON — the tags are noise for every client; set STRIP_THINKING_TAGS
    # =false to pass content through verbatim.
    strip_thinking_tags: bool = os.environ.get("STRIP_THINKING_TAGS", "true").lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    # Anthropic /v1/messages shim. When True, the proxy mounts the
    # /v1/messages, /v1/messages/count_tokens, /v1/messages/{id}, and
    # /v1/models endpoints that emit Anthropic-shape responses. This is
    # what lets Claude Code (which only speaks the Anthropic API) talk to
    # OpenAI-compatible upstreams via this proxy. Default off — the
    # existing /v1/chat/completions route is unaffected either way.
    anthropic_shim_enabled: bool = os.environ.get("ANTHROPIC_SHIM_ENABLED", "").lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    # Comma-separated `pattern:physical` pairs mapping incoming Anthropic
    # model names (which may be globs using `*`) to upstream OpenAI model
    # names. Example: "claude-sonnet-*:coder14b:latest, claude-haiku-*:gemma4:12b".
    # Parsed into anthropic_model_map below.
    anthropic_model_map_raw: str = os.environ.get("ANTHROPIC_MODEL_MAP", "")
    # Parsed view of anthropic_model_map_raw. Frozen dataclass forces us to
    # use field(default_factory=...) with a separate parse call.
    anthropic_model_map: dict[str, str] = field(default_factory=dict)
    # Fallback physical model when an incoming Anthropic model name doesn't
    # match any pattern in ANTHROPIC_MODEL_MAP.
    anthropic_default_model: str = os.environ.get("ANTHROPIC_DEFAULT_MODEL", "coder14b:latest")
    # Hard killswitch. When True, the Anthropic routes always 404 regardless
    # of anthropic_shim_enabled. Useful for emergencies without redeploy.
    anthropic_paused: bool = os.environ.get("ANTHROPIC_PAUSED", "").lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    # Emit thinking blocks (route via Ollama /v1, which exposes delta.reasoning)?
    # Default False: route via Ollama native /api/chat with think=false so the
    # model answers concisely. Thinking models left on /v1 ramble unboundedly
    # (Ollama /v1 ignores thinking budgets), filling the whole max_tokens budget
    # with reasoning — empty content, >32K-token responses, and >120s generation
    # that trips Cloudflare's 524. Set true to restore thinking blocks (with the
    # rambling/timeout risk that entails).
    anthropic_shim_think: bool = os.environ.get("ANTHROPIC_SHIM_THINK", "").lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    # Per-physical-model thinking profile table (Lever A+B+D combined).
    # JSON keyed by physical-model glob; first match wins, "*" is the fallback.
    # When the env is empty/malformed, the in-code _DEFAULT_THINKING_PROFILES
    # table applies. See docs/anthropic-shim-thinking-edge-cases.md §3.
    # Stored raw; resolved into `thinking_profiles` in __post_init__.
    anthropic_thinking_profiles_raw: str = os.environ.get("ANTHROPIC_THINKING_PROFILES", "")
    thinking_profiles: dict[str, dict] = field(default_factory=dict)
    # Wall-clock generation guard (Lever G). Abort upstream iteration if a
    # stream runs longer than this many seconds, emitting finish_reason="length"
    # + [DONE]. Default 110 stays under Cloudflare's 120s edge read timeout
    # (cloudflare-524-prompt-eval-ceiling) — the guard truncates at 110 so the
    # response still sends before a 524 — while giving a cold 30B opus load
    # (~88s before first token, see ollama-concurrency-serialization) headroom
    # to finish a turn. 0 disables.
    max_generation_seconds: float = float(os.environ.get("MAX_GENERATION_SECONDS", "110") or "110")
    # Cap on concurrent in-flight Ollama generations the proxy lets through
    # (Option B). The 12GB GPU can't hold two large models at once
    # (qwen3coder30b ~10GB + gemma4-coder ~7.8GB > 12GB), so overlapping
    # generations trigger an eviction/reload storm — concurrent requests then
    # contend for VRAM and one appears to "crash". Default 1 serializes: the
    # 2nd concurrent request queues until the 1st's generation finishes.
    # 0 disables (rely solely on Ollama's own OLLAMA_MAX_LOADED_MODELS).
    # Mirrored at the Ollama layer by OLLAMA_MAX_LOADED_MODELS=1, which also
    # protects direct-localhost callers that bypass this proxy entirely.
    ollama_concurrency: int = int(os.environ.get("OLLAMA_CONCURRENCY", "1") or "1")
    # How long a request may wait for a free Ollama generation slot before the
    # proxy answers 429 (rate_limit_error, body says how long to wait) instead
    # of hanging silently behind an in-flight 30-65s generation. Default 45s
    # keeps a queued request inside Cloudflare's ~100s edge ceiling even when
    # it eventually gets the slot. 0 = wait forever (previous behavior).
    ollama_queue_timeout: float = float(os.environ.get("OLLAMA_QUEUE_TIMEOUT", "45") or "45")
    # Comma-separated incoming Host values (e.g. "localhost:8000,127.0.0.1:8000")
    # identifying direct/local callers. For these, the streaming generation guard
    # resets on the first emitted token (so a cold ~88s model load doesn't eat
    # the budget) instead of counting from stream-open. Unset → empty → the guard
    # uses the total cap everywhere (safe default: the cloud path MUST keep the
    # total cap to stay under Cloudflare's 120s 524). Stored raw; resolved into
    # `local_guard_hosts` in __post_init__.
    local_guard_hosts_raw: str = os.environ.get("LOCAL_GUARD_HOSTS", "")
    local_guard_hosts: list[str] = field(default_factory=list)
    # Per-model default context window for Ollama requests, comma-separated
    # ``model:num_ctx`` pairs (``NUM_CTX_MAP=qwen3.5:9b:131072``). Injected as
    # options.num_ctx ONLY when the caller didn't set one — an explicit client
    # choice always wins, mirroring MAX_TOKENS_FLOOR's semantics. Lets a model
    # with no baked num_ctx (falls back to the small OLLAMA_NUM_CTX server
    # default) serve large agent prompts without a Modelfile re-bake.
    # Parsed into `num_ctx_map` in __post_init__.
    num_ctx_map_raw: str = os.environ.get("NUM_CTX_MAP", "")
    num_ctx_map: dict[str, int] = field(default_factory=dict)
    # Transition alias for renamed/retired models on the OpenAI chat path,
    # comma-separated ``alias:target`` pairs where both sides may carry their
    # own ``:tag`` (``MODEL_ALIAS=qwythos:9b:qwen3.5:9b``). The remap happens
    # BEFORE validation/routing, so clients still configured with the old name
    # keep working with zero changes; the response `model` field carries the
    # resolved target (what Ollama actually served). Parsed into
    # `model_aliases` in __post_init__.
    model_alias_raw: str = os.environ.get("MODEL_ALIAS", "")
    model_aliases: dict[str, str] = field(default_factory=dict)

    # --- Multi-upstream routing (secondary OpenAI-compatible backends) -------
    # JSON list of secondary upstreams:
    #   [{"id": "loyal", "baseUrl": "http://100.114.143.24:11435/v1",
    #     "apiKey": "<LOYAL_SIDECAR_KEY>"}]
    # A model-map entry whose physical model carries an `@id` suffix routes
    # to that upstream instead of UPSTREAM_BASE_URL. See multi_upstream.py.
    upstreams_raw: str = os.environ.get("UPSTREAMS_JSON", "")
    upstreams: dict = field(default_factory=dict)
    # Generic /v1 route map, same syntax as ANTHROPIC_MODEL_MAP plus the
    # `@upstream` suffix on the physical model:
    #   "loyal-qwen3-27b:loyal-qwen3-27b@loyal"
    upstream_model_map_raw: str = os.environ.get("UPSTREAM_MODEL_MAP", "")
    upstream_model_map: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # frozen=True blocks normal assignment, so use object.__setattr__.
        if not self.extra_authorized_keys:
            object.__setattr__(
                self,
                "extra_authorized_keys",
                _parse_extra_authorized_keys(self.extra_authorized_keys_raw),
            )
        if not self.anthropic_model_map:
            object.__setattr__(
                self,
                "anthropic_model_map",
                _parse_anthropic_model_map(self.anthropic_model_map_raw),
            )
        # Resolve thinking profiles: operator env wins, else the in-code default.
        # _parse_thinking_profiles silently drops malformed entries, so a broken
        # env never breaks the shim — the resolver's "*" default still applies.
        if not self.thinking_profiles:
            env_profiles = _parse_thinking_profiles(self.anthropic_thinking_profiles_raw)
            object.__setattr__(
                self,
                "thinking_profiles",
                env_profiles or _DEFAULT_THINKING_PROFILES,
            )
        if not self.local_guard_hosts:
            object.__setattr__(
                self,
                "local_guard_hosts",
                _parse_host_allowlist(self.local_guard_hosts_raw),
            )
        if not self.num_ctx_map:
            object.__setattr__(self, "num_ctx_map", _parse_num_ctx_map(self.num_ctx_map_raw))
        if not self.model_aliases:
            object.__setattr__(self, "model_aliases", _parse_model_alias(self.model_alias_raw))
        if not self.upstreams:
            from ..api.multi_upstream import parse_upstreams

            object.__setattr__(self, "upstreams", parse_upstreams(self.upstreams_raw))
        if not self.upstream_model_map:
            object.__setattr__(
                self,
                "upstream_model_map",
                _parse_anthropic_model_map(self.upstream_model_map_raw),
            )
