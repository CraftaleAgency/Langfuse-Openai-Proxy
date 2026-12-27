"""Anthropic Messages API shim routes.

Mounts /v1/messages, /v1/messages/count_tokens, and /v1/messages/{id} that
speak the Anthropic wire format Claude Code expects, translating to/from
the OpenAI Chat Completions format our TracingService already serves.

Auth model: Claude Code sends a single token (x-api-key or Bearer). We
validate it against LANGFUSE_SECRET_KEY from env, then trace using the
env's LANGFUSE_PUBLIC_KEY + LANGFUSE_SECRET_KEY. This is a trusted
single-client route — not multi-tenant like /v1/chat/completions.
"""

import contextlib
import fnmatch
import json
import logging
import os
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from ..domain.anthropic_translator import (
    anthropic_to_openai,
    estimate_tokens_anthropic,
    openai_to_anthropic_response,
    openai_to_anthropic_stream,
)
from ..domain.models import ChatRequest, Credentials, parse_combined_credentials
from ..domain.services import TracingService
from ..infrastructure.config import Settings
from ..infrastructure.langfuse_client import create_langfuse_client
from ..infrastructure.openai_client import create_openai_client
from .dependencies import get_settings, is_local_request

logger = logging.getLogger("uvicorn.error")
_SHIM_DEBUG = os.environ.get("ANTHROPIC_SHIM_DEBUG", "").lower() in ("1", "true", "yes")

router = APIRouter(prefix="/v1", tags=["anthropic"])


def _extract_anthropic_token(authorization: str | None, x_api_key: str | None) -> str | None:
    """Pull the single shared token from either accepted header."""
    if x_api_key:
        return x_api_key.strip()
    if authorization:
        stripped = authorization.removeprefix("Bearer ").strip()
        return stripped or None
    return None


def _resolve_anthropic_credentials(token: str | None, settings: Settings) -> Credentials:
    """Validate the caller's token and return Langfuse Credentials for tracing.

    Accepts the same credential formats as the OpenAI chat path so Claude Code
    can use the combined pk|sk pair as its single credential:
      - bare secret key: `sk-lf-...`
      - combined pair (any order, any separator): `sk-lf-...,pk-lf-...`,
        `pk-lf-...|sk-lf-...`, concatenated, etc. (shared parser).

    The secret key must match env LANGFUSE_SECRET_KEY (fail closed). The public
    key is taken from the token when present, else the env default. Tracing
    uses the resolved pk/sk so the caller's traffic lands in its Langfuse
    project — giving per-client traceability from Claude Code.
    """
    if not settings.langfuse_secret_key:
        # Misconfigured deployment — fail closed rather than allowing unauthenticated access.
        raise HTTPException(503, "Anthropic shim not configured: LANGFUSE_SECRET_KEY missing")
    if not token:
        raise HTTPException(401, "invalid api key")
    raw = token.removeprefix("Bearer ").strip()
    creds = parse_combined_credentials(raw)
    if creds is None:
        # Bare token with no recognized pk+sk pair → treat as the secret key.
        creds = Credentials(public_key=settings.langfuse_public_key, secret_key=raw)
    if creds.secret_key != settings.langfuse_secret_key:
        raise HTTPException(401, "invalid api key")
    if not creds.public_key:
        creds = Credentials(public_key=settings.langfuse_public_key, secret_key=creds.secret_key)
    return creds


def _build_tracing_service(settings: Settings) -> TracingService:
    """Per-request TracingService with max_tokens_floor DISABLED.

    Anthropic clients always send explicit max_tokens per spec, so the floor
    that protects OpenAI clients from default-50 budgets must not apply here.

    reasoning_as_content is FORCED False here even if the global setting is on.
    That remap copies delta.reasoning into delta.content for OpenAI-only clients
    that don't read the reasoning field — but our anthropic_translator consumes
    delta.reasoning directly to emit Anthropic thinking blocks. With the remap
    on, every reasoning chunk carries BOTH fields and the translator emits
    interleaved thinking+text blocks (thinking→text→thinking), violating the
    Anthropic invariant that all thinking blocks must precede text. The
    translator owns reasoning handling on this path.
    """
    return TracingService(
        langfuse_client_factory=create_langfuse_client,
        openai_client=create_openai_client(settings.upstream_base_url, settings.upstream_api_key),
        upstream_base_url=settings.upstream_base_url,
        upstream_api_key=settings.upstream_api_key,
        reasoning_as_content=False,
        max_tokens_floor=None,
        # Per-model context defaults (NUM_CTX_MAP) apply here too: Claude Code
        # system prompts + tool manifests are exactly the large payloads the
        # map exists for, and the shim's physical models (qwen3.5:9b ...) have
        # no baked num_ctx.
        num_ctx_map=settings.num_ctx_map,
        max_generation_seconds=settings.max_generation_seconds,
    )


def _resolve_physical_model(anthropic_model: str, settings: Settings) -> str:
    """Map an incoming Anthropic model name to its physical upstream model.

    Tries exact match first, then glob (`claude-sonnet-*`), then falls back
    to ANTHROPIC_DEFAULT_MODEL.
    """
    model_map = settings.anthropic_model_map
    if anthropic_model in model_map:
        return model_map[anthropic_model]

    # Glob match: pattern uses trailing `*`.
    for pattern, physical in model_map.items():
        if pattern.endswith("*") and anthropic_model.startswith(pattern[:-1]):
            return physical

    return settings.anthropic_default_model


@dataclass(frozen=True)
class ThinkingProfile:
    """Per-physical-model thinking/budget profile.

    think           — Ollama level: False | "low" | "medium" | "high". Never raw
                      True (= max → runaway).
    num_predict     — Hard total-generation ceiling (overrides max_tokens).
    reasoning_words — Optional soft system-prompt reasoning budget (Lever D).
                      None → no instruction injected.
    """

    think: bool | str
    num_predict: int | None
    reasoning_words: int | None


def _resolve_thinking_profile(physical_model: str, settings: Settings) -> ThinkingProfile:
    """Glob-match the physical model against the profile table; first match wins.

    Operator env (ANTHROPIC_THINKING_PROFILES) overrides the in-code default
    table. The "*" key is the safe default fallback. The global kill-switch
    (ANTHROPIC_SHIM_THINK=false) forces think=False everywhere, ignoring
    per-profile think values — num_predict still applies as a hard ceiling.
    """
    profiles = settings.thinking_profiles
    name = physical_model or ""
    matched: dict | None = None
    # fnmatch is case-insensitive on case-insensitive filesystems; lowercase
    # both sides for deterministic matching against the model-map globs
    # (which use the same style as ANTHROPIC_MODEL_MAP).
    for glob, profile in profiles.items():
        if glob == "*":
            continue  # only used if no specific match
        if fnmatch.fnmatch(name, glob) or fnmatch.fnmatch(name.lower(), glob.lower()):
            matched = profile
            break
    if matched is None:
        matched = profiles.get("*") or {"think": False, "num_predict": 4096}

    think = matched.get("think", False)
    num_predict = matched.get("num_predict")
    reasoning_words = matched.get("reasoning_words")

    # Global kill-switch: ANTHROPIC_SHIM_THINK=false forces think=False
    # everywhere, ignoring the per-profile think level. num_predict still
    # applies as a hard ceiling so a runaway can't happen even when the
    # operator turns thinking off globally.
    if not settings.anthropic_shim_think:
        think = False

    # Defense-in-depth: never let True (raw max) survive to the wire.
    if think is True:
        think = "low"

    return ThinkingProfile(
        think=think,
        num_predict=int(num_predict) if num_predict is not None else None,
        reasoning_words=int(reasoning_words) if reasoning_words is not None else None,
    )


def _apply_thinking_profile(
    profile: ThinkingProfile,
    body: dict[str, Any],
    chat_request: ChatRequest,
) -> None:
    """Mutate chat_request.extra_params in place per the resolved profile.

    - `think` is ALWAYS set explicitly (removes the unset→/v1→full-power
      footgun that caused the gemma runaway). Any explicit think value routes
      native (/api/chat), so delta.reasoning surfaces as Anthropic thinking
      blocks.
    - `options.num_predict` is the hard total-generation cap (Lever B). Caller
      options win in services._build_ollama_native_body via options.update(),
      so this overrides the max_tokens=32000 Claude Code sends.
    - `reasoning_words` (Lever D) is injected as a system-prompt budget
      instruction. Preserves any existing system message content (appended),
      and creates a system message if none exists.
    """
    chat_request.extra_params["think"] = profile.think

    if profile.num_predict is not None:
        opts = chat_request.extra_params.get("options")
        if not isinstance(opts, dict):
            opts = {}
            chat_request.extra_params["options"] = opts
        opts["num_predict"] = profile.num_predict

    if profile.reasoning_words is not None and profile.reasoning_words > 0:
        budget_line = (
            f"Keep your internal reasoning under ~{profile.reasoning_words} words; "
            "answer concisely."
        )
        messages = chat_request.messages
        # Find the system message (OpenAI shape: role == "system"). Anthropic
        # requests flatten to a single system string in anthropic_to_openai;
        # only inject once per turn (idempotent guard).
        for m in messages:
            if (
                isinstance(m, dict)
                and m.get("role") == "system"
                and isinstance(m.get("content"), str)
            ):
                if budget_line not in m["content"]:
                    m["content"] = (m["content"] + "\n\n" + budget_line).strip()
                break
        else:
            messages.insert(0, {"role": "system", "content": budget_line})


def _map_budget_to_think_level(budget_tokens: int) -> bool | str:
    """Translate an Anthropic thinking.budget_tokens value into an Ollama level.

    Bucketed to the levels Ollama actually exposes (low/medium/high). Anything
    below the smallest bucket keeps thinking off — a sub-1k budget means the
    caller explicitly wants little/no reasoning.
    """
    if budget_tokens < 1024:
        return False
    if budget_tokens < 4096:
        return "low"
    if budget_tokens < 12000:
        return "medium"
    return "high"


def _maybe_apply_budget_passthrough(
    body: dict[str, Any],
    profile: ThinkingProfile,
    chat_request: ChatRequest,
) -> None:
    """If the incoming Anthropic request has thinking.budget_tokens, honor it.

    Maps the budget to a think-level (overriding the profile's level) and lifts
    num_predict so the budget + answer headroom both fit under the cap. Falls
    back to the profile's num_predict when the budget-derived cap would be
    smaller (defense-in-depth against tiny budgets starving the answer).

    A profile ``think=False`` is a HARD LOCK — the model has no think-template
    (e.g. qwen3coder30b unsloth Q-builds → Ollama ``400 "does not support
    thinking"``) or the operator pinned thinking off as an anti-runaway measure
    (coder14b). The passthrough must never wake such a model or lift its
    num_predict cap: the profile stays fully authoritative. Rank-comparison
    alone can't express this (False is rank 0, any level beats it), so the
    hard lock is gated before any mutation.
    """
    # Hard lock: never wake a think=False model on a caller budget. The
    # rank-comparison below treats False as 0, so any budget>=1024 ("low"+)
    # would otherwise override it — 400 on no-template models, runaway on
    # pinned-off ones. Profile owns think AND num_predict here.
    if profile.think is False:
        return

    thinking = body.get("thinking")
    if not isinstance(thinking, dict) or thinking.get("type") != "enabled":
        return
    budget = thinking.get("budget_tokens")
    if not isinstance(budget, int) or budget <= 0:
        return

    level = _map_budget_to_think_level(budget)
    # Only override profile.think if the budget calls for MORE reasoning than
    # the profile's default — never let a small budget force thinking ON for a
    # model whose profile says think=False (e.g. coder14b's profile stays
    # authoritative; the caller can't accidentally wake a runaway).
    profile_levels = {"low": 1, "medium": 2, "high": 3}
    profile_rank = profile_levels.get(profile.think, 0) if isinstance(profile.think, str) else 0
    level_rank = profile_levels.get(level, 0) if isinstance(level, str) else 0
    if level_rank > profile_rank:
        chat_request.extra_params["think"] = level

    # num_predict headroom: budget + 2k answer headroom, but never below the
    # profile's cap (defense against a tiny budget producing empty content).
    headroom_cap = budget + 2048
    final_cap = headroom_cap
    if profile.num_predict is not None:
        final_cap = max(headroom_cap, profile.num_predict)
    opts = chat_request.extra_params.get("options")
    if not isinstance(opts, dict):
        opts = {}
        chat_request.extra_params["options"] = opts
    opts["num_predict"] = final_cap


async def _gen_openai_chunks(
    sse_iter: AsyncIterator[str],
) -> AsyncIterator[dict[str, Any]]:
    """Adapt TracingService's OpenAI SSE string stream into parsed chunk dicts.

    TracingService.stream_chat_completion yields lines like `data: {...}\\n\\n`
    (plus a terminal `data: [DONE]\\n\\n`). The anthropic_translator consumes
    parsed dicts, so this helper parses each `data:` payload back to JSON and
    skips the `[DONE]` sentinel and any non-data keepalive lines.
    """
    async for raw in sse_iter:
        # Each yielded item may contain one or more `data:` lines separated by blank lines.
        for line in raw.splitlines():
            line = line.strip()
            if not line.startswith("data:"):
                continue
            payload = line[len("data:") :].strip()
            if not payload or payload == "[DONE]":
                continue
            try:
                parsed = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                yield parsed


def _gate(settings: Settings) -> None:
    """404 if the shim is disabled or paused. Called at the top of every route."""
    if not settings.anthropic_shim_enabled:
        raise HTTPException(404, "Anthropic shim not enabled")
    if settings.anthropic_paused:
        raise HTTPException(404, "Anthropic shim paused")


@router.post("/messages")
async def create_message(
    request: Request,
    authorization: str | None = Header(None),
    x_api_key: str | None = Header(None, alias="x-api-key"),
    settings: Settings = Depends(get_settings),
):
    """Translate an Anthropic /v1/messages call to OpenAI and back."""
    _gate(settings)
    token = _extract_anthropic_token(authorization, x_api_key)
    credentials = _resolve_anthropic_credentials(token, settings)

    body = await request.json()
    requested_model = body.get("model", "")
    physical_model = _resolve_physical_model(requested_model, settings)

    # Multi-upstream: ANTHROPIC_MODEL_MAP physical models may carry an
    # `@upstream` suffix (`loyal-qwen3-27b@loyal`). Matched requests swap
    # transport for a SidecarTracingService — shared pipeline/limits reused,
    # Ollama-native thinking control is skipped (llama-server has no `think`).
    from .multi_upstream import SidecarTracingService, resolve_upstream_for_model

    physical_model, upstream = resolve_upstream_for_model(
        settings.anthropic_model_map,
        settings.upstreams,
        requested_model,
        default_physical=settings.anthropic_default_model,
    )

    openai_req = anthropic_to_openai(body)
    # Re-pin model to the physical upstream name (anthropic_to_openai forwards
    # whatever the client sent, which is the Anthropic alias, not the Ollama name).
    openai_req["model"] = physical_model

    chat_request = ChatRequest(
        model=physical_model,
        messages=openai_req["messages"],
        stream=bool(openai_req.get("stream", False)),
        extra_params={
            k: v for k, v in openai_req.items() if k not in ("model", "messages", "stream")
        },
    )

    # Thinking control + generation cap, per physical model (data-driven).
    #
    # The profile table (settings.thinking_profiles, overridable via
    # ANTHROPIC_THINKING_PROFILES env) drives three things at once:
    #   - think: the Ollama /api/chat level (false/low/medium/high). ALWAYS set
    #     explicitly here — leaving it unset was the footgun that sent gemma to
    #     the /v1 path → full-power thinking → 12-min runaways → Cloudflare 524.
    #     Any explicit value routes native (/api/chat), surfacing delta.reasoning
    #     as Anthropic thinking blocks. NEVER raw True (= max → runaway).
    #   - num_predict: hard total-generation ceiling (Lever B). Overrides the
    #     max_tokens=32000 Claude Code sends via _build_ollama_native_body's
    #     options.update() — caller options win.
    #   - reasoning_words: optional soft system-prompt budget (Lever D). Gemma
    #     has no native thinking_budget; an explicit instruction is the only
    #     soft cap, and it's harmless to non-gemma models.
    #
    # See docs/anthropic-shim-thinking-edge-cases.md §3 for the full table and
    # §4 for the edge-case matrix this must satisfy (E1–E9).
    profile = _resolve_thinking_profile(physical_model, settings)
    _apply_thinking_profile(profile, body, chat_request)
    # Optional: honor an incoming thinking.budget_tokens (Claude Code ultrathink
    # etc.). Only raises the think level / num_predict above the profile — never
    # wakes a think=False model. Best-effort; profile is the floor.
    _maybe_apply_budget_passthrough(body, profile, chat_request)

    service = _build_tracing_service(settings)
    if upstream is not None:
        # Sidecar upstream: no Ollama-native thinking control (llama-server has
        # no `think`); reasoning arrives as reasoning_format=none inline <think>
        # in content, stripped by the shared pipeline. Force the /v1 path.
        chat_request.extra_params.pop("think", None)
        chat_request.extra_params.pop("ollama_native", None)
        service = SidecarTracingService(service, upstream)
        chat_request.extra_params = SidecarTracingService._prepare_request(
            chat_request.extra_params
        )
    host = settings.langfuse_default_host
    # Local callers (no Cloudflare 524 ceiling) get a generation-only guard that
    # excludes cold model-load time; the cloud path keeps the total stream-open cap.
    guard_from_first_token = is_local_request(request, settings)

    # Immediate 404 for an unknown physical model, and a generation slot with
    # queue timeout (429), BEFORE the SSE response is committed — same rationale
    # as the OpenAI /v1/chat/completions route. Claude Code surfaces a clean
    # not_found_error / rate_limit_error instead of a stalled stream.
    await service.validate_model(physical_model)
    slot = await service.acquire_generation_slot(settings.ollama_queue_timeout)

    # Echo back the alias the client asked for, not the physical model name —
    # Claude Code's UI and cache key on the model field it sent.
    original_model = requested_model or physical_model

    if chat_request.stream:
        message_id = f"msg_{int(time.time() * 1000)}"

        if _SHIM_DEBUG:
            logger.info(
                "[shim] REQ model=%s phys=%s stream=true thinking=%s tools=%d "
                "msgs=%d max_tokens=%s",
                requested_model,
                physical_model,
                "thinking" in body,
                len(body.get("tools") or []),
                len(body.get("messages") or []),
                body.get("max_tokens"),
            )

        async def anthropic_event_stream() -> AsyncIterator[str]:
            openai_sse = service.stream_chat_completion(
                credentials,
                chat_request,
                host,
                apply_max_tokens_floor=False,
                guard_from_first_token=guard_from_first_token,
                acquired_slot=slot,
            )
            chunk_iter = _gen_openai_chunks(openai_sse)
            translator = openai_to_anthropic_stream(
                chunk_iter,
                original_model=original_model,
                message_id=message_id,
                input_tokens=estimate_tokens_anthropic(body),
            )
            blocks: list[str] = []
            stop_reason = None
            usage_seen = None
            try:
                async for evt in translator:
                    if _SHIM_DEBUG:
                        try:
                            _, data_part = evt.split("data: ", 1)
                            parsed = json.loads(data_part.strip())
                        except (ValueError, json.JSONDecodeError):
                            parsed = None
                        if isinstance(parsed, dict):
                            if parsed.get("type") == "content_block_start":
                                blocks.append((parsed.get("content_block") or {}).get("type"))
                            elif parsed.get("type") == "message_delta":
                                stop_reason = (parsed.get("delta") or {}).get("stop_reason")
                                usage_seen = parsed.get("usage")
                    yield evt
            except Exception as e:
                # SSE headers are committed by the time the translator runs, so
                # an exception (e.g. the OpenAI-compat stream path raising on an
                # upstream error, or a translator bug) can't become a clean HTTP
                # error response. Emit an Anthropic error event so Claude Code
                # shows a clean error instead of a truncated/broken stream.
                logger.warning("[shim] stream error: %s", e)
                yield (
                    "event: error\n"
                    "data: "
                    + json.dumps(
                        {
                            "type": "error",
                            "error": {
                                "type": "overloaded_error",
                                "message": f"stream error: {e}",
                            },
                        }
                    )
                    + "\n\n"
                )
            finally:
                # Explicitly close the upstream generators. The translator breaks
                # out as soon as it sees finish_reason, leaving stream_chat_completion
                # pending — and its `finally` block (which flushes the Langfuse
                # trace) only runs when the generator is closed. Without this,
                # completed streams never flush and traces silently go missing.
                # Guard each aclose(): when the client disconnects mid-stream
                # (e.g. a Cloudflare 524, or Claude Code cancelling), uvicorn
                # cancels this ASGI task while a generator is still mid-yield,
                # and aclose() then raises RuntimeError "asynchronous generator
                # is already running" — a noisy traceback that masks the real
                # (already-sent) status. Swallow it; the generators are exiting.
                for _gen in (translator, chunk_iter, openai_sse):
                    with contextlib.suppress(RuntimeError):
                        await _gen.aclose()
                if _SHIM_DEBUG:
                    logger.info(
                        "[shim] RESP %s blocks=%s stop=%s usage=%s",
                        message_id,
                        blocks,
                        stop_reason,
                        usage_seen,
                    )

        return StreamingResponse(
            anthropic_event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    openai_resp = await service.chat_completion(
        credentials, chat_request, host,
        apply_max_tokens_floor=False, acquired_slot=slot,
    )
    anthro_resp = openai_to_anthropic_response(openai_resp, original_model=original_model)
    return JSONResponse(content=anthro_resp)


@router.post("/messages/count_tokens")
async def count_tokens(
    request: Request,
    authorization: str | None = Header(None),
    x_api_key: str | None = Header(None, alias="x-api-key"),
    settings: Settings = Depends(get_settings),
):
    """Estimate input tokens for an Anthropic request body.

    Claude Code uses this for context-window budgeting. We don't need tiktoken
    precision — a chars/4 heuristic is within ±15%, plenty for budgeting.
    """
    _gate(settings)
    token = _extract_anthropic_token(authorization, x_api_key)
    _resolve_anthropic_credentials(token, settings)

    body = await request.json()
    return JSONResponse(content={"input_tokens": estimate_tokens_anthropic(body)})


@router.get("/messages/{message_id}")
async def get_message(
    message_id: str,
    settings: Settings = Depends(get_settings),
):
    """Stub — Claude Code doesn't strictly need message retrieval.

    Returns 404; clients should consult the Langfuse UI for trace history.
    """
    _gate(settings)
    raise HTTPException(404, "message lookup not supported; check Langfuse UI")
