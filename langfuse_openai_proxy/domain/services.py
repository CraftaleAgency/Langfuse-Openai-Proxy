"""TracingService - core business logic for Langfuse-traced LLM calls.

Uses Langfuse v4 observations via lf.start_observation(as_type='generation').
The returned LangfuseGeneration object uses:
  - .update(output=..., usage_details=..., level=...) to record results
  - .end() to finalize the observation
"""

import asyncio
import contextlib
import json
import logging
import os
import re
import time
from collections.abc import AsyncGenerator
from typing import Any

import httpx
from langfuse import propagate_attributes
from openai import APIStatusError, AsyncOpenAI

from ..infrastructure.openai_client import get_http_client
from .errors import UpstreamError
from .models import (
    ChatRequest,
    Credentials,
    EmbeddingRequest,
    ResponsesRequest,
    TraceAttribution,
)

logger = logging.getLogger(__name__)


def _extract_input_text(input_data: str | list[dict]) -> str:
    """Extract readable text from Responses API input for Langfuse tracing."""
    if isinstance(input_data, str):
        return input_data
    texts = []
    for item in input_data:
        if isinstance(item, dict):
            content = item.get("content")
            if isinstance(content, str):
                texts.append(content)
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") in ("input_text", "text"):
                        texts.append(part.get("text", ""))
    return " ".join(texts)


def _wants_ollama_native(extra_params: dict | None) -> bool:
    """Detect when a caller explicitly requests Ollama-specific routing.

    Ollama's OpenAI-compat `/v1/chat/completions` endpoint silently ignores
    the `think` parameter — thinking models (gemma4, qwen3) still emit on
    `delta.reasoning` with empty `delta.content`, then abort with
    `finish_reason=length` once max_tokens is exhausted. The only path
    that honors `think: false` is the native `/api/chat` endpoint.

    Trigger native routing whenever a caller passes `think` explicitly
    (True or False) or sets `ollama_native: true`. This lets JSON-mode
    clients like MiroFish suppress reasoning, while chat clients that
    rely on REASONING_AS_CONTENT keep using the OpenAI-compat path.
    """
    if not extra_params:
        return False
    if "think" in extra_params:
        return True
    return bool(extra_params.get("ollama_native"))


# JSON-Schema structural keywords llama.cpp's json_schema_to_grammar either
# rejects or can't resolve. Dropping them keeps a schema inside Ollama's
# supported subset. Semantic hints (description/format/enum/bounds) are kept —
# the grammar compiler ignores them, so they cost nothing and aid the model.
_OLLAMA_SCHEMA_DROP_KEYS = frozenset(
    {
        "$schema",
        "$id",
        "$ref",
        "$defs",
        "definitions",
        "$comment",
        "patternProperties",
        "dependencies",
        "dependentRequired",
        "dependentSchemas",
        "prefixItems",
        "propertyNames",
        "unevaluatedProperties",
        "unevaluatedItems",
        "if",
        "then",
        "else",
        "not",
        # Content keywords are validation-only hints the grammar compiler
        # ignores at best and chokes on at worst (contentSchema with an object
        # value is a documented "can't find closing '}'" trigger). They convey
        # no grammar information, so dropping them is lossless for tool-calling.
        "contentEncoding",
        "contentMediaType",
        "contentSchema",
    }
)


def _const_to_enum(value: Any) -> dict[str, Any]:
    """Rewrite ``const: X`` to the grammar-safe ``enum: [X]`` form.

    llama.cpp's json_schema_to_grammar has a long history of mishandling
    ``const`` — it must emit a literal-matching rule, and for object/array
    values (or under certain schema sizes) the emitted grammar is malformed,
    producing the generic ``"Value looks like object, but can't find closing
    '}' symbol"`` 400. ``enum`` with a single element is semantically
    identical (the schema pins the value to one option) and is reliably
    compiled because it reuses the well-tested enum path.

    The const value is an arbitrary JSON instance (not a schema), so it is
    passed through verbatim — no recursive sanitization of its contents.
    """
    return {"enum": [value]}


def _sanitize_json_schema(schema: Any) -> Any:
    """Coerce a JSON schema into the subset Ollama (llama.cpp) accepts.

    Ollama compiles each tool's parameter schema into a grammar via
    ``json_schema_to_grammar``. Several standard JSON-Schema constructs make
    that compiler bail with a generic ``"Value looks like object, but can't
    find closing '}' symbol"`` 400 — most notably object-valued
    ``additionalProperties``, ``const`` (which the compiler turns into a
    literal rule that can malformed under certain conditions), and unions
    (``anyOf``/``oneOf``/``allOf``) plus ``$ref``/``$defs``. A single
    offending tool in a 500+ entry Claude Code manifest poisons the whole
    request, so every schema is normalized before it reaches /api/chat.
    """
    if isinstance(schema, list):
        return [_sanitize_json_schema(item) for item in schema]
    if not isinstance(schema, dict):
        return schema

    out: dict[str, Any] = {}
    for key, value in schema.items():
        if key in _OLLAMA_SCHEMA_DROP_KEYS:
            continue
        if key == "additionalProperties":
            # Object-valued additionalProperties is the #1 trigger for Ollama's
            # unbalanced-brace grammar error — only a bare bool is supported.
            out[key] = value is True
            continue
        if key == "const":
            # const emits a literal-matching grammar rule that llama.cpp
            # mishandles under certain conditions (object/array values, large
            # manifest sizes). Rewrite to enum:[X] which is semantically
            # identical and uses the well-tested enum code path. Merge into any
            # pre-existing enum to avoid producing an invalid two-keyword node.
            enum_form = _const_to_enum(value)
            if "enum" in out:
                # Replace the enum with the const-pin (const is stricter, but
                # this collision is extraordinarily rare in tool schemas).
                out["enum"] = enum_form["enum"]
            else:
                out.update(enum_form)
            continue
        if key in ("exclusiveMinimum", "exclusiveMaximum"):
            # Draft-07 treats these as numbers; Draft-2020-12 changed them to
            # {value: N} objects. llama.cpp's support is version-dependent and
            # has produced grammar errors. Convert to the inclusive bound
            # (slightly looser but grammar-safe): exclusiveMinimum:5 → minimum:5.
            # For the object form, extract .value.
            num = value.get("value") if isinstance(value, dict) else value
            if isinstance(num, (int, float)):
                bound_key = "minimum" if key == "exclusiveMinimum" else "maximum"
                # Don't clobber an explicit inclusive bound the author already set.
                out.setdefault(bound_key, num)
            continue
        if key in ("anyOf", "oneOf"):
            # Ollama's union support is fragile; collapse to the first branch.
            if isinstance(value, list) and value:
                first = _sanitize_json_schema(value[0])
                if isinstance(first, dict):
                    out.update(first)
            continue
        if key == "allOf":
            if isinstance(value, list):
                for branch in value:
                    sane = _sanitize_json_schema(branch)
                    if isinstance(sane, dict):
                        out.update(sane)
            continue
        if key == "type" and isinstance(value, list):
            # type: ["string", "null"] etc. — keep the first option.
            out[key] = value[0] if value else "string"
            continue
        if key == "properties" and isinstance(value, dict):
            out[key] = {name: _sanitize_json_schema(sub) for name, sub in value.items()}
            continue
        if key == "items":
            # JSON-Schema allows `items` as a list (tuple validation); llama.cpp
            # expects a single schema, so collapse a list to its first element.
            if isinstance(value, list):
                value = value[0] if value else {}
            out[key] = _sanitize_json_schema(value)
            continue
        out[key] = value
    return out


def _sanitize_tool_for_ollama(tool: Any) -> Any:
    """Normalize one OpenAI-shape tool's parameter schema for Ollama."""
    if not isinstance(tool, dict):
        return tool
    out = dict(tool)
    fn = out.get("function")
    if isinstance(fn, dict):
        fn = dict(fn)
        params = fn.get("parameters")
        if isinstance(params, dict):
            fn["parameters"] = _sanitize_json_schema(params)
        out["function"] = fn
    return out


_OLLAMA_THINK_LEVELS = frozenset({"high", "medium", "low", "max"})
_OLLAMA_THINK_FALSE = frozenset({"false", "0", "no", "off"})
_OLLAMA_THINK_TRUE = frozenset({"true", "1", "yes", "on"})


def _normalize_ollama_think(value):
    """Coerce client `think` values into what Ollama actually accepts.

    Ollama wants a real bool or a level string (low/medium/high/max). JS
    clients and extra_body often send the JSON *string* ``"false"`` /
    ``"true"``, which Ollama rejects with 400 (2026-08-23 incident).
    ``bool("low")`` is True, so level strings must stay strings.
    """
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in _OLLAMA_THINK_FALSE:
            return False
        if lowered in _OLLAMA_THINK_TRUE:
            return True
        if lowered in _OLLAMA_THINK_LEVELS:
            return lowered
    return value


def _build_ollama_native_body(model: str, messages: list, extra_params: dict) -> dict:
    """Translate an OpenAI chat request to Ollama's native /api/chat format."""
    body: dict = {
        "model": model,
        "messages": _ollama_native_messages(messages),
        "stream": False,
    }

    options: dict = {}
    if "max_tokens" in extra_params:
        options["num_predict"] = extra_params["max_tokens"]
    if "temperature" in extra_params:
        options["temperature"] = extra_params["temperature"]
    if "top_p" in extra_params:
        options["top_p"] = extra_params["top_p"]
    if "options" in extra_params and isinstance(extra_params["options"], dict):
        # Caller-provided options win over individual knobs above.
        options.update(extra_params["options"])
    if options:
        body["options"] = options

    if "think" in extra_params:
        # Normalize stringified bools; leave real level strings alone.
        # bool() here would silently coerce think="low" → True (runaway).
        body["think"] = _normalize_ollama_think(extra_params["think"])

    # response_format: {"type": "json_object"} → format: "json"
    rf = extra_params.get("response_format")
    if isinstance(rf, dict) and rf.get("type") == "json_object":
        body["format"] = "json"

    # Pass through any Ollama-native keys the caller knows about.
    for k in ("format", "keep_alive", "seed", "tools", "tool_choice"):
        if k in extra_params:
            value = extra_params[k]
            if k == "tools" and isinstance(value, list):
                # Normalize each tool's parameter schema to Ollama's supported
                # subset. (The earlier count-based "stub" path that blanked large
                # manifests to {"type":"object"} is gone — it stripped argument
                # guidance from every tool and did not fix the grammar-400; the
                # real 400 cause is tool_calls.arguments shape, handled in
                # _ollama_native_messages.)
                value = [_sanitize_tool_for_ollama(t) for t in value]
            body[k] = value

    return _apply_tool_first_nudge(body)


def _tool_args_to_str(args) -> str:
    """Serialize Ollama tool_call arguments to the JSON string OpenAI expects.

    Ollama's /api/chat returns function.arguments as a parsed dict/list, but the
    OpenAI wire format (and our translator's input_json_delta path) expects a
    JSON *string*. Passing the dict through verbatim makes the translator's
    `buf["full_args"] += args_chunk` raise TypeError mid-stream.
    """
    if args is None:
        return ""
    if isinstance(args, str):
        return args
    return json.dumps(args)


def _data_uri_base64(url: str) -> str | None:
    """Return the RAW base64 payload of a ``data:...;base64,<payload>`` URI.

    Returns None for anything else (remote http(s) URLs, non-base64 data
    URIs) so callers can fall back to a visible text marker.
    """
    if not isinstance(url, str) or not url.lower().startswith("data:"):
        return None
    meta, sep, payload = url.partition(",")
    if not sep or not payload:
        return None
    meta_l = meta.lower()
    # MIME gate: Ollama's images field is for images only — a data: PDF or
    # any other embedded document falls to the visible-marker path instead
    # of being pushed through the vision decoder. And the transfer encoding
    # must be the trailing ;base64 parameter (a ";name=base64.txt" filename
    # containing the substring must NOT count).
    if not meta_l.startswith("data:image/"):
        return None
    if not meta_l.endswith(";base64"):
        return None
    return payload.strip()


def _flatten_content_parts(parts: list) -> tuple[str, list[str]]:
    """Join OpenAI multipart content parts for Ollama's /api/chat.

    Returns ``(joined_text, images)``.

    Text parts are joined into one string — Ollama's Go parser rejects
    array ``messages[].content`` with a deterministic 400, so the
    flattening itself must stay (the historical fix from 61f754e).

    ``image_url`` parts are NOT flattened away anymore: the old
    ``[non-text part: image_url]`` placeholder meant the model literally
    could not see the picture ("I cannot see any image attached to your
    message" — 2026-09-09 live repro: identical request direct to
    Ollama /v1 OCR'd a 3-line invoice, through the native lane the image
    vanished). /api/chat supports vision natively via the message-level
    ``images`` field (list of RAW base64 strings, no data: prefix), so
    data-URI images are extracted into that list and the caller attaches
    them as ``messages[i]["images"]``.

    Remote http(s) image URLs cannot be fetched by Ollama — they stay as a
    visible ``[remote image: <url>]`` marker (never silently dropped,
    logged at debug) so the model at least knows an image was referenced.
    """
    texts: list[str] = []
    images: list[str] = []
    for part in parts:
        if isinstance(part, dict):
            ptype = part.get("type")
            if ptype == "image_url":
                url = part.get("image_url")
                if isinstance(url, dict):
                    url = url.get("url")
                b64 = _data_uri_base64(url if isinstance(url, str) else "")
                if b64:
                    images.append(b64)
                    continue
                logger.debug(
                    "image_url part not fetchable by /api/chat (remote or "
                    "non-base64 data URI); leaving a text marker: %s",
                    str(url)[:120],
                )
                # Cap the marker so a huge inline URL can't flood the prompt
                # with a marker the model can't use anyway.
                display = str(url)
                if len(display) > 256:
                    display = display[:253] + "..."
                texts.append(f"[remote image: {display}]")
            elif isinstance(part.get("text"), str):
                texts.append(part["text"])
            else:
                texts.append(f"[non-text part: {ptype or 'unknown'}]")
        elif isinstance(part, str):
            texts.append(part)
    return "\n".join(t for t in texts if t != ""), images


def _native_images_last_only_enabled() -> bool:
    """Env switch NATIVE_IMAGES_LAST_ONLY (default OFF).

    Agentic loops resubmit the FULL message history every round: without
    this, every turn re-uploads every historical image — vision tokens,
    another mmproj decode, and (on WAN-thin hosts) the base64 bytes again
    per turn. When enabled, `images` is stripped from every message except
    the LAST user one before the native /api/chat call.

    Trade-off: last-only bounds the per-turn cost but the model can no
    longer actually SEE earlier images (it only sees their absence in
    history); default OFF re-sends everything so earlier images stay
    referenceable. Choose per deployment: long agentic loops with one
    working image → ON; multi-image comparison turns → OFF.
    """
    return os.environ.get("NATIVE_IMAGES_LAST_ONLY", "").lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


_TOOL_FIRST_NUDGE = (
    "\n\n[directive] A tool exists for this. Your reply MUST be a single "
    "tool call to the most relevant tool now. Do not describe what you will "
    "do; call it."
)


def _tool_first_nudge_enabled() -> bool:
    """Env kill-switch for the first-turn tool-call nudge (default on)."""
    return os.environ.get("TOOL_FIRST_NUDGE", "true").lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _apply_tool_first_nudge(body: dict) -> dict:
    """Append a call-a-tool directive to the last user message on turn one.

    Only fires when the request carries tools AND the model has not yet spoken
    (no assistant message in history) — i.e. the exact turn where small models
    narrate intent instead of emitting tool_calls. Ollama's /api/chat has no
    tool_choice=required, so a prompt-side directive is the only enforcement
    point. No-op when TOOL_FIRST_NUDGE=false or there is no user message.
    """
    if not body.get("tools") or not _tool_first_nudge_enabled():
        return body
    msgs = body.get("messages") or []
    if any(isinstance(m, dict) and m.get("role") == "assistant" for m in msgs):
        return body
    for m in reversed(msgs):
        if isinstance(m, dict) and m.get("role") == "user":
            content = m.get("content")
            if not isinstance(content, str):
                continue
            new_msgs = list(msgs)
            new_msgs[msgs.index(m)] = {**m, "content": content + _TOOL_FIRST_NUDGE}
            return {**body, "messages": new_msgs}
    return body


def _native_last_user_image_indices(messages: list) -> set[int]:
    """Indices allowed to carry `images` in last-only mode: the LAST user
    message (empty set when there is none). Computed from the ORIGINAL
    message list, so indices align 1:1 with the loop in
    _ollama_native_messages."""
    last = None
    for i, m in enumerate(messages):
        if isinstance(m, dict) and m.get("role") == "user":
            last = i
    return {last} if last is not None else set()


def _ollama_native_messages(messages: list) -> list:
    """Normalize OpenAI chat messages for Ollama's native /api/chat endpoint.

    The one transformation that matters: Ollama's /api/chat expects each prior
    assistant ``tool_calls[].function.arguments`` as a parsed **object**, but the
    OpenAI wire format (and our anthropic_translator) serializes them to a JSON
    **string**. A multi-turn agentic conversation carries prior assistant turns
    with string arguments, and Ollama's request parser rejects them with the
    generic ``"Value looks like object, but can't find closing '}' symbol"`` 400
    on *every* such request — deterministically, regardless of tool count or
    schema shape. This was the true root cause of the long "grammar-400" saga;
    the schema-sanitizer and stub paths were treating a symptom of the wrong
    bug. Parsing each arguments string back to an object before sending cures it
    (verified end-to-end against the real 564-tool claude-local payload).

    Inverse of _tool_args_to_str (which goes object→string for the response).
    Tool-result ``content`` and all other fields pass through unchanged. Input
    is not mutated.

    Second transformation: OpenAI multipart content (a list of typed parts)
    is flattened to a plain string. Ollama's /api/chat parser requires
    ``messages[].content`` to be a string and rejects arrays with a
    deterministic 400 — ``json: cannot unmarshal array into Go struct field
    ChatRequest.messages.content of type string``. Agentic clients resubmit
    history with array content after a narrated turn, so without flattening
    every retry of a narrating model dies with that 400 (observed live behind
    OpenClaw/qwen3.5:9b). Text parts are joined; ``image_url`` parts with
    data: URIs are extracted into Ollama's native ``messages[].images``
    base64 list (see _flatten_content_parts) instead of being reduced to a
    placeholder the model cannot see; remote-URL images keep a visible
    ``[remote image: <url>]`` marker; other non-text parts still become
    ``[non-text part: <type>]`` markers.

    Third transformation (opt-in, NATIVE_IMAGES_LAST_ONLY=true): `images`
    is stripped from every message except the last user one, bounding the
    per-turn cost of agentic loops that resubmit full history — see
    _native_images_last_only_enabled for the trade-off.
    """
    out: list = []
    keep_indices = _native_last_user_image_indices(messages)
    for idx, m in enumerate(messages):
        if isinstance(m, dict) and isinstance(m.get("content"), list):
            text, images = _flatten_content_parts(m["content"])
            m = {**m, "content": text}
            if images:
                existing = m.get("images")
                merged = images if not isinstance(existing, list) else existing + images
                m = {**m, "images": merged}
        if (
            _native_images_last_only_enabled()
            and isinstance(m, dict)
            and m.get("images")
            and idx not in keep_indices
        ):
            # Last-only mode: strip historical images (see
            # _native_images_last_only_enabled for the trade-off). Copy
            # without the key so caller input is still never mutated.
            m = {k: v for k, v in m.items() if k != "images"}
        if not isinstance(m, dict) or not m.get("tool_calls"):
            out.append(m)
            continue
        new_tcs: list = []
        for tc in m["tool_calls"]:
            if not isinstance(tc, dict):
                new_tcs.append(tc)
                continue
            fn = tc.get("function")
            if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                fn = dict(fn)
                raw = fn.get("arguments") or ""
                try:
                    fn["arguments"] = json.loads(raw) if raw.strip() else {}
                except json.JSONDecodeError:
                    fn["arguments"] = {}
                tc = {**tc, "function": fn}
            new_tcs.append(tc)
        out.append({**m, "tool_calls": new_tcs})
    return out


def _ollama_native_to_openai(model: str, resp: dict, strip_thinking_tags: bool = True) -> dict:
    """Translate an Ollama /api/chat response to OpenAI chat-completion shape."""
    msg = resp.get("message", {}) or {}
    content = msg.get("content", "") or ""
    if strip_thinking_tags and content:
        content = _strip_thinking_tags(content)
    reasoning = msg.get("reasoning", "") or ""
    tool_calls = msg.get("tool_calls") or []
    finish = "stop"
    if resp.get("done_reason") == "length":
        finish = "length"
    elif resp.get("done_reason") == "tool_calls" or tool_calls:
        finish = "tool_calls"

    message = {"role": msg.get("role", "assistant"), "content": content}
    if reasoning:
        message["reasoning"] = reasoning
    if tool_calls:
        # Surface Ollama's tool_calls in OpenAI shape so the Anthropic translator
        # can emit tool_use blocks. Without this the native /api/chat path drops
        # tool calls (finish_reason says tool_calls but the message carries none).
        message["tool_calls"] = [
            {
                "id": tc.get("id") or f"call_{i}",
                "type": "function",
                "function": {
                    "name": (tc.get("function") or {}).get("name", ""),
                    "arguments": _tool_args_to_str((tc.get("function") or {}).get("arguments")),
                },
            }
            for i, tc in enumerate(tool_calls)
        ]
        # OpenAI wants content: null when only tool_calls are present.
        if not content:
            message["content"] = None

    usage = {
        "prompt_tokens": resp.get("prompt_eval_count", 0) or 0,
        "completion_tokens": resp.get("eval_count", 0) or 0,
        "total_tokens": (resp.get("prompt_eval_count", 0) or 0) + (resp.get("eval_count", 0) or 0),
    }

    return {
        "id": f"chatcmpl-ollama-{int(time.time() * 1000)}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish,
            }
        ],
        "usage": usage,
    }


def _anthropic_err_type(status_code: int) -> str:
    """Map an upstream HTTP status to an Anthropic error type.

    The streaming native path can't raise (SSE headers are committed by the
    time an upstream error arrives), so it emits the error as a data frame the
    Anthropic translator turns into an ``event: error``. The type drives Claude
    Code's error-class selection, so a 429 surfaces as rate_limit_error etc.
    Mirrors api/error_handlers._error_type_for_status without crossing the
    domain→api layer boundary.
    """
    if status_code == 429:
        return "rate_limit_error"
    if status_code >= 500:
        return "overloaded_error"
    return "invalid_request_error"


# Ollama (llama.cpp) intermittently 400s a tool-bearing /api/chat with a
# malformed-grammar message even though the schema is valid — a grammar-cache
# bug. The same payload succeeds ~100% on retry (verified: the captured
# failing dump replayed 200 on 12/12 clean attempts), so we transparently retry
# only this specific error. Genuine schema/auth/model 400s still surface.
_OLLAMA_GRAMMAR_RETRIES = 3
_GRAMMAR_400_MARKERS = (
    "can't find closing",
    "closing '}'",
    "expected a '}'",
    "not a valid grammar",
)


def _is_transient_grammar_400(status_code: int, err_text: str) -> bool:
    """True only for Ollama's intermittent json_schema_to_grammar failure."""
    if status_code != 400:
        return False
    low = (err_text or "").lower()
    return any(marker in low for marker in _GRAMMAR_400_MARKERS)


def _apply_max_tokens_floor(extra_params: dict | None, floor: int | None) -> dict:
    """Inject or raise `max_tokens` so reasoning models don't get starved.

    Many OpenAI clients default to a small max_tokens (50 is common). Reasoning
    models served via Ollama (qwen3, gemma4, thinker14b) burn ~100+ tokens on
    `<think>...</think>` before any visible output emerges, so a 50-token budget
    truncates thinking mid-stream and the client sees an empty response. With a
    floor set, requests with no max_tokens get the floor, and requests with a
    max_tokens below the floor are raised to it. Requests already at or above
    the floor pass through untouched.
    """
    out = dict(extra_params) if extra_params else {}
    if not floor or floor <= 0:
        return out
    current = out.get("max_tokens")
    if current is None or (isinstance(current, int) and current < floor):
        out["max_tokens"] = floor
    return out


def _apply_num_ctx_default(
    model: str, extra_params: dict | None, num_ctx_map: dict[str, int] | None
) -> dict:
    """Inject `options.num_ctx` for models listed in NUM_CTX_MAP.

    Models without a baked num_ctx fall back to the server-wide
    OLLAMA_NUM_CTX (small — 4096/8192/16384), so a large agent prompt
    (system + tool schemas) blows past the runner's context and Ollama
    answers a hard 400 exceed_context_size_error. With a per-model default
    configured, such requests carry options.num_ctx explicitly and Ollama
    sizes the runner's KV cache for it. Caller-provided context (either a
    bare `num_ctx` or nested `options.num_ctx`) ALWAYS wins — this is a
    default, not a floor. Mirrors _apply_max_tokens_floor's semantics.
    """
    out = dict(extra_params) if extra_params else {}
    options = out.get("options")
    options = {} if not isinstance(options, dict) else dict(options)
    bare = out.get("num_ctx")
    if isinstance(bare, int) and "num_ctx" not in options:
        # A bare top-level num_ctx is honored by neither path downstream —
        # Ollama /v1 drops unknown body fields and the native body builder
        # reads only options. Normalize it into options so caller intent
        # actually takes effect (and the map default correctly defers to it).
        options["num_ctx"] = bare
        out.pop("num_ctx", None)
        out["options"] = options
        return out
    if "num_ctx" in out or "num_ctx" in options:
        return out
    if not num_ctx_map or model not in num_ctx_map:
        return out
    options["num_ctx"] = num_ctx_map[model]
    out["options"] = options
    return out


def _extract_upstream_error_message(exc: APIStatusError) -> str:
    """Pull the human-readable cause out of an openai.APIStatusError.

    Ollama's OpenAI-compat layer nests its error as a JSON *string* inside
    error.message (double-encoded), so plain str(exc) buries the useful text
    ("request (N tokens) exceeds the available context size") inside quoting
    noise. Try, in order: e.body.error.message, the JSON-decoded inner
    message, then str(exc) truncated.
    """
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            msg = err.get("message")
            if isinstance(msg, str) and msg:
                # Ollama nests its own error JSON as a *string* inside
                # error.message, itself carrying {"error": {"message": ...}} —
                # decode one level and accept the message at either depth.
                with contextlib.suppress(json.JSONDecodeError, ValueError):
                    inner = json.loads(msg)
                    if isinstance(inner, dict):
                        inner_err = inner.get("error")
                        if isinstance(inner_err, dict) and isinstance(
                            inner_err.get("message"), str
                        ):
                            return inner_err["message"]
                        if isinstance(inner.get("message"), str):
                            return inner["message"]
                return msg
        if isinstance(body.get("message"), str):
            return body["message"]
    return str(exc)[:500]


def _ollama_native_base_url(upstream_base_url: str) -> str:
    """Strip the trailing /v1 from the upstream URL so we can hit /api/chat.

    UPSTREAM_BASE_URL is normally configured as http://ollama:11434/v1.
    The native chat endpoint lives at /api/chat (no /v1 prefix).
    """
    url = upstream_base_url.rstrip("/")
    if url.endswith("/v1"):
        url = url[:-3]
    return url


# --- Ollama model catalog (shared, TTL-cached) ------------------------------ #
#
# Ollama's /api/tags lists every installed model under its fully-qualified
# name (e.g. "fast-nt:latest"). Bare stems ("fast-nt") resolve on Ollama but
# are NOT listed. The catalog carries both forms so callers can (a) reject
# unknown models with an immediate 404 instead of queueing then failing, and
# (b) expose bare aliases via /v1/models. Fail-open by design: if Ollama (or
# its listing) can't be reached, validation is skipped — a catalog outage
# must never take down generation.

_MODEL_CATALOG_TTL_SECONDS = 30.0
# native_base_url -> (fetched_at_monotonic, names or None). None is cached too,
# so a down Ollama isn't hammered once per request during its outage.
_model_catalog_cache: dict[str, tuple[float, set[str] | None]] = {}


def reset_model_catalog() -> None:
    """Drop the cached model catalog. Tests call this between cases."""
    _model_catalog_cache.clear()


def _catalog_names(payload: dict) -> set[str]:
    """Build the accepted-name set from an /api/tags payload.

    Each listed model contributes its full name ("fast-nt:latest") and, when
    tagged, its bare stem ("fast-nt") — Ollama resolves both.
    """
    names: set[str] = set()
    for entry in payload.get("models") or []:
        name = entry.get("name") or entry.get("model") or ""
        if not name:
            continue
        names.add(name)
        stem = name.rsplit(":", 1)[0]
        if stem and stem != name:
            names.add(stem)
    return names


async def get_ollama_model_catalog(native_base_url: str) -> set[str] | None:
    """Return the set of model names Ollama will accept (TTL-cached).

    None means "unknown" (Ollama unreachable / listing failed) — callers
    must fail open.
    """
    now = time.monotonic()
    cached = _model_catalog_cache.get(native_base_url)
    if cached and (now - cached[0]) < _MODEL_CATALOG_TTL_SECONDS:
        return cached[1]
    http = get_http_client()
    try:
        resp = await http.get(f"{native_base_url}/api/tags", timeout=5)
        resp.raise_for_status()
        names: set[str] | None = _catalog_names(resp.json())
    except Exception:
        names = None
    _model_catalog_cache[native_base_url] = (now, names)
    return names


class _GenerationSlot:
    """Idempotent release handle for one acquired Ollama generation-slot.

    Routes acquire before building a StreamingResponse (so a queue timeout
    can surface as a real HTTP 429 instead of dying mid-SSE, after headers
    commit) and hand the slot to the generator, which releases it in its
    finally. Release is idempotent so a defensive route-level release can't
    double-free the semaphore.
    """

    __slots__ = ("_sem", "_released")

    def __init__(self, sem: asyncio.Semaphore):
        self._sem = sem
        self._released = False

    def belongs_to(self, sem: asyncio.Semaphore | None) -> bool:
        """True iff this slot was acquired from the given semaphore.

        Guards against a stale slot handed in across a test-time
        reset_ollama_concurrency() — releasing into a dead semaphore would
        corrupt the fresh one's accounting.
        """
        return self._sem is sem

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        self._sem.release()


def _extract_output_text(response_data: dict) -> str:
    """Extract readable text from Responses API output for Langfuse tracing."""
    texts = []
    for item in response_data.get("output", []):
        if item.get("type") == "message":
            for content in item.get("content", []):
                if content.get("type") in ("output_text", "text"):
                    texts.append(content.get("text", ""))
    return " ".join(texts)


# Background Langfuse flush tasks. We retain strong references so asyncio does
# not garbage-collect a task mid-flight (see asyncio.create_task docs: "Save a
# reference to the result ... to avoid a task disappearing mid-execution"). Each
# task removes itself from the set on completion via the done-callback.
_background_flushes: set[asyncio.Task] = set()


def _schedule_flush(lf) -> None:
    """Flush Langfuse in the background, off the response's critical path.

    Tracing is observability, not part of the request's critical path: each
    previous `await asyncio.to_thread(lf.flush)` serialized one network
    round-trip to Langfuse into every response. We instead fire the flush as a
    detached task so the caller gets their answer immediately. Safe because, by
    the time the finally-block runs, generation.end() has already been called
    and no further mutation of this request's `lf` occurs. Best-effort by
    design — a hard process exit may drop an in-flight flush, an acceptable
    trade for not blocking every response on observability I/O.
    """
    task = asyncio.create_task(asyncio.to_thread(lf.flush))
    _background_flushes.add(task)
    task.add_done_callback(_background_flushes.discard)


# --- inline scaffolding-tag stripping -------------------------------------- #
# Some local finetunes (gemma-composer "fable5", DeepSeek-style) wrap their
# streamed *content* in scaffolding tags — <thinking>…</thinking>,
# <analysis>…</analysis>, <reasoning>…</reasoning>, <think>…</think> — and
# sometimes wrap the actual deliverable in <plan>…</plan>. The thinking-style
# blocks are the model mumbling (the real reasoning already rides
# delta.reasoning for reasoning-aware clients); <plan> is the deliverable.
# These land in `content` (not `reasoning`) and get streamed token-by-token,
# so a tag can be split across many chunks — hence a stateful stripper rather
# than a per-chunk regex.
_BLOCK_TAGS = (
    "thinking",
    "analysis",
    "reasoning",
    "think",
    "reflection",
    # Claude Code injects <system-reminder> blocks (skills list, context
    # notices) into the conversation as metadata. Small models sometimes
    # regurgitate the block verbatim as their reply (claude-local lane,
    # 2026-11-26: a bare 'hi' came back with the full skills list). It is
    # never legitimate assistant content — strip tags + inner text.
    "system-reminder",
)
_UNWRAP_TAGS = ("plan",)
_ALL_TAGS = _BLOCK_TAGS + _UNWRAP_TAGS
_OPEN_RE = re.compile(r"<(?P<tag>" + "|".join(_ALL_TAGS) + r")\b[^>]*>", re.IGNORECASE)
# Per-tag closer: tolerate a missing ">" (observed: gemma emits "</thinking"
# with no closing chevron) and any trailing whitespace.
_CLOSE_RES = {t: re.compile(r"</" + t + r"\s*>?", re.IGNORECASE) for t in _ALL_TAGS}
# Longest opener/closer we might hold back while a tag forms across chunks.
# Must cover the longest closer fully: in mute mode the buffer is capped at
# this length, so a closer longer than it can never complete mid-buffer when
# chunks are small ("</system-reminder>" is 18 chars — a fixed 16 silently
# swallowed everything after the opener on per-char streams).
_TAG_LOOKBACK = max(len("</" + t + ">") for t in _ALL_TAGS) + 4

# Gemma-4 / composer "channel" sentinels. The composer2.5 finetune emits
# <|channel|> to switch output channels (thought/translation/final), <|end|>
# to close one, and <|tool_response|> to wrap tool output (observed leaking
# into Odysseus chat as literal text, 2026-11-26). Ollama's stock gemma4
# parser doesn't always intercept these for community finetunes, so they leak
# as LITERAL text into content (observed live as
# "<channel|>I'll update one phrase..."). They are single sentinels — not
# paired open/close blocks — so we delete the marker in place and keep the
# surrounding text (the visible answer rides after the final-channel marker).
# Stripping them client-side is half the fix; the other half is that, without
# this, the leaked markers are fed back into .Response on the next turn and
# corrupt the model's view of its own conversation history — a likely cause of
# the multi-turn confabulation (wrong task, fabricated todos).
#
# A pipe is REQUIRED on at least one side. The pipe-less forms ("<end>",
# "<channel>") were speculative and are actively harmful: they matched the
# plain word "END" inside Odysseus's mail-body delimiter <<<END>>>, stripping
# the inner <END> so the closer arrived as <<>> and the mail validator
# rejected every AI reply on that lane (demonstrated 2026-11-25). No live leak
# was ever captured in a pipe-less shape.
_CHANNEL_RE = re.compile(
    r"<(?:\|(?:channel|end|tool_response)\|?>|(?:channel|end|tool_response)\|>)",
    re.IGNORECASE,
)
# All the sentinel shapes we may need to match / hold back: one pipe on the
# left ("<|channel>"), on the right ("<channel|>"), or both ("<|channel|>") —
# never none. Truncated forms ("<|channel" with no closer) are reached by
# prefix iteration in _partial_tag_len / _drop_trailing_partial_marker, so
# they don't need their own entries here.
_CHANNEL_MARKERS = (
    "<|channel|>",
    "<channel|>",
    "<|channel>",
    "<|end|>",
    "<end|>",
    "<|end>",
    "<|tool_response|>",
    "<tool_response|>",
    "<|tool_response>",
)


def _partial_tag_len(buf: str) -> int:
    """Length of a trailing fragment to hold back because it could be a
    forming opener/closer tag or channel sentinel.

    Returns the longest suffix of ``buf`` that is a prefix of a known opener
    (``<tag``), closer (``</tag``), or channel/end sentinel. 0 when the tail
    can't be any of these — so plain text passes through unbuffered (zero
    latency, and nothing lost if the consumer tears the generator down early
    before flush()).
    """
    lower = buf.lower()
    best = 0
    for t in _ALL_TAGS:
        for stem in ("<" + t, "</" + t):
            for k in range(1, len(stem) + 1):
                if lower.endswith(stem[:k]):
                    best = max(best, k)
    for marker in _CHANNEL_MARKERS:
        for k in range(1, len(marker) + 1):
            if lower.endswith(marker[:k]):
                best = max(best, k)
    return best


class _ThinkingTagStripper:
    """Stateful streaming stripper for inline model scaffolding tags.

    feed() each content chunk; it returns the safe-to-emit text (possibly ""),
    holding a small tail in case a tag boundary is split across chunks. Call
    flush() at end-of-stream to release any retained tail.

    - <thinking>/<analysis>/<reasoning>/<think>/<reflection>: removed entirely
      (tags + inner text — scaffolding).
    - <plan>: unwrapped — tags removed, inner text preserved (it's the
      deliverable).
    - <|channel|>/<channel|>/<|end|>/… (gemma4 composer sentinels, pipes
      required on at least one side — see _CHANNEL_RE): the marker is dropped
      in place, surrounding text preserved — the visible answer rides after
      the final-channel marker, and stripping the marker stops it being fed
      back into .Response on the next turn (which corrupts context).
    """

    def __init__(self) -> None:
        self._buf = ""
        self._mode = "normal"  # "normal" | "mute" | "unwrap"
        self._tag = ""

    def _find_close(self, terminal: bool = False):
        """A committable closer match, or None.

        The closer tolerates a missing ``>`` (gemma emits ``</thinking`` with no
        chevron). But in *streaming* we must not commit a no-``>`` closer that
        ends exactly at the buffer tip — the ``>`` may still arrive in the next
        chunk (would leak as content). So mid-stream, a no-``>`` closer is only
        committed when a character follows it (proving no ``>`` is coming). At
        flush (``terminal``), buffer-end is a genuine end, so accept it.
        """
        m = _CLOSE_RES[self._tag].search(self._buf)
        if m is None:
            return None
        if ">" in m.group(0) or m.end() < len(self._buf) or terminal:
            return m
        return None

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        self._buf += chunk
        out: list[str] = []
        while True:
            if self._mode == "mute":
                close = self._find_close()
                if close:
                    # Discard everything through the closer (incl. its trailing
                    # whitespace, eaten by \s* in the regex).
                    self._buf = self._buf[close.end() :]
                    self._mode = "normal"
                    self._tag = ""
                    continue
                # Closer not yet committable; keep only a tail in case it's split.
                if len(self._buf) > _TAG_LOOKBACK:
                    self._buf = self._buf[-_TAG_LOOKBACK:]
                return "".join(out)
            # normal or unwrap: scan for the relevant boundary — an opener
            # (normal) or closer (unwrap) — plus an inline channel sentinel
            # (deleted in place in either mode; the surrounding text is kept).
            match = _OPEN_RE.search(self._buf) if self._mode == "normal" else self._find_close()
            chan = _CHANNEL_RE.search(self._buf)
            if chan is not None and (match is None or chan.start() < match.start()):
                # Channel sentinel — drop the marker, keep the text around it,
                # leave mode/tag unchanged.
                out.append(self._buf[: chan.start()])
                self._buf = self._buf[chan.end() :]
                continue
            if match:
                out.append(self._buf[: match.start()])
                self._buf = self._buf[match.end() :]
                if self._mode == "normal":
                    self._tag = match.group("tag").lower()
                    self._mode = "mute" if self._tag in _BLOCK_TAGS else "unwrap"
                else:
                    self._mode = "normal"
                    self._tag = ""
                continue
            # No boundary in view. Emit everything except a trailing fragment
            # that could be a forming opener/closer (hold it so a tag split
            # across chunks isn't partially emitted). Plain text with no
            # trailing "<tag…" prefix passes through immediately — zero latency,
            # and nothing is lost if the consumer tears the stream down early.
            hold = _partial_tag_len(self._buf)
            if hold:
                cut = len(self._buf) - hold
                out.append(self._buf[:cut])
                self._buf = self._buf[cut:]
            else:
                out.append(self._buf)
                self._buf = ""
            return "".join(out)

    def flush(self) -> str:
        buf = self._buf
        mode = self._mode
        tag = self._tag
        self._buf = ""
        self._mode = "normal"
        self._tag = ""
        if mode == "normal":
            return _drop_trailing_partial_marker(buf)
        if mode == "mute":
            # A terminal (possibly malformed, no '>') closer lets post-block
            # content through; an unterminated block is dropped entirely.
            m = _CLOSE_RES[tag].search(buf)
            tail = buf[m.end() :] if m else ""
            return _strip_thinking_tags(tail)
        # unwrap: emit the plan content, stripping any terminal closer; any
        # trailing post-plan text is itself stripped (may contain more tags).
        m = _CLOSE_RES[tag].search(buf)
        if m:
            return _drop_trailing_partial_marker(
                buf[: m.start()] + _strip_thinking_tags(buf[m.end() :])
            )
        return _drop_trailing_partial_marker(buf)  # plan never closed — keep content


def _drop_trailing_partial_marker(text: str) -> str:
    """At end-of-stream, drop a trailing fragment that's a truncated closer or
    channel sentinel.

    If the model started a closer ("</plan") or a channel sentinel ("<|channel")
    but hit max_tokens before finishing it, the held-back fragment reaches flush
    as e.g. "</", "</pl", "<|", or "<|ch". Mid-stream we hold it (can't know the
    rest isn't coming); at flush the stream is definitely over, so a trailing
    fragment that's a prefix of a closer or sentinel is an incomplete marker —
    drop it. For closers, requires at least "</" so a lone "<" is untouched. For
    channel sentinels, drop a pipe-bearing prefix ("<|", "<|c", …) outright, and
    a no-pipe prefix only once it's ≥4 chars ("<chan" — confident it's channel,
    not e.g. "<code"); a short "<c"/"<e" tail is released as literal text since
    it's too ambiguous to drop.
    """
    lower = text.lower()
    best = 0
    for t in _ALL_TAGS:
        stem = "</" + t
        for k in range(2, len(stem) + 1):
            if lower.endswith(stem[:k]):
                best = max(best, k)
    for marker in _CHANNEL_MARKERS:
        for k in range(2, len(marker) + 1):
            prefix = marker[:k]
            if lower.endswith(prefix) and ("|" in prefix or k >= 4):
                best = max(best, k)
    return text[: len(text) - best] if best else text


def _strip_thinking_tags(text: str) -> str:
    """Non-streaming form: strip scaffolding tags from complete text."""
    s = _ThinkingTagStripper()
    return s.feed(text) + s.flush()


def _accumulate_tool_call(store: dict, delta_tc: list) -> None:
    """Merge a streaming ``delta.tool_calls`` (OpenAI indexed shape) into store.

    Tool calls arrive across many chunks: the first carries ``function.name``
    (and an empty/partial ``arguments``), subsequent ones carry argument
    fragments. Accumulate per ``index`` so the trace can reconstruct the full
    call. Also tolerates already-complete tool_calls (native non-streamed).
    """
    for tc in delta_tc or []:
        if not isinstance(tc, dict):
            continue
        idx = tc.get("index", 0)
        slot = store.setdefault(idx, {"name": "", "arguments": ""})
        fn = tc.get("function") or {}
        if fn.get("name"):
            slot["name"] = fn["name"]
        if fn.get("arguments"):
            slot["arguments"] += fn["arguments"]


def _trace_output(content: str, tool_calls: dict) -> str:
    """Build the Langfuse trace ``output``: text content plus a readable
    summary of any tool calls.

    Tool-call turns have no text content (the call IS the deliverable), so
    without this they record as empty in Langfuse even though the model
    produced a perfectly good tool call. Append one ``[tool_call: name(args)]``
    line per call so the trace shows what actually happened.
    """
    parts = [content] if content else []
    for idx in sorted(tool_calls):
        tc = tool_calls[idx]
        name = tc.get("name") or "?"
        args = tc.get("arguments", "")
        if isinstance(args, str) and args:
            with contextlib.suppress(json.JSONDecodeError, ValueError):
                args = json.dumps(json.loads(args))  # normalize; keep raw on failure
        parts.append(f"[tool_call: {name}({args})]")
    return "\n".join(parts)



def _attribution_kwargs(attribution) -> dict | None:
    """Map TraceAttribution to propagate_attributes kwargs (None = no-op)."""
    if attribution is None:
        return None
    kwargs: dict = {}
    if attribution.trace_name:
        kwargs["trace_name"] = attribution.trace_name
    if attribution.session_id:
        kwargs["session_id"] = attribution.session_id
    if attribution.user_id:
        kwargs["user_id"] = attribution.user_id
    if attribution.tags:
        kwargs["tags"] = list(attribution.tags)
    if attribution.metadata:
        kwargs["metadata"] = dict(attribution.metadata)
    return kwargs or None


def _start_observation(lf, attribution, **observation_kwargs):
    """Create a root generation, applying trace attribution when provided.

    propagate_attributes must be active when the span is created so the
    trace-level attributes (trace name, session/user ids, tags) attach to the
    implicit root trace created by start_observation.
    """
    kwargs = _attribution_kwargs(attribution)
    ctx = (
        propagate_attributes(**kwargs)
        if kwargs
        else contextlib.nullcontext()
    )
    with ctx:
        return lf.start_observation(**observation_kwargs)


class TracingService:
    """Orchestrates LLM calls with Langfuse tracing.

    Uses Langfuse v4 SDK: lf.start_observation(as_type='generation') returns
    a LangfuseGeneration with .update() for data and .end() to finalize.
    """

    # Shared across all per-request instances (TracingService is constructed
    # per request via get_tracing_service, so an instance attribute wouldn't
    # serialize across requests). Lazily created on the first __init__ with a
    # positive limit; first writer wins (a single deployment has one limit).
    # reset_ollama_concurrency() lets tests drop it so each builds a fresh
    # semaphore on its own event loop (pytest-asyncio runs each test on a new
    # loop; a semaphore created on loop A can't safely wake waiters from B).
    _ollama_concurrency_sem: asyncio.Semaphore | None = None

    @classmethod
    def reset_ollama_concurrency(cls) -> None:
        """Drop the shared generation-slot semaphore. Tests call this so each
        builds a fresh one on its own event loop. No-op in production (one
        long-lived uvicorn loop owns the semaphore for the whole process)."""
        cls._ollama_concurrency_sem = None

    async def validate_model(self, model: str) -> None:
        """Reject unknown models with an immediate 404, before queueing.

        Ollama returns an instant 404 for a name it doesn't know, but the
        proxy used to only discover that AFTER acquiring the generation slot
        and issuing the upstream call — so an unknown model queued silently
        behind any in-flight generation (30-65s) before failing, and a
        failure inside the slot-holding try surfaced as a 500. MaCreo's
        "infinite hang" report was exactly this. Checking the cached
        /api/tags catalog first turns that into an immediate not_found_error.
        Fail-open: catalog unavailable → no rejection (Ollama itself will
        still 404, now quickly, once the request reaches it).
        """
        catalog = await get_ollama_model_catalog(
            _ollama_native_base_url(self._upstream_base_url)
        )
        if catalog is None or model in catalog:
            return
        raise UpstreamError(
            f"model '{model}' not found on this server (see GET /v1/models)",
            status_code=404,
        )

    async def acquire_generation_slot(self, timeout: float) -> _GenerationSlot | None:
        """Acquire one Ollama generation slot with a queue timeout.

        Returns None when limiting is disabled. Raises UpstreamError 429 when
        the slot isn't free within ``timeout`` seconds — the caller resends
        rather than hanging silently behind an in-flight 30-65s generation.
        The wait instruction lives in the message (deliberately no
        Retry-After header): clients log bodies, headers less so.
        """
        sem = type(self)._ollama_concurrency_sem
        if sem is None:
            return None
        try:
            await asyncio.wait_for(sem.acquire(), timeout=timeout)
        except asyncio.TimeoutError:
            raise UpstreamError(
                "model server busy — generation queue full; "
                f"wait {int(timeout)}s and resend the request",
                status_code=429,
            ) from None
        return _GenerationSlot(sem)

    def __init__(
        self,
        langfuse_client_factory: type,
        openai_client: AsyncOpenAI,
        upstream_base_url: str,
        upstream_api_key: str,
        reasoning_as_content: bool = False,
        reasoning_salvage_on_empty: bool = True,
        max_tokens_floor: int | None = None,
        num_ctx_map: dict[str, int] | None = None,
        chat_think_off: bool = False,
        strip_thinking_tags: bool = True,
        max_generation_seconds: float = 110.0,
        ollama_concurrency: int = 1,
    ):
        self._create_langfuse = langfuse_client_factory
        self._openai = openai_client
        self._upstream_base_url = upstream_base_url
        self._upstream_api_key = upstream_api_key
        # When True, copy upstream `reasoning` deltas into `content` so clients
        # that only read `content` (OpenClaw's openai-completions adapter) see the
        # model's output instead of an empty stream. See Settings.reasoning_as_content.
        self._reasoning_as_content = reasoning_as_content
        # When True (default), a stream that produced ONLY reasoning (content
        # stayed empty because the fold was per-request disabled, e.g. Odysseus
        # sends X-Reasoning-As-Content: false) gets its reasoning re-emitted as
        # a final content delta instead of an empty stream — downstream then
        # reads "no substantive output" and 502s the whole agent turn. Salvage
        # only fires when the alternative is an empty stream.
        self._reasoning_salvage_on_empty = reasoning_salvage_on_empty
        # When set, inject/raise max_tokens on chat requests so reasoning models
        # don't burn their entire (small) budget on hidden thinking. See
        # Settings.max_tokens_floor.
        self._max_tokens_floor = max_tokens_floor
        # Per-model default options.num_ctx (NUM_CTX_MAP) injected when the
        # caller didn't set one. See _apply_num_ctx_default().
        self._num_ctx_map = num_ctx_map or {}
        # When True, chat requests with no explicit `think` default to think=False
        # (routed via native /api/chat) for concise output. See Settings.chat_think_off.
        self._chat_think_off = chat_think_off
        # When True, strip inline scaffolding tags (<thinking>/<analysis>/
        # <reasoning>/<plan> etc.) that some finetunes emit into `content`.
        # See _ThinkingTagStripper.
        self._strip_thinking_tags = strip_thinking_tags
        # Wall-clock generation guard (Lever G). When a stream runs longer than
        # this many seconds, we stop iterating the upstream, emit a terminal
        # finish_reason="length" chunk + [DONE], and log a warning. Default 90
        # keeps the cloud-domain turn well under Cloudflare's 120s edge read
        # timeout (cloudflare-524-prompt-eval-ceiling). 0 disables the guard.
        self._max_generation_seconds = max_generation_seconds
        # Cap on concurrent in-flight Ollama generations (Option B). The 12GB
        # GPU can't hold two large models at once (qwen3coder30b ~10GB +
        # gemma4-coder ~7.8GB > 12GB), so overlapping generations trigger an
        # eviction/reload storm — the "two calls at once crashes" symptom.
        # Holding one slot per generation for its whole duration (across
        # streaming yields) makes concurrent requests queue instead of
        # thrashing VRAM. <=0 disables (rely on Ollama's own limits). Mirrored
        # at the Ollama layer by OLLAMA_MAX_LOADED_MODELS=1, which also
        # protects direct-localhost callers that bypass this proxy.
        self._ollama_concurrency = max(0, int(ollama_concurrency))
        cls = type(self)
        if self._ollama_concurrency > 0 and cls._ollama_concurrency_sem is None:
            cls._ollama_concurrency_sem = asyncio.Semaphore(self._ollama_concurrency)

    async def chat_completion(
        self,
        credentials: Credentials,
        request: ChatRequest,
        host: str,
        apply_max_tokens_floor: bool = True,
        reasoning_as_content: bool | None = None,
        acquired_slot: "_GenerationSlot | None" = None,
        attribution: TraceAttribution | None = None,
    ) -> dict:
        """Execute non-streaming chat completion with Langfuse tracing."""
        # Per-request override (X-Reasoning-As-Content header) wins over the
        # global default; None keeps Settings.reasoning_as_content. Lets a
        # reasoning-aware client receive reasoning in its own field instead of
        # folded into content (the default serves content-only clients).
        reasoning_as_content = (
            self._reasoning_as_content if reasoning_as_content is None else reasoning_as_content
        )
        # Apply max_tokens floor before any routing decision — both the native
        # /api/chat path and the OpenAI-compat /v1 path read max_tokens from
        # extra_params. See _apply_max_tokens_floor(). The Anthropic shim path
        # passes apply_max_tokens_floor=False because Anthropic clients always
        # send an explicit max_tokens per spec.
        if apply_max_tokens_floor:
            request.extra_params = _apply_max_tokens_floor(
                request.extra_params, self._max_tokens_floor
            )
        # Per-model default num_ctx (NUM_CTX_MAP) — same default-not-floor
        # contract, applied before routing so both native and /v1 paths see it.
        request.extra_params = _apply_num_ctx_default(
            request.model, request.extra_params, self._num_ctx_map
        )

        # When chat_think_off is enabled and the caller didn't set `think`,
        # default to think=False so the request routes through native /api/chat
        # (the only endpoint honoring think) for concise, non-reasoning output.
        if self._chat_think_off and "think" not in (request.extra_params or {}):
            request.extra_params = dict(request.extra_params or {})
            request.extra_params["think"] = False

        lf = self._create_langfuse(
            credentials.public_key,
            credentials.secret_key,
            host,
        )

        generation = _start_observation(
            lf,
            attribution,
            name="chat-completion",
            as_type="generation",
            model=request.model,
            input=request.messages,
            metadata={"stream": False},
        )

        # Hold one of the limited Ollama generation slots for the whole upstream
        # generation so two requests can't overlap on the 12GB GPU (which would
        # force an eviction/reload storm). The slot is normally acquired by the
        # ROUTE (acquire_generation_slot, with a queue timeout → 429) before
        # this method runs; when one is handed in we only release it (the
        # _GenerationSlot release is idempotent, so the route's defensive
        # release can't double-free). Direct callers (tests, library use)
        # acquire here as before.
        _sem = type(self)._ollama_concurrency_sem
        _slot = acquired_slot if acquired_slot is not None and acquired_slot.belongs_to(_sem) else None
        if _sem is not None and _slot is None:
            await _sem.acquire()
            _slot = _GenerationSlot(_sem)
        # Route to Ollama's native /api/chat when the caller explicitly
        # requests thinking control — the OpenAI-compat /v1 endpoint
        # silently ignores `think` and lets reasoning models burn the
        # entire max_tokens budget on hidden reasoning, surfacing as
        # an empty content response. See _wants_ollama_native().
        if _wants_ollama_native(request.extra_params):
            try:
                data = await self._ollama_native_chat(request, non_stream=True)
                _msg = data.get("choices", [{}])[0].get("message") or {}
                _tcs = {
                    i: {
                        "name": (tc.get("function") or {}).get("name", ""),
                        "arguments": (tc.get("function") or {}).get("arguments", ""),
                    }
                    for i, tc in enumerate(_msg.get("tool_calls") or [])
                }
                generation.update(
                    output=_trace_output(_msg.get("content", "") or "", _tcs),
                    usage_details={
                        "input_tokens": data.get("usage", {}).get("prompt_tokens", 0),
                        "output_tokens": data.get("usage", {}).get("completion_tokens", 0),
                        "total_tokens": data.get("usage", {}).get("total_tokens", 0),
                    },
                )
                generation.end()
            except Exception as e:
                generation.update(level="ERROR", status_message=str(e))
                generation.end()
                raise
            finally:
                if _slot is not None:
                    _slot.release()
                _schedule_flush(lf)
            return data

        try:
            kwargs = request.extra_params or {}
            response = await self._openai.chat.completions.create(
                model=request.model,
                messages=request.messages,
                stream=False,
                extra_body=kwargs,
            )

            _msg = response.choices[0].message
            _tcs = {
                i: {"name": tc.function.name, "arguments": tc.function.arguments or ""}
                for i, tc in enumerate(_msg.tool_calls or [])
            }
            generation.update(
                output=_trace_output(_msg.content or "", _tcs),
                usage_details={
                    "input_tokens": response.usage.prompt_tokens if response.usage else 0,
                    "output_tokens": response.usage.completion_tokens if response.usage else 0,
                    "total_tokens": response.usage.total_tokens if response.usage else 0,
                },
            )
            generation.end()
        except APIStatusError as e:
            # Ollama /v1 rejected the request body itself (most commonly
            # prompt+tools exceeding the runner's context). Convert to
            # UpstreamError with the upstream status so the client gets a
            # real 400 carrying Ollama's message instead of an unhandled
            # the raw openai exception escaping as a 500.
            msg = _extract_upstream_error_message(e)
            generation.update(level="ERROR", status_message=msg)
            generation.end()
            status = int(getattr(e, "status_code", 400) or 400)
            raise UpstreamError(f"ollama /v1 {status}: {msg}", status_code=status) from e
        except Exception as e:
            generation.update(level="ERROR", status_message=str(e))
            generation.end()
            raise
        finally:
            if _slot is not None:
                _slot.release()
            _schedule_flush(lf)

        data = response.model_dump()

        # Non-stream remap: same reasoning → content fallback as the streaming
        # path, for clients that only read `message.content`.
        if reasoning_as_content:
            for choice in data.get("choices", []):
                message = choice.get("message")
                if isinstance(message, dict) and not message.get("content"):
                    reasoning = message.get("reasoning")
                    if reasoning:
                        message["content"] = reasoning
                        # Clear `reasoning` — see the streaming path: leaving it
                        # set hands reasoning-aware clients the same text twice.
                        message["reasoning"] = ""

        if self._strip_thinking_tags:
            for choice in data.get("choices", []):
                message = choice.get("message")
                if isinstance(message, dict) and message.get("content"):
                    message["content"] = _strip_thinking_tags(message["content"])

        return data

    async def _ollama_native_chat(self, request: ChatRequest, non_stream: bool = True) -> dict:
        """Call Ollama's native /api/chat endpoint with full param support.

        Used when the caller sets `think` explicitly — the OpenAI-compat
        layer at /v1/chat/completions silently drops it. Returns the
        response translated to OpenAI chat-completion shape.
        """
        http = get_http_client()
        base = _ollama_native_base_url(self._upstream_base_url)
        url = f"{base}/api/chat"
        headers = {"Content-Type": "application/json"}
        if self._upstream_api_key:
            headers["Authorization"] = f"Bearer {self._upstream_api_key}"

        body = _build_ollama_native_body(
            request.model, request.messages, request.extra_params or {}
        )
        body["stream"] = False

        resp = None
        for attempt in range(_OLLAMA_GRAMMAR_RETRIES):
            try:
                resp = await http.post(url, headers=headers, json=body, timeout=600)
                resp.raise_for_status()
                break
            except httpx.HTTPStatusError as e:
                # Preserve the upstream status (4xx/5xx) rather than flattening to 502.
                # Read Ollama's error body — str(e) alone is just "400 Bad Request"
                # and hides the real cause (e.g. a tool schema Ollama rejects).
                err_text = ""
                with contextlib.suppress(Exception):
                    err_text = e.response.text.strip()[:1000]
                # Retry the intermittent llama.cpp grammar-cache 400 (same payload
                # succeeds ~100% on retry); only on the final attempt do we log the
                # real error and surface it. Non-transient 4xx/5xx surface at once.
                if (
                    _is_transient_grammar_400(e.response.status_code, err_text)
                    and attempt < _OLLAMA_GRAMMAR_RETRIES - 1
                ):
                    logger.warning(
                        "[ollama] transient grammar 400, retry %d/%d | model=%s tools=%d",
                        attempt + 1,
                        _OLLAMA_GRAMMAR_RETRIES,
                        request.model,
                        len(body.get("tools") or []),
                    )
                    continue
                logger.error(
                    "[ollama] /api/chat %s: %s | model=%s tools=%d msgs=%d",
                    e.response.status_code,
                    err_text,
                    request.model,
                    len(body.get("tools") or []),
                    len(request.messages),
                )
                with (
                    contextlib.suppress(Exception),
                    open(f"/tmp/ollama_bad_body_{int(time.time())}.json", "w") as f,
                ):
                    json.dump(body, f)
                raise UpstreamError(
                    f"ollama /api/chat {e.response.status_code}: {err_text}",
                    status_code=e.response.status_code,
                ) from e
            except httpx.TransportError as e:
                # Connection / timeout — no upstream response to forward.
                raise UpstreamError("Ollama native endpoint unreachable") from e

        payload = resp.json()
        return _ollama_native_to_openai(
            request.model, payload, strip_thinking_tags=self._strip_thinking_tags
        )

    async def _ollama_native_stream(
        self,
        request: ChatRequest,
        reasoning_as_content: bool | None = None,
        *,
        guard_from_first_token: bool = False,
    ) -> AsyncGenerator[str, None]:
        """Stream from Ollama's native /api/chat in OpenAI SSE shape."""
        reasoning_as_content = (
            self._reasoning_as_content if reasoning_as_content is None else reasoning_as_content
        )
        http = get_http_client()
        base = _ollama_native_base_url(self._upstream_base_url)
        url = f"{base}/api/chat"
        headers = {"Content-Type": "application/json"}
        if self._upstream_api_key:
            headers["Authorization"] = f"Bearer {self._upstream_api_key}"

        body = _build_ollama_native_body(
            request.model, request.messages, request.extra_params or {}
        )
        body["stream"] = True

        created = int(time.time())
        completion_id = f"chatcmpl-ollama-{int(time.time() * 1000)}"
        # Wall-clock guard start. A thinking model can run away past Ollama's
        # num_predict if the engine ignores the option, or fill a large cap with
        # 10+ minutes of reasoning. We abort upstream iteration once
        # max_generation_seconds elapses, emit a length finish + [DONE] so the
        # client sees a clean termination, and let the post-loop code run
        # normally. See Lever G / cloudflare-524-prompt-eval-ceiling.
        guard_start = time.monotonic()
        guard_tripped = False
        saw_content = False
        salvage_reasoning: list[str] = []
        # True once any chunk in THIS stream carried message.tool_calls. Ollama
        # split streams can emit the tool call on an earlier chunk and then a
        # terminal done chunk with done_reason="stop"; without this flag the
        # proxy would close the stream with finish_reason="stop" and
        # OpenAI-compat clients (OpenClaw) discard the already-emitted tool
        # call deltas. The finish_reason MUST be "tool_calls" if a call was
        # seen at any point in the stream.
        saw_tool_calls = False
        # Path-aware guard: for known-local callers (no Cloudflare 524 ceiling)
        # reset the clock on the first emitted token so a cold model load
        # (~88s for qwen3coder30b) doesn't consume the budget. No-op until the
        # first content/reasoning token arrives; if none ever does, the original
        # stream-open start still governs (safe total-cap fallback).
        guard_reset_done = False

        try:
            # Strip inline scaffolding tags (<thinking>/<analysis>/<plan>/…) the
            # finetune emits into content. Instantiated once per generator so the
            # state machine spans all chunks; flushed before [DONE]. A transient
            # grammar-400 retries before any content is consumed, so state is clean.
            tag_stripper = _ThinkingTagStripper() if self._strip_thinking_tags else None
            # Ollama reports token usage on the terminal ``done`` line
            # (prompt_eval_count / eval_count). Capture it here so we can emit
            # an OpenAI-shaped usage chunk before [DONE] — lets the trace record
            # real token counts instead of zeros.
            native_usage: dict | None = None
            # Open the stream, retrying Ollama's intermittent grammar-cache 400
            # (see _is_transient_grammar_400). The retry runs before any byte is
            # yielded, so it's transparent — StreamingResponse has already
            # committed 200 headers, which is fine (the client expects a stream).
            for attempt in range(_OLLAMA_GRAMMAR_RETRIES):
                async with http.stream(
                    "POST", url, headers=headers, json=body, timeout=600
                ) as resp:
                    if resp.status_code >= 400:
                        # Read Ollama's error body BEFORE the stream context closes.
                        err_bytes = await resp.aread()
                        err_text = err_bytes.decode(errors="replace").strip()[:1000]
                        if (
                            _is_transient_grammar_400(resp.status_code, err_text)
                            and attempt < _OLLAMA_GRAMMAR_RETRIES - 1
                        ):
                            logger.warning(
                                "[ollama] transient grammar 400, retry %d/%d | model=%s tools=%d",
                                attempt + 1,
                                _OLLAMA_GRAMMAR_RETRIES,
                                request.model,
                                len(body.get("tools") or []),
                            )
                            continue  # exits async with (closes resp), retries the for-loop
                        # Not transient, or retries exhausted: log the verbatim
                        # upstream error, dump the rejected tools for offline
                        # diagnosis, and end the stream with an error frame so the
                        # client sees a clean error, not a broken stream.
                        logger.error(
                            "[ollama] /api/chat %s: %s | model=%s tools=%d msgs=%d",
                            resp.status_code,
                            err_text,
                            request.model,
                            len(body.get("tools") or []),
                            len(request.messages),
                        )
                        # Dump the FULL body (tools + messages + options) so the exact
                        # failing payload can be replayed offline. Tools-only dumps proved
                        # insufficient: the 400 only reproduces with the real multi-turn
                        # context, not synthetic messages.
                        with (
                            contextlib.suppress(Exception),
                            open(f"/tmp/ollama_bad_body_{int(time.time())}.json", "w") as f,
                        ):
                            json.dump(body, f)
                        yield (
                            "data: "
                            + json.dumps(
                                {
                                    "error": {
                                        "type": _anthropic_err_type(resp.status_code),
                                        "message": (
                                            f"ollama /api/chat {resp.status_code}: {err_text}"
                                        ),
                                    }
                                }
                            )
                            + "\n\n"
                        )
                        return
                    async for line in resp.aiter_lines():
                        # Generation guard: abort upstream iteration if the
                        # stream has run past max_generation_seconds. Emits a
                        # synthetic length-finish + [DONE] downstream so the
                        # client terminates cleanly; collected_* still hold
                        # whatever was streamed before the trip. Don't raise —
                        # raising here would skip the post-loop usage emission.
                        if (
                            self._max_generation_seconds > 0
                            and not guard_tripped
                            # In generation mode (local caller) don't enforce the
                            # cap until the first token has arrived and reset the
                            # clock — cold model-load time is fully excluded. A
                            # truly hung load is backstopped by httpx's 600s timeout.
                            and (not guard_from_first_token or guard_reset_done)
                            and (time.monotonic() - guard_start) > self._max_generation_seconds
                        ):
                            guard_tripped = True
                            logger.warning(
                                "[ollama] generation guard tripped after %.1fs "
                                "(max_generation_seconds=%s) | model=%s — emitting length finish",
                                time.monotonic() - guard_start,
                                self._max_generation_seconds,
                                request.model,
                            )
                            data = {
                                "id": completion_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": request.model,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {},
                                        "finish_reason": "length",
                                    }
                                ],
                            }
                            yield f"data: {json.dumps(data)}\n\n"
                            break
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            chunk = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        msg = chunk.get("message", {}) or {}
                        content = msg.get("content", "") or ""
                        reasoning = msg.get("reasoning", "") or ""
                        # Reset the guard clock on the first emitted token (content
                        # or reasoning) so cold model-load time is excluded for local
                        # callers. One-shot; idempotent for the rest of the stream.
                        if (
                            guard_from_first_token
                            and not guard_reset_done
                            and (content or reasoning)
                        ):
                            guard_start = time.monotonic()
                            guard_reset_done = True
                        tool_calls = msg.get("tool_calls") or []
                        if tool_calls:
                            saw_tool_calls = True
                        if not content and reasoning and reasoning_as_content:
                            content = reasoning
                        if tag_stripper is not None and content:
                            content = tag_stripper.feed(content)

                        finish = None
                        if chunk.get("done"):
                            dr = chunk.get("done_reason")
                            if dr == "length" and not saw_tool_calls:
                                finish = "length"
                            elif dr == "tool_calls" or tool_calls or saw_tool_calls:
                                # saw_tool_calls covers the split-stream case:
                                # the call rode an earlier chunk, this terminal
                                # chunk says "stop". The client needs
                                # finish_reason="tool_calls" to act on it.
                                finish = "tool_calls"
                            else:
                                finish = "stop"
                            native_usage = {
                                "prompt_tokens": chunk.get("prompt_eval_count") or 0,
                                "completion_tokens": chunk.get("eval_count") or 0,
                            }

                        # Tool calls: Ollama emits them on message.tool_calls with
                        # empty content. Translate to OpenAI delta.tool_calls so the
                        # Anthropic translator can emit tool_use blocks. Without this
                        # the native stream path silently drops every tool call.
                        if tool_calls:
                            tc_deltas = []
                            for i, tc in enumerate(tool_calls):
                                fn = tc.get("function") or {}
                                tc_deltas.append(
                                    {
                                        "index": i,
                                        "id": tc.get("id") or f"call_{i}",
                                        "type": "function",
                                        "function": {
                                            "name": fn.get("name", ""),
                                            "arguments": _tool_args_to_str(fn.get("arguments")),
                                        },
                                    }
                                )
                            data = {
                                "id": completion_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": request.model,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {"tool_calls": tc_deltas},
                                        "finish_reason": finish,
                                    }
                                ],
                            }
                            yield f"data: {json.dumps(data)}\n\n"
                            if chunk.get("done"):
                                break
                            continue

                        if not content and not reasoning:
                            # Keep-alive or mid-stream empty delta; skip unless final.
                            if chunk.get("done"):
                                if finish is not None:
                                    data = {
                                        "id": completion_id,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": request.model,
                                        "choices": [
                                            {"index": 0, "delta": {}, "finish_reason": finish}
                                        ],
                                    }
                                    yield f"data: {json.dumps(data)}\n\n"
                                break
                            continue
                        # Build the delta. Three cases:
                        #  1. content present → emit it (unchanged).
                        #  2. content empty but reasoning present and we are NOT
                        #     folding → emit reasoning verbatim. This is the shim
                        #     path: the Anthropic translator reads delta.reasoning
                        #     and emits a thinking_delta block. Mirrors the non-
                        #     stream path (_ollama_native_to_openai) and the
                        #     OpenAI-compat stream path, both of which forward
                        #     reasoning. Without this the shim turns a reasoning-
                        #     only chunk into delta={} and the translator starves.
                        #  3. otherwise (no content, no reasoning, or fold already
                        #     happened above) → empty delta.
                        if content:
                            saw_content = True
                            delta = {"content": content}
                        elif reasoning and not reasoning_as_content:
                            if self._reasoning_salvage_on_empty:
                                salvage_reasoning.append(reasoning)
                            delta = {"reasoning": reasoning}
                        else:
                            delta = {}
                        data = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": request.model,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": delta,
                                    "finish_reason": finish,
                                }
                            ],
                        }
                        yield f"data: {json.dumps(data)}\n\n"
                        if chunk.get("done"):
                            break
                    break  # stream finished normally — exit the retry loop
        except httpx.TransportError:
            # Connection failed before/while streaming. Emit an SSE error frame
            # (StreamingResponse has already committed 200 headers by the time a
            # generator raises, so we can't switch to a 502 — an error event is
            # the correct SSE-client semantics) and end the stream cleanly.
            yield (
                "data: "
                + json.dumps(
                    {
                        "error": {
                            "type": "overloaded_error",
                            "message": "Ollama native endpoint unreachable",
                        }
                    }
                )
                + "\n\n"
            )
            return

        # Release any content the stripper held back (a tag boundary forming at
        # stream end, or trailing <plan> text) before the terminal [DONE].
        if tag_stripper is not None:
            tail = tag_stripper.flush()
            if tail:
                yield (
                    "data: "
                    + json.dumps(
                        {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": request.model,
                            "choices": [{"index": 0, "delta": {"content": tail}}],
                        }
                    )
                    + "\n\n"
                )

        # Reasoning salvage: the model produced ONLY reasoning and the fold
        # was disabled for this request. Re-emit it as content so the client
        # sees the model's actual output instead of an empty stream (which
        # agent loops surface as "no substantive output" → 502).
        if self._reasoning_salvage_on_empty and salvage_reasoning and not saw_content:
            salvaged = "".join(salvage_reasoning).strip()
            if salvaged:
                logger.warning(
                    "Salvaging reasoning-only stream as content (model=%s, %d chars)",
                    request.model,
                    len(salvaged),
                )
                yield (
                    "data: "
                    + json.dumps(
                        {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": request.model,
                            "choices": [{"index": 0, "delta": {"content": salvaged}}],
                        }
                    )
                    + "\n\n"
                )

        # Emit a terminal OpenAI-shaped usage chunk so downstream (the trace
        # collector in stream_chat_completion) can record real token counts.
        # Mirrors OpenAI's stream_options.include_usage final chunk: choices=[]
        # + usage. Without it, native streaming traces show 0 tokens.
        if native_usage:
            yield (
                "data: "
                + json.dumps(
                    {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": request.model,
                        "choices": [],
                        "usage": native_usage,
                    }
                )
                + "\n\n"
            )

        yield "data: [DONE]\n\n"

    async def open_v1_stream(self, request: ChatRequest, apply_max_tokens_floor: bool = True):
        """Open the /v1 (OpenAI-compat) upstream stream EAGERLY, before headers.

        Streaming routes call this BEFORE building the StreamingResponse, so an
        upstream rejection (openai.APIStatusError — e.g. prompt+tools larger
        than the runner's context) surfaces as a real HTTP 400 JSON error.
        Previously create() lived inside the SSE generator: once the 200 +
        text/event-stream headers were committed, the only way out was an
        aborted connection mid-chunked-response, which Cloudflare renders as
        a 520 (the 2026-08-22 openclaw incident).

        Applies the SAME request defaults as stream_chat_completion() (each
        idempotent) so the native-vs-/v1 routing decision made here is exactly
        the one the generator reaches later. Returns None when the request
        routes to Ollama's native /api/chat — that path opens its own
        connection inside its generator and its errors already raise
        UpstreamError. Raises UpstreamError(400) on upstream rejection; the
        ROUTE is then responsible for releasing the acquired generation slot.
        """
        if apply_max_tokens_floor:
            request.extra_params = _apply_max_tokens_floor(
                request.extra_params, self._max_tokens_floor
            )
        request.extra_params = _apply_num_ctx_default(
            request.model, request.extra_params, self._num_ctx_map
        )
        if self._chat_think_off and "think" not in (request.extra_params or {}):
            request.extra_params = dict(request.extra_params or {})
            request.extra_params["think"] = False
        if _wants_ollama_native(request.extra_params):
            return None
        kwargs = dict(request.extra_params or {})
        # Mirror the generator's create call exactly (incl. include_usage) so
        # the pre-opened stream is indistinguishable from a self-opened one.
        so = dict(kwargs.get("stream_options") or {})
        so.setdefault("include_usage", True)
        kwargs["stream_options"] = so
        try:
            return await self._openai.chat.completions.create(
                model=request.model,
                messages=request.messages,
                stream=True,
                extra_body=kwargs,
            )
        except APIStatusError as e:
            msg = _extract_upstream_error_message(e)
            status = int(getattr(e, "status_code", 400) or 400)
            raise UpstreamError(f"ollama /v1 {status}: {msg}", status_code=status) from e

    async def stream_chat_completion(
        self,
        credentials: Credentials,
        request: ChatRequest,
        host: str,
        apply_max_tokens_floor: bool = True,
        reasoning_as_content: bool | None = None,
        *,
        guard_from_first_token: bool = False,
        acquired_slot: "_GenerationSlot | None" = None,
        attribution: TraceAttribution | None = None,
        preopened_stream=None,
    ) -> AsyncGenerator[str, None]:
        """Execute streaming chat completion with Langfuse tracing.

        Yields SSE-formatted chunks. Collects content for tracing after stream ends.

        ``preopened_stream``: a /v1 stream already opened by the route via
        open_v1_stream() so upstream 400s happen before SSE headers commit.
        None means "open inside" (direct callers, tests, native routing).
        """
        # Per-request override (X-Reasoning-As-Content header) wins over the
        # global default; None keeps Settings.reasoning_as_content.
        reasoning_as_content = (
            self._reasoning_as_content if reasoning_as_content is None else reasoning_as_content
        )
        # Apply max_tokens floor before any routing decision — see chat_completion().
        # The Anthropic shim path passes apply_max_tokens_floor=False.
        if apply_max_tokens_floor:
            request.extra_params = _apply_max_tokens_floor(
                request.extra_params, self._max_tokens_floor
            )
        # Per-model default num_ctx — same as chat_completion(); idempotent, so
        # safe even when open_v1_stream already applied it to this request.
        request.extra_params = _apply_num_ctx_default(
            request.model, request.extra_params, self._num_ctx_map
        )

        # When chat_think_off is enabled and the caller didn't set `think`,
        # default to think=False so the request routes through native /api/chat
        # (the only endpoint honoring think) for concise, non-reasoning output.
        if self._chat_think_off and "think" not in (request.extra_params or {}):
            request.extra_params = dict(request.extra_params or {})
            request.extra_params["think"] = False

        # Hold one of the limited Ollama generation slots for the whole upstream
        # stream (across yields) so two generations can't overlap on the 12GB
        # GPU. The slot is now acquired by the ROUTE (acquire_generation_slot)
        # before the StreamingResponse is built, so a queue timeout surfaces as
        # a real HTTP 429 instead of a hang after SSE headers commit. This
        # generator only releases it (idempotently). Kept for direct callers
        # (tests, library use): when no slot is handed in, acquire here.
        # Acquired BEFORE the langfuse setup below so that setup failure can
        # release it (the generator body runs after SSE headers commit, where
        # the route's defensive except can no longer help).
        _sem = type(self)._ollama_concurrency_sem
        _slot = acquired_slot if acquired_slot is not None and acquired_slot.belongs_to(_sem) else None
        if _sem is not None and _slot is None:
            await _sem.acquire()
            _slot = _GenerationSlot(_sem)

        # These two setup calls run inside the SSE generator — i.e. after the
        # 200 + text/event-stream headers are committed. If either raises,
        # release the held slot AND close the route's pre-opened upstream
        # stream before re-raising; the inner try/finally blocks further down
        # only cover their own bodies, not this preamble.
        try:
            lf = self._create_langfuse(
                credentials.public_key,
                credentials.secret_key,
                host,
            )

            generation = _start_observation(
                lf,
                attribution,
                name="chat-completion",
                as_type="generation",
                model=request.model,
                input=request.messages,
                metadata={"stream": True},
            )
        except Exception:
            if _slot is not None:
                _slot.release()
            if preopened_stream is not None:
                with contextlib.suppress(Exception):
                    await preopened_stream.close()
            raise
        # Native routing for the same reason as the non-streaming path —
        # Ollama's /v1 endpoint silently ignores `think` and lets reasoning
        # models emit on `delta.reasoning` with empty `delta.content`. See
        # _wants_ollama_native() and chat_completion() for the full rationale.
        if _wants_ollama_native(request.extra_params):
            collected_content = []
            collected_reasoning = []
            collected_tool_calls: dict = {}
            captured_usage: dict | None = None
            native_gen = self._ollama_native_stream(
                request,
                reasoning_as_content=reasoning_as_content,
                guard_from_first_token=guard_from_first_token,
            )
            try:
                async for sse_chunk in native_gen:
                    yield sse_chunk
                    # Pull the delta text back out for tracing. Format matches
                    # what _ollama_native_stream emits (content and/or reasoning,
                    # plus a terminal choices=[] usage chunk).
                    if sse_chunk.startswith("data: ") and sse_chunk != "data: [DONE]\n\n":
                        try:
                            payload = json.loads(sse_chunk[6:])
                        except json.JSONDecodeError:
                            payload = None
                        if isinstance(payload, dict):
                            if payload.get("usage"):
                                captured_usage = payload["usage"]
                            for choice in payload.get("choices") or []:
                                delta = choice.get("delta") or {}
                                if delta.get("content"):
                                    collected_content.append(delta["content"])
                                if delta.get("reasoning"):
                                    collected_reasoning.append(delta["reasoning"])
                                if delta.get("tool_calls"):
                                    _accumulate_tool_call(collected_tool_calls, delta["tool_calls"])
            except Exception as e:
                generation.update(level="ERROR", status_message=str(e))
                raise
            finally:
                if _slot is not None:
                    _slot.release()
                # The shim's translator breaks on finish_reason and aclose()s
                # this generator, throwing GeneratorExit into the yield above
                # (BaseException, so the except above doesn't catch it; only
                # this finally runs). The terminal usage chunk is emitted AFTER
                # the finish chunk, so the consumer never reads it — drain the
                # upstream here so the trace still records real token usage.
                # collected_* are populated incrementally as each chunk is
                # yielded, so they hold the full text by teardown.
                if captured_usage is None:
                    with contextlib.suppress(Exception):
                        async for extra in native_gen:
                            if extra.startswith("data: ") and extra != "data: [DONE]\n\n":
                                try:
                                    p = json.loads(extra[6:])
                                except json.JSONDecodeError:
                                    p = None
                                if isinstance(p, dict) and p.get("usage"):
                                    captured_usage = p["usage"]
                                    break
                output = _trace_output("".join(collected_content), collected_tool_calls)
                if not output and collected_reasoning and not reasoning_as_content:
                    output = "".join(collected_reasoning)
                update_kwargs: dict = {"output": output}
                if captured_usage:
                    update_kwargs["usage_details"] = {
                        "input_tokens": captured_usage.get("prompt_tokens", 0),
                        "output_tokens": captured_usage.get("completion_tokens", 0),
                    }
                generation.update(**update_kwargs)
                generation.end()
                _schedule_flush(lf)
            return

        collected_content = []
        collected_tool_calls: dict = {}
        captured_usage: dict | None = None

        try:
            stream = preopened_stream
            if stream is None:
                kwargs = dict(request.extra_params or {})
                # Ask Ollama for a terminal usage chunk (choices=[] + usage) so the
                # trace records real token counts instead of zeros. Mirrors what the
                # native /api/chat path emits from prompt_eval_count/eval_count.
                so = dict(kwargs.get("stream_options") or {})
                so.setdefault("include_usage", True)
                kwargs["stream_options"] = so
                try:
                    stream = await self._openai.chat.completions.create(
                        model=request.model,
                        messages=request.messages,
                        stream=True,
                        extra_body=kwargs,
                    )
                except APIStatusError as e:
                    # Same conversion as the non-stream path. For ROUTE callers
                    # this is unreachable in practice (open_v1_stream already
                    # surfaced the 400 pre-headers); it covers direct callers.
                    msg = _extract_upstream_error_message(e)
                    status = int(getattr(e, "status_code", 400) or 400)
                    raise UpstreamError(
                        f"ollama /v1 {status}: {msg}", status_code=status
                    ) from e
            tag_stripper = _ThinkingTagStripper() if self._strip_thinking_tags else None
            # Generation guard: same lever as the native path (Lever G). Breaks
            # the upstream iteration and emits a length finish + [DONE] so a
            # runaway /v1 stream (rare — /v1 ignores think, but a reasoning
            # model can still ramble on max_tokens=32000) can't hang the client
            # past max_generation_seconds. See _ollama_native_stream for details.
            guard_start = time.monotonic()
            guard_tripped = False
            # Path-aware guard (see _ollama_native_stream): reset on first token
            # for local callers so cold load time is excluded.
            guard_reset_done = False

            async for chunk in stream:
                if (
                    self._max_generation_seconds > 0
                    and not guard_tripped
                    and (not guard_from_first_token or guard_reset_done)
                    and (time.monotonic() - guard_start) > self._max_generation_seconds
                ):
                    guard_tripped = True
                    logger.warning(
                        "[openai-compat] generation guard tripped after %.1fs "
                        "(max_generation_seconds=%s) | model=%s — emitting length finish",
                        time.monotonic() - guard_start,
                        self._max_generation_seconds,
                        request.model,
                    )
                    length_data = {
                        "id": "chatcmpl-guard",
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": request.model,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
                    }
                    yield f"data: {json.dumps(length_data)}\n\n"
                    break
                data = json.loads(chunk.model_dump_json())

                # Reset the guard clock on the first emitted token (content or
                # reasoning) so cold model-load time is excluded for local callers.
                if guard_from_first_token and not guard_reset_done:
                    for _choice in data.get("choices") or []:
                        _delta = _choice.get("delta") or {}
                        if _delta.get("content") or _delta.get("reasoning"):
                            guard_start = time.monotonic()
                            guard_reset_done = True
                            break

                # Remap reasoning → content for clients that only read `content`.
                # Ollama's /v1 endpoint streams reasoning-model output in
                # `delta.reasoning` with `delta.content` empty; without this,
                # such clients see an empty stream and abort (stop_reason=length).
                if reasoning_as_content and data.get("choices"):
                    for choice in data["choices"]:
                        delta = choice.get("delta")
                        if not isinstance(delta, dict):
                            continue
                        reasoning = delta.get("reasoning")
                        if reasoning and not delta.get("content"):
                            delta["content"] = reasoning
                            # Clear `reasoning` so a reasoning-aware client
                            # doesn't receive the same token in BOTH fields —
                            # that double-renders every thinking token (once in
                            # its thinking panel, once in the answer). The fold
                            # is for content-only clients; once we've copied it
                            # over, the reasoning stream must go silent.
                            delta["reasoning"] = ""

                # Capture usage (terminal chunk) and streaming tool_calls so the
                # trace can record real token counts and show what tool was
                # called (tool-call turns have no text content of their own).
                if data.get("usage"):
                    captured_usage = data["usage"]
                if data.get("choices"):
                    for choice in data["choices"]:
                        delta = choice.get("delta")
                        if isinstance(delta, dict) and delta.get("tool_calls"):
                            _accumulate_tool_call(collected_tool_calls, delta["tool_calls"])

                # Strip inline scaffolding tags (<thinking>/<plan>/…) from
                # content deltas and collect the (stripped) text for tracing.
                if data.get("choices"):
                    for choice in data["choices"]:
                        delta = choice.get("delta")
                        if not isinstance(delta, dict):
                            continue
                        c = delta.get("content")
                        if not c:
                            continue
                        if tag_stripper is not None:
                            c = tag_stripper.feed(c)
                            if c:
                                delta["content"] = c
                            else:
                                # Held back or inside a muted block — drop the
                                # content key rather than emit an empty one.
                                delta.pop("content", None)
                        collected_content.append(c or "")

                yield f"data: {json.dumps(data)}\n\n"

            # Release any content the stripper held back before terminating.
            if tag_stripper is not None:
                tail = tag_stripper.flush()
                if tail:
                    tail_data = {
                        "id": "chatcmpl-strip",
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": request.model,
                        "choices": [{"index": 0, "delta": {"content": tail}}],
                    }
                    collected_content.append(tail)
                    yield f"data: {json.dumps(tail_data)}\n\n"

            yield "data: [DONE]\n\n"

        except Exception as e:
            generation.update(level="ERROR", status_message=str(e))
            raise
        finally:
            if _slot is not None:
                _slot.release()
            # Record output BEFORE end(), in finally. See the native-stream path
            # for the full rationale: reasoning-aware clients (the Anthropic
            # shim's translator) break on finish_reason and aclose() this
            # generator, throwing GeneratorExit into the yield — which skips any
            # post-loop update (GeneratorExit is BaseException, not caught by the
            # except above). Without this, OpenAI-compat streaming traces would
            # record output=NULL whenever the consumer closed early. Tool calls
            # are appended via _trace_output so tool-call turns aren't empty.
            #
            # The terminal usage chunk (stream_options.include_usage) arrives
            # AFTER finish_reason, so the consumer never reads it — drain the
            # upstream here so the trace records real token usage. Suppress: if
            # the connection is already gone, usage simply stays unset.
            if captured_usage is None:
                with contextlib.suppress(Exception):
                    async for extra_chunk in stream:
                        d = json.loads(extra_chunk.model_dump_json())
                        if d.get("usage"):
                            captured_usage = d["usage"]
                            break
            output = _trace_output("".join(collected_content), collected_tool_calls)
            update_kwargs: dict = {"output": output}
            if captured_usage:
                update_kwargs["usage_details"] = {
                    "input_tokens": captured_usage.get("prompt_tokens", 0),
                    "output_tokens": captured_usage.get("completion_tokens", 0),
                }
            generation.update(**update_kwargs)
            generation.end()
            _schedule_flush(lf)

    async def embedding(
        self,
        credentials: Credentials,
        request: EmbeddingRequest,
        host: str,
    ) -> dict:
        """Execute embedding with Langfuse tracing."""
        lf = self._create_langfuse(
            credentials.public_key,
            credentials.secret_key,
            host,
        )

        generation = lf.start_observation(
            name="embedding",
            as_type="generation",
            model=request.model,
            input=request.input,
        )

        try:
            kwargs = request.extra_params or {}
            response = await self._openai.embeddings.create(
                model=request.model,
                input=request.input,
                **kwargs,
            )

            generation.update(
                output={"usage": response.usage.model_dump() if response.usage else None},
            )
            generation.end()
        except Exception as e:
            generation.update(level="ERROR", status_message=str(e))
            generation.end()
            raise
        finally:
            _schedule_flush(lf)

        return response.model_dump()

    async def response(
        self,
        credentials: Credentials,
        request: ResponsesRequest,
        host: str,
    ) -> tuple[dict, int]:
        """Execute non-streaming Responses API call with Langfuse tracing."""
        lf = self._create_langfuse(
            credentials.public_key,
            credentials.secret_key,
            host,
        )

        generation = lf.start_observation(
            name="response",
            as_type="generation",
            model=request.model,
            input=_extract_input_text(request.input),
            metadata={"stream": False},
        )

        try:
            http = get_http_client()
            url = f"{self._upstream_base_url}/responses"
            headers = {"Content-Type": "application/json"}
            if self._upstream_api_key:
                headers["Authorization"] = f"Bearer {self._upstream_api_key}"
            body = {"model": request.model, "input": request.input}
            if request.extra_params:
                body.update(request.extra_params)

            resp = await http.post(url, headers=headers, json=body, timeout=120)
            response_data = resp.json()

            usage = response_data.get("usage", {})
            generation.update(
                output=_extract_output_text(response_data),
                usage_details={
                    "input_tokens": usage.get("input_tokens", 0),
                    "output_tokens": usage.get("output_tokens", 0),
                    "total_tokens": usage.get("total_tokens", 0),
                },
            )
            generation.end()
        except Exception as e:
            generation.update(level="ERROR", status_message=str(e))
            generation.end()
            if isinstance(e, httpx.TransportError):
                raise UpstreamError("Upstream responses endpoint unreachable") from e
            raise
        finally:
            _schedule_flush(lf)

        return response_data, resp.status_code

    async def stream_response(
        self,
        credentials: Credentials,
        request: ResponsesRequest,
        host: str,
    ) -> AsyncGenerator[str, None]:
        """Execute streaming Responses API call with Langfuse tracing.

        Forwards raw SSE events from upstream. Collects text deltas and usage
        from the response.completed event for Langfuse tracing.
        """
        lf = self._create_langfuse(
            credentials.public_key,
            credentials.secret_key,
            host,
        )

        generation = lf.start_observation(
            name="response",
            as_type="generation",
            model=request.model,
            input=_extract_input_text(request.input),
            metadata={"stream": True},
        )

        collected_deltas = []
        usage_data = {}

        try:
            http = get_http_client()
            url = f"{self._upstream_base_url}/responses"
            headers = {"Content-Type": "application/json"}
            if self._upstream_api_key:
                headers["Authorization"] = f"Bearer {self._upstream_api_key}"
            body = {"model": request.model, "input": request.input, "stream": True}
            if request.extra_params:
                body.update(request.extra_params)

            buffer = ""
            async with http.stream("POST", url, headers=headers, json=body, timeout=120) as resp:
                async for chunk in resp.aiter_text():
                    yield chunk
                    buffer += chunk
                    while "\n\n" in buffer:
                        event_text, buffer = buffer.split("\n\n", 1)
                        for line in event_text.split("\n"):
                            if line.startswith("data: "):
                                try:
                                    data = json.loads(line[6:])
                                    if data.get("type") == "response.output_text.delta":
                                        collected_deltas.append(data.get("delta", ""))
                                    elif data.get("type") == "response.completed":
                                        response_obj = data.get("response", {})
                                        usage_data = response_obj.get("usage", {})
                                except json.JSONDecodeError:
                                    pass

            generation.update(
                output="".join(collected_deltas),
                usage_details={
                    "input_tokens": usage_data.get("input_tokens", 0),
                    "output_tokens": usage_data.get("output_tokens", 0),
                    "total_tokens": usage_data.get("total_tokens", 0),
                },
            )
            generation.end()
        except httpx.TransportError as e:
            # Connection failed before the stream produced anything. Emit an SSE
            # error event and end the stream at HTTP 200 — StreamingResponse has
            # already committed its headers by the time a generator raises, so a
            # 502 is impossible mid-stream; an error frame is the correct SSE
            # semantics. ConnectError fires at `async with` entry, before any
            # data chunk, so the client never sees partial content.
            generation.update(level="ERROR", status_message=str(e))
            generation.end()
            err = json.dumps(
                {
                    "type": "error",
                    "error": {
                        "message": "Upstream responses endpoint unreachable",
                        "type": "upstream_connection_error",
                    },
                }
            )
            yield f"event: error\ndata: {err}\n\n"
            return
        except Exception as e:
            generation.update(level="ERROR", status_message=str(e))
            generation.end()
            raise
        finally:
            _schedule_flush(lf)
