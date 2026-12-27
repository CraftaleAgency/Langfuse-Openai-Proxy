"""Multi-upstream routing: per-model upstream selection.

Routes individual model names to a secondary OpenAI-compatible upstream
(the Loyal ternary llama.cpp sidecar) while everything else keeps the
default Ollama upstream. The model-map syntax carries the target:

    ANTHROPIC_MODEL_MAP / UPSTREAM_MODEL_MAP entries gain an optional
    `@upstream-id` suffix on the physical model:

        loyal-qwen3-27b@loyal          -> sidecar upstream "loyal"
        claude-haiku-*:qwen3.5-abl:9b  -> default upstream (unchanged)

Upstream definitions come from UPSTREAMS_JSON (see Settings.upstreams).

Design notes:
- Zero changes to TracingService's generation/tracing pipeline: a
  subclass reuses the base instance's wiring and swaps only the OpenAI
  transport client; validate_model becomes a fail-open /v1/models probe
  (llama-server has no Ollama /api/tags catalog).
- Thinking: llama-server is asked for reasoning_format=none (inline
  <think> tags in content) via extra_body injection here; the shared
  _ThinkingTagStripper already strips <think> blocks from content, so
  Odysseus's content-only pipeline sees clean answers with zero delta
  translation.
- Ollama-specific extra params (think, options.num_ctx, ...) must NOT
  reach llama-server: it rejects unknown bodies? Actually it ignores
  unknown JSON fields, but `think` semantics don't exist there — the
  wrapper drops them to keep the request honest.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

from openai import AsyncOpenAI

from ..infrastructure.openai_client import create_openai_client
from ..domain.errors import UpstreamError
from ..domain.services import TracingService

logger = logging.getLogger(__name__)

# `model@upstream` suffix on the physical model of a map entry.
_UPSTREAM_SUFFIX = re.compile(r"@([A-Za-z0-9_-]+)$")

# Ollama-native extras that mean nothing to llama-server. Dropped so the
# sidecar never sees them (it tolerates unknown fields, but `think` values
# would silently change nothing while suggesting semantics it lacks).
_OLLAMA_ONLY_PARAMS = ("think",)


def split_upstream_suffix(physical: str) -> tuple[str, str | None]:
    """Split `model@upstream` into (model, upstream_id | None)."""
    m = _UPSTREAM_SUFFIX.search(physical)
    if not m:
        return physical, None
    return physical[: m.start()], m.group(1)


@dataclass(frozen=True)
class Upstream:
    """One OpenAI-compatible upstream backend."""

    id: str
    base_url: str
    api_key: str = ""


def parse_upstreams(raw: str) -> dict[str, Upstream]:
    """Parse UPSTREAMS_JSON into {id: Upstream}.

    Expected shape:
        [{"id": "loyal", "baseUrl": "http://100.114.143.24:11435/v1",
          "apiKey": "..."}, ...]

    Malformed entries are dropped with a warning: an operator typo in one
    upstream must not crash the whole proxy at startup.
    """
    out: dict[str, Upstream] = {}
    if not raw:
        return out
    try:
        entries = json.loads(raw)
    except json.JSONDecodeError as e:
        logger.warning("UPSTREAMS_JSON is not valid JSON (%s); ignoring", e)
        return out
    if not isinstance(entries, list):
        logger.warning("UPSTREAMS_JSON must be a JSON list; ignoring")
        return out
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        uid = str(entry.get("id") or "").strip()
        base = str(entry.get("baseUrl") or "").strip()
        if not uid or not base:
            continue
        out[uid] = Upstream(id=uid, base_url=base, api_key=str(entry.get("apiKey") or ""))
    return out


def resolve_upstream_for_model(
    model_map: dict[str, str],
    upstreams: dict[str, Upstream],
    requested: str,
    default_physical: str,
) -> tuple[str, Upstream | None]:
    """Resolve an incoming model name to (physical_model, upstream).

    Mirrors the shim's resolution order (exact match first, then
    trailing-`*` globs, then default) on the map passed in. The
    `@upstream` suffix decides the backend; a suffix naming an unknown
    upstream is treated as absent (default upstream) with a warning.
    """
    physical = default_physical
    if requested in model_map:
        physical = model_map[requested]
    else:
        for pattern, target in model_map.items():
            if pattern.endswith("*") and requested.startswith(pattern[:-1]):
                physical = target
                break

    model, uid = split_upstream_suffix(physical)
    if uid is None:
        return model, None
    upstream = upstreams.get(uid)
    if upstream is None:
        logger.warning("model %r names unknown upstream %r; using default", requested, uid)
        return model, None
    return model, upstream


class SidecarTracingService(TracingService):
    """TracingService pinned to a secondary OpenAI-compatible upstream.

    Inherits the whole generation/tracing/streaming pipeline unchanged by
    reusing the base instance's wiring; only the transport differs: a
    dedicated AsyncOpenAI client pointing at the sidecar, a fail-open
    model check (no /api/tags there), Ollama-only params stripped, and
    reasoning_format=none so thinking flows as inline <think> tags the
    existing stripper already handles.
    """

    def __init__(self, base: TracingService, upstream: Upstream):
        # Reuse the base service's wiring wholesale (langfuse factory,
        # limits, config flags) and swap only the transport client.
        self.__dict__.update(base.__dict__)
        self._openai = create_openai_client(upstream.base_url, upstream.api_key)
        self._sidecar_base_url = upstream.base_url
        # Never native-route: /api/chat exists only on Ollama. This instance
        # flag wins over the inherited chat_think_off setting.
        self._chat_think_off = False

    async def validate_model(self, model: str) -> None:
        """Probe the sidecar's /v1/models; fail-open on probe errors."""
        try:
            models = await self._openai.models.list()
        except Exception as e:  # noqa: BLE001 - fail-open by contract
            logger.warning("sidecar model probe failed (%s); failing open", e)
            return
        if not any(m.id == model for m in models.data):
            # UpstreamError (not a custom class): the registered handler maps
            # it to a clean 404 for the client, same contract as Ollama's.
            raise UpstreamError(
                f"model '{model}' not found on sidecar upstream (see GET /v1/models)",
                status_code=404,
            )

    @staticmethod
    def _prepare_request(params: dict | None) -> dict | None:
        """Drop Ollama-only extras, pin reasoning_format for clean content.

        `ollama_native` is dropped too: it would send the shared pipeline
        down the /api/chat path, which exists only on Ollama.
        """
        if not params:
            return params
        out = {k: v for k, v in params.items() if k not in (*_OLLAMA_ONLY_PARAMS, "ollama_native")}
        # llama-server: reasoning_format=none keeps thoughts INLINE in content
        # as <think> tags; the shared _ThinkingTagStripper removes them, and
        # content-only clients (Odysseus) just see the answer.
        so = out.get("reasoning_format")
        if so is None:
            out["reasoning_format"] = "none"
        return out
