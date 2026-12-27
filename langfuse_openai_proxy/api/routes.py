"""FastAPI route handlers.

All endpoint definitions, credential parsing, and request/response handling.
Delegates business logic to TracingService.
"""

import json

import httpx
from fastapi import APIRouter, Depends, Header, Request
from fastapi.responses import Response, StreamingResponse

from ..domain.errors import InvalidCredentialsError, MissingCredentialsError, UpstreamError
from ..domain.models import (
    ChatRequest,
    Credentials,
    EmbeddingRequest,
    ResponsesRequest,
    merge_attribution,
    parse_combined_credentials,
    sanitize_attribution,
)
from ..domain.services import TracingService
from ..infrastructure.config import Settings
from ..infrastructure.host_validation import validate_langfuse_host
from ..infrastructure.openai_client import create_openai_client, get_http_client
from .dependencies import get_settings, get_tracing_service, is_local_request

router = APIRouter()


def _extract_by_prefix(raw: str) -> Credentials | None:
    """Extract keys by finding pk-lf- and sk-lf- prefixes in a concatenated string.

    Thin wrapper over the shared domain helper so the OpenAI chat path and the
    Anthropic shim parse combined credentials identically.
    """
    return parse_combined_credentials(raw)


def parse_credentials(
    authorization: str | None,
    x_langfuse_public_key: str | None,
    query_public_key: str | None = None,
) -> Credentials:
    """Extract Langfuse public_key and secret_key from request headers.

    Supports multiple formats:
      - Separated: Authorization: Bearer <public_key>|<secret_key> (also , or :)
      - Concatenated: Authorization: Bearer pk-lf-...sk-lf-... (prefix detection)
      - Separate: Authorization: Bearer <secret_key> + X-Langfuse-Public-Key header
      - Query param: Authorization: Bearer <secret_key> + ?langfuse_pk=<public_key>

    Raises:
        MissingCredentialsError: If credentials are missing or incomplete
    """
    raw = (authorization or "").removeprefix("Bearer ").strip()
    if "|" in raw:
        public_key, secret_key = raw.split("|", 1)
        return Credentials(public_key=public_key.strip(), secret_key=secret_key.strip())

    if "," in raw:
        public_key, secret_key = raw.split(",", 1)
        return Credentials(public_key=public_key.strip(), secret_key=secret_key.strip())

    if ":" in raw:
        public_key, secret_key = raw.split(":", 1)
        return Credentials(public_key=public_key.strip(), secret_key=secret_key.strip())

    # Try prefix-based extraction (e.g., pk-lf-abc...sk-lf-xyz)
    creds = _extract_by_prefix(raw)
    if creds:
        return creds

    secret_key = raw
    public_key = (x_langfuse_public_key or query_public_key or "").strip()

    if not secret_key or not public_key:
        raise MissingCredentialsError(
            "Missing Langfuse credentials."
            " Provide Authorization header (secret key)"
            " and X-Langfuse-Public-Key header."
        )

    return Credentials(public_key=public_key, secret_key=secret_key)


def _enforce_env_credentials(credentials: Credentials, settings: Settings) -> None:
    """Fail-closed credential check for single-tenant deployments.

    Only active when REQUIRE_ENV_CREDENTIALS is enabled AND both env keys are
    configured. The request's parsed public/secret key pair must match
    LANGFUSE_PUBLIC_KEY/LANGFUSE_SECRET_KEY exactly; anything else raises
    InvalidCredentialsError → 401 before any upstream call or generation slot
    is acquired. Mirrors the Anthropic shim's fail-closed contract
    (_resolve_anthropic_credentials): a leaked or rotated-away key must not be
    able to drive the upstream GPU even if the proxy itself stays up.
    """
    if not settings.require_env_credentials:
        return
    if not settings.langfuse_secret_key:
        # Misconfigured enforcement — fail closed rather than allow all.
        raise InvalidCredentialsError(
            "Credential enforcement requested but LANGFUSE_SECRET_KEY is not configured"
        )
    if (
        credentials.secret_key != settings.langfuse_secret_key
        or credentials.public_key != settings.langfuse_public_key
    ) and settings.extra_authorized_keys.get(credentials.public_key) != credentials.secret_key:
        raise InvalidCredentialsError("Invalid Langfuse credentials")


@router.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "ok"}


@router.get("/v1/models")
async def list_models(
    request: Request,
    authorization: str | None = Header(None),
    x_langfuse_public_key: str | None = Header(None, alias="X-Langfuse-Public-Key"),
    settings: Settings = Depends(get_settings),
):
    """Proxy model list from upstream, adding Ollama's bare-name aliases.

    Ollama's /v1/models only lists fully-qualified names (e.g. fast-nt:latest)
    while Ollama itself happily resolves the bare stem (fast-nt). Clients that
    hardcode a bare name then see a "model" in the list that looks absent, and
    can't validate their config against the listing. Add each listed model's
    bare stem as a sibling entry so the advertised surface matches what the
    server actually accepts.
    """
    credentials = parse_credentials(
        authorization, x_langfuse_public_key, request.query_params.get("langfuse_pk")
    )
    _enforce_env_credentials(credentials, settings)
    openai = create_openai_client(settings.upstream_base_url, settings.upstream_api_key)
    models = await openai.models.list()
    data = models.model_dump()

    seen = {m.get("id") for m in data.get("data") or []}
    entries_by_id = {m.get("id"): m for m in data.get("data") or []}
    for m in data.get("data") or []:
        mid = m.get("id") or ""
        stem = mid.rsplit(":", 1)[0]
        # Owned/created is preserved so the alias sorts with its origin.
        if stem and stem != mid and stem not in seen:
            data["data"].append({**m, "id": stem})
            seen.add(stem)
    # MODEL_ALIAS transition names are accepted by the chat route (remapped to
    # their target before routing), so advertise them alongside their target —
    # otherwise a config-validating client sees its configured name as missing.
    for alias, target in settings.model_aliases.items():
        if alias not in seen and target in entries_by_id:
            data["data"].append({**entries_by_id[target], "id": alias})
            seen.add(alias)

    # Multi-upstream: models mapped to secondary upstreams (@id suffix) are
    # served by those backends, so advertise them here too — Odysseus's UI
    # reads this list and would otherwise never show the sidecar models.
    import time as _time

    from .multi_upstream import split_upstream_suffix

    for pattern, physical in settings.upstream_model_map.items():
        # Exact entries only: globs are incoming-name patterns, not listable ids.
        if pattern.endswith("*"):
            continue
        model_id, uid = split_upstream_suffix(physical)
        if uid not in settings.upstreams or model_id in seen:
            continue
        data["data"].append(
            {
                "id": model_id,
                "object": "model",
                "created": int(_time.time()),
                "owned_by": f"upstream:{uid}",
            }
        )
        seen.add(model_id)
    return data


@router.get("/v1/models/{model}")
async def get_model(
    model: str,
    request: Request,
    authorization: str | None = Header(None),
    x_langfuse_public_key: str | None = Header(None, alias="X-Langfuse-Public-Key"),
    settings: Settings = Depends(get_settings),
):
    """Proxy single model info from upstream, with list fallback. Requires authentication."""
    credentials = parse_credentials(
        authorization, x_langfuse_public_key, request.query_params.get("langfuse_pk")
    )
    _enforce_env_credentials(credentials, settings)
    openai = create_openai_client(settings.upstream_base_url, settings.upstream_api_key)

    # Try direct lookup first
    try:
        result = await openai.models.retrieve(model)
        return result.model_dump()
    except Exception:
        pass

    # Fallback: filter from list (some backends don't support single lookup)
    models = await openai.models.list()
    for m in models.data:
        if m.id == model:
            return m.model_dump()

    return {"error": {"message": f"Model {model} not found"}}


def _parse_reasoning_as_content(value: str | None) -> bool | None:
    """Parse the X-Reasoning-As-Content header into a tri-state bool.

    True/False forces fold-on/fold-off for this one request; None (header
    absent or unrecognized) falls back to the service default
    (Settings.reasoning_as_content). A reasoning-aware client sends ``false``
    to receive reasoning in its own SSE field instead of folded into content,
    so its thinking panel is populated and the answer stream stays clean —
    without affecting content-only clients that rely on the global fold.
    """
    if value is None:
        return None
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    return None



def _parse_attribution(
    body: dict,
    x_trace_name: str | None,
    x_session_id: str | None,
    x_user_id: str | None,
    x_tags: str | None,
):
    """Build optional TraceAttribution from X-Langfuse-* headers + body `langfuse`.

    Body-level `langfuse` object overrides headers (both camelCase and
    snake_case keys accepted). The `langfuse` key is removed from the body so
    it is never forwarded upstream as a model parameter.
    """
    body_langfuse = body.pop("langfuse", None)
    merged = merge_attribution(
        {
            "traceName": x_trace_name,
            "sessionId": x_session_id,
            "userId": x_user_id,
            "tags": x_tags,
        },
        body_langfuse if isinstance(body_langfuse, dict) else None,
    )
    return sanitize_attribution(**merged)


@router.post("/v1/chat/completions")
async def chat_completions(
    request: Request,
    authorization: str | None = Header(None),
    x_langfuse_public_key: str | None = Header(None, alias="X-Langfuse-Public-Key"),
    x_langfuse_host: str | None = Header(None, alias="X-Langfuse-Host"),
    x_reasoning_as_content: str | None = Header(None, alias="X-Reasoning-As-Content"),
    x_trace_name: str | None = Header(None, alias="X-Langfuse-Trace-Name"),
    x_session_id: str | None = Header(None, alias="X-Langfuse-Session-Id"),
    x_user_id: str | None = Header(None, alias="X-Langfuse-User-Id"),
    x_tags: str | None = Header(None, alias="X-Langfuse-Tags"),
    tracing_service: TracingService = Depends(get_tracing_service),
    settings: Settings = Depends(get_settings),
):
    """Proxy chat completions with Langfuse tracing."""
    langfuse_pk = request.query_params.get("langfuse_pk")
    credentials = parse_credentials(authorization, x_langfuse_public_key, langfuse_pk)
    _enforce_env_credentials(credentials, settings)
    raw_host = x_langfuse_host or settings.langfuse_default_host
    # Security: validate user-supplied host to prevent SSRF / credential exfiltration
    host = validate_langfuse_host(raw_host) if x_langfuse_host else raw_host
    # Per-request reasoning-fold override (see _parse_reasoning_as_content).
    reasoning_override = _parse_reasoning_as_content(x_reasoning_as_content)

    body = await request.json()
    model = body.get("model", "")
    # Transition alias (MODEL_ALIAS="old:tag:new:tag"): remap retired names to
    # their replacement BEFORE validation/routing so clients still configured
    # with the old name keep working unchanged. The response `model` field
    # carries the resolved target (what Ollama actually served), because the
    # upstream sees — and echoes — the resolved name. Guarded on str: a
    # non-string `model` (list/dict from a malformed body) must fall through
    # to the normal 404/validation path, not TypeError into a 500.
    if isinstance(model, str):
        model = settings.model_aliases.get(model, model)
    messages = body.get("messages", [])
    stream = body.get("stream", False)

    attribution = _parse_attribution(
        body, x_trace_name, x_session_id, x_user_id, x_tags
    )

    # Extract extra params (everything except model, messages, stream)
    extra_params = {k: v for k, v in body.items() if k not in ("model", "messages", "stream")}

    chat_request = ChatRequest(
        model=model, messages=messages, stream=stream, extra_params=extra_params
    )

    # Multi-upstream: UPSTREAM_MODEL_MAP (pattern:physical@upstream pairs)
    # selects a secondary OpenAI-compatible backend for matching models.
    # Matched requests swap transport for a SidecarTracingService (shared
    # pipeline/limits/tracing reused from the base service); everything
    # else keeps the default Ollama upstream untouched.
    from .multi_upstream import SidecarTracingService, resolve_upstream_for_model

    physical, upstream = resolve_upstream_for_model(
        settings.upstream_model_map, settings.upstreams, model, default_physical=model
    )
    if upstream is not None:
        tracing_service = SidecarTracingService(tracing_service, upstream)
        chat_request = ChatRequest(
            model=physical,
            messages=messages,
            stream=stream,
            extra_params=SidecarTracingService._prepare_request(extra_params),
        )

    # Reject unknown models (immediate 404) and take a generation slot with a
    # queue timeout (429) BEFORE building the StreamingResponse — once SSE
    # headers are committed, an error can only be an in-stream event, and
    # clients showed that as an "infinite hang". UpstreamError raised here is
    # mapped to a clean JSON error by the registered handler.
    await tracing_service.validate_model(model)
    slot = await tracing_service.acquire_generation_slot(settings.ollama_queue_timeout)

    if stream:
        # Open the /v1 upstream stream BEFORE the SSE headers commit, so an
        # upstream rejection (e.g. prompt+tools exceeding the runner's context)
        # answers a real HTTP 400 JSON error instead of aborting the
        # chunked response mid-stream (which Cloudflare renders as a 520).
        # Native-routed requests return None here and open inside their
        # generator as before. On failure the slot we hold must go back.
        try:
            preopened = await tracing_service.open_v1_stream(chat_request)
        except Exception:
            if slot is not None:
                slot.release()
            raise
        return StreamingResponse(
            tracing_service.stream_chat_completion(
                credentials,
                chat_request,
                host,
                reasoning_as_content=reasoning_override,
                guard_from_first_token=is_local_request(request, settings),
                acquired_slot=slot,
                attribution=attribution,
                preopened_stream=preopened,
            ),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    try:
        return await tracing_service.chat_completion(
            credentials, chat_request, host,
            reasoning_as_content=reasoning_override,
            acquired_slot=slot,
            attribution=attribution,
        )
    except Exception:
        # The generator releases its slot in finally; this defensive release is
        # idempotent and covers the impossible case of the acquire path itself
        # failing between slot grant and handoff.
        if slot is not None:
            slot.release()
        raise


@router.post("/v1/embeddings")
async def embeddings(
    request: Request,
    authorization: str | None = Header(None),
    x_langfuse_public_key: str | None = Header(None, alias="X-Langfuse-Public-Key"),
    x_langfuse_host: str | None = Header(None, alias="X-Langfuse-Host"),
    tracing_service: TracingService = Depends(get_tracing_service),
    settings: Settings = Depends(get_settings),
):
    """Proxy embeddings with Langfuse tracing."""
    langfuse_pk = request.query_params.get("langfuse_pk")
    credentials = parse_credentials(authorization, x_langfuse_public_key, langfuse_pk)
    _enforce_env_credentials(credentials, settings)
    raw_host = x_langfuse_host or settings.langfuse_default_host
    # Security: validate user-supplied host to prevent SSRF / credential exfiltration
    host = validate_langfuse_host(raw_host) if x_langfuse_host else raw_host

    body = await request.json()

    # Extract extra params (everything except model, input)
    extra_params = {k: v for k, v in body.items() if k not in ("model", "input")}

    embedding_request = EmbeddingRequest(
        model=body.get("model", ""), input=body.get("input", []), extra_params=extra_params
    )

    # Immediate 404 for unknown models — same rationale as chat_completions.
    await tracing_service.validate_model(body.get("model", ""))

    return await tracing_service.embedding(credentials, embedding_request, host)


@router.post("/v1/responses")
async def responses(
    request: Request,
    authorization: str | None = Header(None),
    x_langfuse_public_key: str | None = Header(None, alias="X-Langfuse-Public-Key"),
    x_langfuse_host: str | None = Header(None, alias="X-Langfuse-Host"),
    tracing_service: TracingService = Depends(get_tracing_service),
    settings: Settings = Depends(get_settings),
):
    """Proxy Responses API with Langfuse tracing."""
    langfuse_pk = request.query_params.get("langfuse_pk")
    credentials = parse_credentials(authorization, x_langfuse_public_key, langfuse_pk)
    _enforce_env_credentials(credentials, settings)
    raw_host = x_langfuse_host or settings.langfuse_default_host
    host = validate_langfuse_host(raw_host) if x_langfuse_host else raw_host

    body = await request.json()
    model = body.get("model", "")
    input_data = body.get("input", "")
    stream = body.get("stream", False)
    extra_params = {k: v for k, v in body.items() if k not in ("model", "input", "stream")}

    responses_request = ResponsesRequest(
        model=model, input=input_data, stream=stream, extra_params=extra_params
    )

    # Immediate 404 for unknown models — same rationale as chat_completions.
    await tracing_service.validate_model(model)

    if stream:
        return StreamingResponse(
            tracing_service.stream_response(credentials, responses_request, host),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    result, status_code = await tracing_service.response(credentials, responses_request, host)
    return Response(
        content=json.dumps(result),
        status_code=status_code,
        media_type="application/json",
    )


@router.api_route("/v1/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
async def proxy_passthrough(
    path: str,
    request: Request,
    authorization: str | None = Header(None),
    x_langfuse_public_key: str | None = Header(None, alias="X-Langfuse-Public-Key"),
    settings: Settings = Depends(get_settings),
):
    """Generic passthrough for any /v1/* endpoint not explicitly handled.

    Requires authentication to prevent unauthenticated SSRF.
    Rejects path traversal sequences for defense in depth.
    """
    # Security: require authentication on all passthrough requests
    credentials = parse_credentials(
        authorization, x_langfuse_public_key, request.query_params.get("langfuse_pk")
    )
    _enforce_env_credentials(credentials, settings)

    # Security: reject path traversal sequences
    if ".." in path or "//" in path:
        return Response(
            content='{"error":{"message":"Invalid path"}}',
            status_code=400,
            media_type="application/json",
        )

    http = get_http_client()
    upstream_url = f"{settings.upstream_base_url}/{path}"
    if request.url.query:
        upstream_url += f"?{request.url.query}"

    headers = {}
    if settings.upstream_api_key:
        headers["Authorization"] = f"Bearer {settings.upstream_api_key}"

    body = await request.body()
    try:
        resp = await http.request(
            method=request.method,
            url=upstream_url,
            headers=headers,
            content=body or None,
            timeout=120,
        )
    except httpx.TransportError as e:
        raise UpstreamError("Upstream unreachable") from e
    return Response(content=resp.content, status_code=resp.status_code, headers=dict(resp.headers))
