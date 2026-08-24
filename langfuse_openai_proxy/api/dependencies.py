"""Dependency injection wiring.

Constructor injection via FastAPI Depends(). No DI container needed.
"""

from functools import lru_cache

from fastapi import Depends, Request

from ..domain.services import TracingService
from ..infrastructure.config import Settings
from ..infrastructure.langfuse_client import create_langfuse_client
from ..infrastructure.openai_client import create_openai_client


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()


def is_local_request(request: Request, settings: Settings) -> bool:
    """True iff this request is from a configured direct/local caller.

    Decides whether the streaming generation guard resets on the first emitted
    token (local — no Cloudflare 524 ceiling, so cold model-load time should be
    excluded) vs. the total stream-open cap (cloud — must stay under 120s). Empty
    allowlist → always False (safe default: total cap everywhere). Match is on the
    incoming Host header, lowercased: inter-container and published-port traffic
    make client-IP loopback detection unreliable, but the Host header reflects
    what the caller actually asked for (localhost:8000 vs openai.craftshost.com).
    """
    if not settings.local_guard_hosts:
        return False
    host = (request.headers.get("host") or "").strip().lower()
    return host in settings.local_guard_hosts


def get_tracing_service(settings: Settings = Depends(get_settings)) -> TracingService:
    """Get TracingService with wired dependencies."""
    openai = create_openai_client(settings.upstream_base_url, settings.upstream_api_key)
    return TracingService(
        langfuse_client_factory=create_langfuse_client,
        openai_client=openai,
        upstream_base_url=settings.upstream_base_url,
        upstream_api_key=settings.upstream_api_key,
        reasoning_as_content=settings.reasoning_as_content,
        reasoning_salvage_on_empty=settings.reasoning_salvage_on_empty,
        max_tokens_floor=settings.max_tokens_floor,
        num_ctx_map=settings.num_ctx_map,
        chat_think_off=settings.chat_think_off,
        strip_thinking_tags=settings.strip_thinking_tags,
        max_generation_seconds=settings.max_generation_seconds,
        ollama_concurrency=settings.ollama_concurrency,
    )
