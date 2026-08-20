"""Domain models (value objects) for the langfuse-proxy.

Pure dataclasses with no framework dependencies.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Credentials:
    """Langfuse credentials extracted from request headers."""

    public_key: str
    secret_key: str


def parse_combined_credentials(raw: str) -> Credentials | None:
    """Parse a combined pk/sk credential string into Credentials.

    Order- and separator-insensitive: finds the `pk-lf-…` and `sk-lf-…` pieces
    anywhere in the string (handles `pk|sk`, `sk,pk`, `pk:sk`, concatenated, or
    any other arrangement). Returns None unless BOTH keys are present.

    Shared by the OpenAI chat path and the Anthropic Messages shim so they
    accept the same single-credential formats.
    """
    pk_start = raw.find("pk-lf-")
    sk_start = raw.find("sk-lf-")
    if pk_start == -1 or sk_start == -1:
        return None
    if pk_start < sk_start:
        public_key = raw[pk_start:sk_start].strip(" |,:")
        secret_key = raw[sk_start:].strip(" |,:")
    else:
        secret_key = raw[sk_start:pk_start].strip(" |,:")
        public_key = raw[pk_start:].strip(" |,:")
    return Credentials(public_key=public_key, secret_key=secret_key)


@dataclass
class ChatRequest:
    """Chat completion request parameters."""

    model: str
    messages: list[dict]
    stream: bool = False
    extra_params: dict | None = None


@dataclass
class EmbeddingRequest:
    """Embedding request parameters."""

    model: str
    input: list | str
    extra_params: dict | None = None


@dataclass
class ResponsesRequest:
    """Responses API request parameters."""

    model: str
    input: str | list[dict]
    stream: bool = False
    extra_params: dict | None = None


@dataclass(frozen=True)
class TraceAttribution:
    """Optional per-request trace attribution (session/user/trace name/tags).

    Populated from X-Langfuse-* headers and/or a body-level `langfuse` object;
    applied via the Langfuse SDK `propagate_attributes` context manager when
    the root generation is created. All fields optional — absent means today's
    anonymous root-trace behavior (backward compatible).
    """

    trace_name: str | None = None
    session_id: str | None = None
    user_id: str | None = None
    tags: tuple[str, ...] | None = None
    metadata: dict[str, str] | None = None


_MAX_ATTR_LEN = 200
_MAX_TAGS = 20
_MAX_METADATA_KEYS = 20


def _sanitize_str(value, max_len: int = _MAX_ATTR_LEN) -> str | None:
    """Coerce to a printable, length-capped US-ASCII-ish string; None if empty."""
    if not isinstance(value, str):
        return None
    value = value.strip()[:max_len]
    # Drop non-printable characters (SDK requires US-ASCII; tolerate printable)
    value = "".join(ch for ch in value if 32 <= ord(ch) < 127)
    return value or None


def sanitize_attribution(
    trace_name=None,
    session_id=None,
    user_id=None,
    tags=None,
    metadata=None,
) -> TraceAttribution | None:
    """Validate/cap caller-supplied attribution; returns None when nothing usable.

    Langfuse SDK constraints enforced: strings ≤200 chars, tags a bounded list,
    metadata a bounded str->str dict (values ≤200 chars).
    """
    t = _sanitize_str(trace_name)
    s = _sanitize_str(session_id)
    u = _sanitize_str(user_id)

    tag_list: list[str] = []
    if isinstance(tags, str):
        tags = [p for p in tags.split(",")]
    if isinstance(tags, (list, tuple)):
        for tag in tags:
            cleaned = _sanitize_str(tag)
            if cleaned:
                tag_list.append(cleaned)
            if len(tag_list) >= _MAX_TAGS:
                break
    elif tags is not None:
        tag_list = []

    meta: dict[str, str] = {}
    if isinstance(metadata, dict):
        for k, v in list(metadata.items())[:_MAX_METADATA_KEYS]:
            ck, cv = _sanitize_str(k, 128), _sanitize_str(v)
            if ck and cv:
                meta[ck] = cv

    result = TraceAttribution(
        trace_name=t,
        session_id=s,
        user_id=u,
        tags=tuple(tag_list) if tag_list else None,
        metadata=meta or None,
    )
    if not any((t, s, u, result.tags, result.metadata)):
        return None
    return result


def merge_attribution(*sources: dict | None) -> dict:
    """Merge attribution dicts (later sources win), ignoring None values.

    Headers are the base; a body-level `langfuse` object overrides them.
    """
    merged: dict = {}
    for src in sources:
        if isinstance(src, dict):
            for key in ("traceName", "trace_name", "sessionId", "session_id",
                        "userId", "user_id", "tags", "metadata"):
                if key in src and src[key] is not None:
                    canonical = {
                        "traceName": "trace_name", "trace_name": "trace_name",
                        "sessionId": "session_id", "session_id": "session_id",
                        "userId": "user_id", "user_id": "user_id",
                    }.get(key, key)
                    merged[canonical] = src[key]
    return merged
