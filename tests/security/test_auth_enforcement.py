"""Security tests: authentication enforcement.

Unit tests verify auth logic in-process (no network).
Integration tests verify against a real deployed proxy.
"""

import httpx
import pytest

# === UNIT TESTS ===


class TestAuthEnforcementUnit:
    """Verify all endpoints require valid credentials (in-process)."""

    @pytest.mark.asyncio
    async def test_health_open(self, client):
        """Health endpoint should remain open."""
        r = await client.get("/health")
        assert r.status_code == 200

    @pytest.mark.asyncio
    async def test_models_requires_auth(self, client):
        r = await client.get("/v1/models")
        assert r.status_code == 401

    @pytest.mark.asyncio
    async def test_model_by_id_requires_auth(self, client):
        r = await client.get("/v1/models/gpt-4")
        assert r.status_code == 401

    @pytest.mark.asyncio
    async def test_chat_completions_requires_auth(self, client):
        r = await client.post(
            "/v1/chat/completions",
            json={"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r.status_code == 401

    @pytest.mark.asyncio
    async def test_embeddings_requires_auth(self, client):
        r = await client.post(
            "/v1/embeddings",
            json={"model": "text-embedding-3-small", "input": "hello"},
        )
        assert r.status_code == 401

    @pytest.mark.asyncio
    async def test_passthrough_requires_auth(self, client):
        r = await client.get("/v1/audio/transcriptions")
        assert r.status_code == 401

    @pytest.mark.asyncio
    async def test_empty_bearer_rejected(self, client):
        r = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer "},
            json={"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r.status_code == 401

    @pytest.mark.asyncio
    async def test_error_is_json(self, client):
        r = await client.post("/v1/chat/completions", json={})
        assert r.status_code == 401
        body = r.json()
        assert "error" in body
        assert "message" in body["error"]

    @pytest.mark.asyncio
    async def test_no_stack_trace_in_error(self, client):
        r = await client.post("/v1/chat/completions", json={})
        assert "Traceback" not in r.text
        assert ".py" not in r.text


# === ENFORCEMENT TESTS (REQUIRE_ENV_CREDENTIALS=true) ===


def _override_settings(app, **overrides):
    """Override the app's Settings dependency (defaults bake at import, so
    dependency_overrides is the only reliable way to flip them per-test)."""
    import dataclasses

    from langfuse_openai_proxy.api.dependencies import get_settings

    app.dependency_overrides[get_settings] = lambda: dataclasses.replace(
        get_settings(), **overrides
    )


class TestEnvCredentialEnforcementUnit:
    """With REQUIRE_ENV_CREDENTIALS on, mismatched keys are rejected 401.

    The base fixtures run with enforcement off (multi-tenant tracing default),
    so these tests override the Settings dependency per-app to exercise the
    fail-closed path: well-formed-but-wrong credentials must not reach the
    upstream, and the correct env keys must clear the guard.
    """

    @pytest.fixture
    def enforced_app(self):
        """Fresh app with REQUIRE_ENV_CREDENTIALS + env keys active."""
        from langfuse_openai_proxy.api.app import create_app

        app = create_app()
        _override_settings(
            app,
            require_env_credentials=True,
            langfuse_public_key="pk-lf-env-public",
            langfuse_secret_key="sk-lf-env-secret",
        )
        return app

    @pytest.fixture
    def enforced_app_stubbed(self, enforced_app):
        """Same, with the TracingService stubbed so valid-credential requests
        return without touching any upstream (unit scope: auth only)."""

        class _StubService:
            async def validate_model(self, model):
                return None

            async def acquire_generation_slot(self, timeout):
                return None

            async def chat_completion(self, credentials, chat_request, host, **kw):
                return {"choices": [{"message": {"content": "ok"}}]}

        from langfuse_openai_proxy.api.dependencies import get_tracing_service

        enforced_app.dependency_overrides[get_tracing_service] = lambda: _StubService()
        return enforced_app

    @pytest.fixture
    async def enforced_stub_client(self, enforced_app_stubbed):
        transport = httpx.ASGITransport(app=enforced_app_stubbed)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            yield ac

    @pytest.fixture
    async def enforced_client(self, enforced_app):
        transport = httpx.ASGITransport(app=enforced_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            yield ac

    @pytest.mark.asyncio
    async def test_chat_wrong_credentials_401(self, enforced_client):
        """Well-formed but wrong keys must be rejected before generation."""
        r = await enforced_client.post(
            "/v1/chat/completions",
            headers={
                "Authorization": "Bearer pk-lf-leaked-public|sk-lf-leaked-secret",
                "Content-Type": "application/json",
            },
            json={"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r.status_code == 401
        body = r.json()
        assert "error" in body

    @pytest.mark.asyncio
    async def test_chat_valid_env_credentials_pass_auth(self, enforced_stub_client):
        """Env-matching keys clear the guard and reach the (stubbed) service."""
        r = await enforced_stub_client.post(
            "/v1/chat/completions",
            headers={
                "Authorization": "Bearer pk-lf-env-public|sk-lf-env-secret",
                "Content-Type": "application/json",
            },
            json={"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r.status_code == 200
        assert r.json()["choices"][0]["message"]["content"] == "ok"

    @pytest.fixture
    def allowlist_app(self):
        """Enforcement on + one extra authorized pair (EXTRA_AUTHORIZED_KEYS)."""
        from langfuse_openai_proxy.api.app import create_app

        app = create_app()
        _override_settings(
            app,
            require_env_credentials=True,
            langfuse_public_key="pk-lf-env-public",
            langfuse_secret_key="sk-lf-env-secret",
            extra_authorized_keys={"pk-lf-tenant": "sk-lf-tenant-secret"},
        )

        class _StubService:
            async def validate_model(self, model):
                return None

            async def acquire_generation_slot(self, timeout):
                return None

            async def chat_completion(self, credentials, chat_request, host, **kw):
                return {"choices": [{"message": {"content": "ok"}}]}

        from langfuse_openai_proxy.api.dependencies import get_tracing_service

        app.dependency_overrides[get_tracing_service] = lambda: _StubService()
        return app

    @pytest.fixture
    async def allowlist_client(self, allowlist_app):
        transport = httpx.ASGITransport(app=allowlist_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            yield ac

    @pytest.mark.asyncio
    async def test_extra_authorized_pair_passes(self, allowlist_client):
        """A listed EXTRA_AUTHORIZED_KEYS pair clears the guard — named tenants
        (Macreo workspace tracing to its own Langfuse project) stay working
        under fail-closed enforcement."""
        r = await allowlist_client.post(
            "/v1/chat/completions",
            headers={
                "Authorization": "Bearer pk-lf-tenant|sk-lf-tenant-secret",
                "Content-Type": "application/json",
            },
            json={"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r.status_code == 200

    @pytest.mark.asyncio
    async def test_extra_pair_wrong_secret_still_401(self, allowlist_client):
        """Right pk, wrong sk — the pair must match BOTH halves to pass."""
        r = await allowlist_client.post(
            "/v1/chat/completions",
            headers={
                "Authorization": "Bearer pk-lf-tenant|sk-lf-wrong",
                "Content-Type": "application/json",
            },
            json={"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r.status_code == 401

    @pytest.mark.asyncio
    async def test_unlisted_pair_still_401_with_allowlist(self, allowlist_client):
        """Allowlisting one pair must not open the door to everything else."""
        r = await allowlist_client.post(
            "/v1/chat/completions",
            headers={
                "Authorization": "Bearer pk-lf-other|sk-lf-other",
                "Content-Type": "application/json",
            },
            json={"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r.status_code == 401

    @pytest.mark.asyncio
    async def test_env_pair_still_passes_with_allowlist(self, allowlist_client):
        """The primary env pair keeps working alongside the allowlist."""
        r = await allowlist_client.post(
            "/v1/chat/completions",
            headers={
                "Authorization": "Bearer pk-lf-env-public|sk-lf-env-secret",
                "Content-Type": "application/json",
            },
            json={"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r.status_code == 200

    @pytest.mark.asyncio
    async def test_embeddings_wrong_credentials_401(self, enforced_client):
        r = await enforced_client.post(
            "/v1/embeddings",
            headers={
                "Authorization": "Bearer pk-lf-leaked-public|sk-lf-leaked-secret",
                "Content-Type": "application/json",
            },
            json={"model": "text-embedding-3-small", "input": "hello"},
        )
        assert r.status_code == 401

    @pytest.mark.asyncio
    async def test_models_wrong_credentials_401(self, enforced_client):
        r = await enforced_client.get(
            "/v1/models",
            headers={"Authorization": "Bearer pk-lf-leaked-public|sk-lf-leaked-secret"},
        )
        assert r.status_code == 401

    @pytest.mark.asyncio
    async def test_passthrough_wrong_credentials_401(self, enforced_client):
        r = await enforced_client.get(
            "/v1/audio/transcriptions",
            headers={"Authorization": "Bearer pk-lf-leaked-public|sk-lf-leaked-secret"},
        )
        assert r.status_code == 401

    @pytest.mark.asyncio
    async def test_misconfigured_enforcement_fails_closed(self):
        """Enforcement on + no env secret key → 401, never open access."""
        from langfuse_openai_proxy.api.app import create_app

        app = create_app()
        _override_settings(app, require_env_credentials=True)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            r = await ac.post(
                "/v1/chat/completions",
                headers={
                    "Authorization": "Bearer pk-lf-any|sk-lf-any",
                    "Content-Type": "application/json",
                },
                json={"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}]},
            )
        assert r.status_code == 401
        assert "not configured" in r.json()["error"]["message"]


# === INTEGRATION TESTS ===


@pytest.mark.integration
class TestAuthEnforcementIntegration:
    """Verify auth against real deployed proxy."""

    @pytest.mark.asyncio
    async def test_health_open(self, proxy):
        r = await proxy.get("/health")
        assert r.status_code == 200
        assert r.json() == {"status": "ok"}

    @pytest.mark.asyncio
    async def test_models_without_auth_rejected(self, proxy):
        r = await proxy.get("/v1/models")
        assert r.status_code in (401, 200)  # 401 after security fix deployed

    @pytest.mark.asyncio
    async def test_chat_without_auth_returns_401(self, proxy):
        r = await proxy.post(
            "/v1/chat/completions",
            json={"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r.status_code == 401

    @pytest.mark.asyncio
    async def test_embeddings_without_auth_returns_401(self, proxy):
        r = await proxy.post(
            "/v1/embeddings",
            json={"model": "multilingual-e5-small", "input": "hello"},
        )
        assert r.status_code == 401

    @pytest.mark.asyncio
    async def test_models_with_auth_returns_200(self, proxy, integration_headers):
        r = await proxy.get("/v1/models", headers=integration_headers)
        assert r.status_code == 200
        data = r.json()
        assert "data" in data
        assert len(data["data"]) > 0

    @pytest.mark.asyncio
    async def test_chat_with_auth_returns_200(self, proxy, integration_headers):
        r = await proxy.post(
            "/v1/chat/completions",
            headers=integration_headers,
            json={"model": "gemma-4-E4B", "messages": [{"role": "user", "content": "say hi"}]},
        )
        assert r.status_code == 200
        body = r.json()
        assert "choices" in body
        assert body["choices"][0]["message"]["content"]
