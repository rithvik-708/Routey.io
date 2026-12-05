"""BYOK end to end: encrypted credentials, tenant-aware provider resolution, no platform fall-through."""

from __future__ import annotations

import base64
import os

import httpx
import pytest
import sqlalchemy as sa

from tests.conftest import ADMIN, AUTH, PROVIDER_ENV, openai_completion
from tests.e2e.test_tenancy import bearer, new_org, new_project_key

GROQ_MSG = {"model": "groq/gpt-oss-20b", "messages": [{"role": "user", "content": "hi"}]}
ORG_GROQ_KEY = "gsk_org_owned_key_0123456789"


def master(*versions: str) -> str:
    return ",".join(f"{v}:{base64.b64encode(os.urandom(32)).decode()}" for v in versions)


@pytest.fixture
def byok_settings(settings):
    return settings.model_copy(update={"master_keys": master("v1")})


@pytest.fixture
def groq_upstream(upstream):
    def handler(r: httpx.Request) -> httpx.Response:
        if r.url.path.endswith("/models"):
            ok = r.headers.get("authorization") == f"Bearer {ORG_GROQ_KEY}"
            return httpx.Response(200 if ok else 401, json={"data": []} if ok else {"error": {"message": "bad key"}})
        return httpx.Response(200, json=openai_completion())

    upstream.on("api.groq.com", handler)
    upstream.on("api.openai.com", lambda r: httpx.Response(200, json=openai_completion()))
    return upstream


async def model_ids(h, key: str) -> set[str]:
    return {m["id"] for m in (await h.client.get("/v1/models", headers=bearer(key))).json()["data"]}


async def test_org_without_platform_keys_needs_its_own_credential(make_app, byok_settings, groq_upstream):
    async with make_app(settings_override=byok_settings) as h:
        _, admin = await new_org(h, "Own Keys", allow_platform_keys=False)
        _, _, key = await new_project_key(h, admin)
        assert await model_ids(h, key) == set()                       # no silent fall-through to platform keys
        r = await h.client.post("/v1/chat/completions", headers=bearer(key), json=GROQ_MSG)
        assert r.status_code == 404 and "not currently available" in r.json()["error"]["message"]

        r = await h.client.post("/admin/providers", headers=bearer(admin),
                                json={"provider": "groq", "api_key": ORG_GROQ_KEY})
        assert r.status_code == 201, r.text
        assert r.json()["secret_hint"] == "...6789" and ORG_GROQ_KEY not in r.text
        assert "groq/gpt-oss-20b" in await model_ids(h, key)
        assert "openai/gpt-4.1-mini" not in await model_ids(h, key)

        before = groq_upstream.count("api.groq.com")
        r = await h.client.post("/v1/chat/completions", headers=bearer(key), json=GROQ_MSG)
        assert r.status_code == 200, r.text
        sent = groq_upstream.requests[before]
        assert sent.headers["authorization"] == f"Bearer {ORG_GROQ_KEY}"       # the org's key, not the platform's
        assert PROVIDER_ENV["GROQ_API_KEY"] not in sent.headers["authorization"]


async def test_platform_keys_org_with_byok_override_and_legacy_unaffected(make_app, byok_settings, groq_upstream):
    async with make_app(settings_override=byok_settings) as h:
        _, admin = await new_org(h, "Mixed", allow_platform_keys=True)
        _, _, key = await new_project_key(h, admin)
        await h.client.put("/admin/providers/groq", headers=bearer(admin), json={"api_key": ORG_GROQ_KEY})
        await h.client.post("/v1/chat/completions", headers=bearer(key), json=GROQ_MSG)
        assert groq_upstream.requests[-1].headers["authorization"] == f"Bearer {ORG_GROQ_KEY}"
        r = await h.client.post("/v1/chat/completions", headers=bearer(key),
                                json={**GROQ_MSG, "model": "openai/gpt-4.1-mini"})
        assert r.status_code == 200
        assert groq_upstream.requests[-1].headers["authorization"] == f"Bearer {PROVIDER_ENV['OPENAI_API_KEY']}"
        # the default organization (legacy env key) still uses the platform's groq key
        await h.client.post("/v1/chat/completions", headers=AUTH, json=GROQ_MSG)
        assert groq_upstream.requests[-1].headers["authorization"] == f"Bearer {PROVIDER_ENV['GROQ_API_KEY']}"


async def test_secrets_never_returned_or_stored_in_plaintext(make_app, byok_settings, groq_upstream):
    async with make_app(settings_override=byok_settings) as h:
        org_id, admin = await new_org(h, "Secretive")
        await h.client.post("/admin/providers", headers=bearer(admin), json={"provider": "groq", "api_key": ORG_GROQ_KEY})
        await h.client.post("/admin/providers/groq/test", headers=bearer(admin))
        for path in ("/admin/providers", "/admin/audit"):
            assert ORG_GROQ_KEY not in (await h.client.get(path, headers=bearer(admin))).text
        assert ORG_GROQ_KEY not in (await h.client.get("/admin/providers", headers=ADMIN)).text
        async with h.gateway.engine.connect() as c:
            blob = (await c.execute(sa.text("SELECT encrypted_secret FROM provider_credentials"))).scalar_one()
        assert ORG_GROQ_KEY.encode() not in blob and blob.startswith(b"RTY1")


async def test_moved_ciphertext_blocks_provider_instead_of_falling_back(make_app, byok_settings, groq_upstream):
    """A ciphertext copied into another org's row fails AAD authentication: that org's provider becomes
    unusable (even with allow_platform_keys) rather than silently using the platform key."""
    async with make_app(settings_override=byok_settings) as h:
        org_a, admin_a = await new_org(h, "A")
        org_b, admin_b = await new_org(h, "B", allow_platform_keys=True)
        _, _, key_b = await new_project_key(h, admin_b)
        await h.client.post("/admin/providers", headers=bearer(admin_a), json={"provider": "groq", "api_key": ORG_GROQ_KEY})
        await h.client.post("/admin/providers", headers=bearer(admin_b), json={"provider": "groq",
                                                                              "api_key": "gsk_b_key_000000000000"})
        async with h.gateway.engine.begin() as c:
            a_blob = (await c.execute(sa.text("SELECT encrypted_secret FROM provider_credentials "
                                              "WHERE organization_id = :o"), {"o": org_a})).scalar_one()
            await c.execute(sa.text("UPDATE provider_credentials SET encrypted_secret = :b WHERE organization_id = :o"),
                            {"b": a_blob, "o": org_b})
        h.gateway.tenant_providers.invalidate()
        assert "groq/gpt-oss-20b" not in await model_ids(h, key_b)
        r = await h.client.post("/admin/providers/groq/test", headers=bearer(admin_b))
        assert r.json()["ok"] is False and "decrypted" in r.json()["detail"]


async def test_connectivity_test_updates_status(make_app, byok_settings, groq_upstream):
    async with make_app(settings_override=byok_settings) as h:
        _, admin = await new_org(h, "Check")
        await h.client.post("/admin/providers", headers=bearer(admin), json={"provider": "groq", "api_key": ORG_GROQ_KEY})
        r = await h.client.post("/admin/providers/groq/test", headers=bearer(admin))
        assert r.status_code == 200 and r.json()["ok"] is True
        groq = next(p for p in (await h.client.get("/admin/providers", headers=bearer(admin))).json()["data"]
                    if p["id"] == "groq")
        assert groq["credential"]["status"] == "ok" and groq["key_source"] == "byok" and groq["usable"]
        await h.client.put("/admin/providers/groq", headers=bearer(admin), json={"api_key": "gsk_wrong_key_00000000"})
        r = await h.client.post("/admin/providers/groq/test", headers=bearer(admin))
        assert r.json()["ok"] is False
        r = await h.client.delete("/admin/providers/groq", headers=bearer(admin))
        assert r.status_code == 200
        assert (await h.client.delete("/admin/providers/groq", headers=bearer(admin))).status_code == 404


async def test_base_url_override_rules(make_app, byok_settings, upstream):
    upstream.on("llm.tenant.example", lambda r: httpx.Response(200, json=openai_completion()))

    async def dns(host: str, port: int) -> list[str]:
        return ["10.0.0.5"] if host == "internal.tenant.example" else ["93.184.216.34"]

    async with make_app(settings_override=byok_settings, dns_resolver=dns) as h:
        _, admin = await new_org(h, "Custom", allow_platform_keys=False)
        _, _, key = await new_project_key(h, admin)
        r = await h.client.post("/admin/providers", headers=bearer(admin),
                                json={"provider": "groq", "api_key": ORG_GROQ_KEY, "base_url": "https://evil.example/v1"})
        assert r.status_code == 400 and r.json()["error"]["param"] == "base_url"     # only openai_compatible
        for url in ("https://internal.tenant.example/v1", "http://llm.tenant.example/v1", "https://169.254.169.254/"):
            r = await h.client.post("/admin/providers", headers=bearer(admin),
                                    json={"provider": "custom", "api_key": "tenant-key-000000", "base_url": url})
            assert r.status_code == 400, url
        r = await h.client.post("/admin/providers", headers=bearer(admin),
                                json={"provider": "custom", "api_key": "tenant-key-000000",
                                      "base_url": "https://llm.tenant.example/v1"})
        assert r.status_code == 201, r.text
        r = await h.client.post("/v1/chat/completions", headers=bearer(key),
                                json={"model": "custom/llm", "messages": [{"role": "user", "content": "hi"}]})
        assert r.status_code == 200, r.text
        sent = upstream.requests[-1]
        assert sent.url.host == "llm.tenant.example" and sent.headers["authorization"] == "Bearer tenant-key-000000"


async def test_byok_disabled_without_master_keys(make_app):
    async with make_app() as h:
        _, admin = await new_org(h, "NoKeys")
        r = await h.client.post("/admin/providers", headers=bearer(admin), json={"provider": "groq", "api_key": ORG_GROQ_KEY})
        assert r.status_code == 501 and r.json()["error"]["code"] == "byok_disabled"


async def test_master_key_rotation_reencrypts(make_app, settings, groq_upstream, tmp_path):
    v1 = master("v1")
    async with make_app(settings_override=settings.model_copy(update={"master_keys": v1})) as h:
        _, admin = await new_org(h, "Rotating", allow_platform_keys=False)
        _, _, key = await new_project_key(h, admin)
        await h.client.post("/admin/providers", headers=bearer(admin), json={"provider": "groq", "api_key": ORG_GROQ_KEY})
    rotated = f"{master('v2')},{v1}"
    async with make_app(settings_override=settings.model_copy(update={"master_keys": rotated})) as h:
        assert (await h.client.post("/v1/chat/completions", headers=bearer(key), json=GROQ_MSG)).status_code == 200
        r = await h.client.post("/platform/credentials/reencrypt", headers=ADMIN)
        assert r.json() == {"reencrypted": 1, "already_current": 0, "failed": 0}
        assert (await h.client.post("/platform/credentials/reencrypt", headers=ADMIN)).json()["already_current"] == 1
        assert (await h.client.post("/v1/chat/completions", headers=bearer(key), json=GROQ_MSG)).status_code == 200
        assert groq_upstream.requests[-1].headers["authorization"] == f"Bearer {ORG_GROQ_KEY}"


async def test_platform_admin_global_provider_api_unchanged(make_app, byok_settings):
    async with make_app(settings_override=byok_settings) as h:
        ids = {p["id"] for p in (await h.client.get("/admin/providers", headers=ADMIN)).json()["data"]}
        assert {"openai", "groq", "custom"} <= ids
        _, admin = await new_org(h, "Peek")
        r = await h.client.post("/admin/providers", headers=bearer(admin),
                                json={"id": "x", "base_url": "https://x.example/v1"})
        assert r.status_code == 400    # an org cannot register global providers: body is a credential
