"""Admin flows end to end: register a custom provider + model and call it, disable a model,
add a price version, and persistence of admin changes across restarts."""

from __future__ import annotations

import httpx
import pytest

from tests.conftest import ADMIN, AUTH, openai_completion

MSG = [{"role": "user", "content": "hi"}]


async def test_register_custom_provider_and_model_then_infer(make_app, upstream, monkeypatch):
    monkeypatch.setenv("TOGETHER_KEY", "tg-secret-value-123")
    upstream.on("llm.together.example.com", lambda r: httpx.Response(200, json=openai_completion("custom!")))
    async with make_app() as h:
        r = await h.client.post("/admin/providers", headers=ADMIN, json={
            "id": "together", "base_url": "https://llm.together.example.com/v1", "api_key_env": "TOGETHER_KEY"})
        assert r.status_code == 201, r.text
        assert r.json()["api_key_configured"] is True and "tg-secret" not in r.text
        assert (await h.client.post("/admin/providers", headers=ADMIN, json={
            "id": "together", "base_url": "https://x.example.com/v1"})).status_code == 409
        assert (await h.client.post("/admin/providers", headers=ADMIN, json={
            "id": "k", "base_url": "https://x.example.com/v1", "api_key": "sk-raw"})).status_code == 400, \
            "raw secrets are never accepted over the API"
        r = await h.client.post("/admin/models", headers=ADMIN, json={
            "id": "together/llama", "provider": "together", "provider_model_id": "meta-llama/x",
            "fallbacks": ["openai/gpt-4.1-mini"]})
        assert r.status_code == 201 and r.json()["available"] is True
        r = await h.client.post("/v1/chat/completions", headers=AUTH, json={"model": "together/llama", "messages": MSG})
        assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"] == "custom!"
        sent = upstream.requests[-1]
        assert sent.headers["authorization"] == "Bearer tg-secret-value-123"
        assert upstream.bodies("llm.together.example.com")[0]["model"] == "meta-llama/x"
        models = (await h.client.get("/v1/models", headers=AUTH)).json()["data"]
        assert "together/llama" in {m["id"] for m in models}


async def test_model_registration_validation(make_app):
    async with make_app() as h:
        bad = [
            {"id": "x/y", "provider": "missing", "provider_model_id": "m"},
            {"id": "x/y", "provider": "openai", "provider_model_id": "m", "fallbacks": ["no/such"]},
            {"id": "x/y", "provider": "gemini", "provider_model_id": "m", "capabilities": {"tools": True}},
            {"id": "x/y", "provider": "groq", "provider_model_id": "m", "capabilities": {"completions": True}},
        ]
        for body in bad:
            r = await h.client.post("/admin/models", headers=ADMIN, json=body)
            assert r.status_code == 400, (body, r.text)
        r = await h.client.post("/admin/models", headers=ADMIN,
                                json={"id": "openai/gpt-4.1-mini", "provider": "openai", "provider_model_id": "m"})
        assert r.status_code == 409
        r = await h.client.post("/admin/models", headers=ADMIN,
                                json={"id": "fast", "provider": "openai", "provider_model_id": "m"})
        assert r.status_code == 409, "cannot shadow an alias"


async def test_disable_and_enable_model(make_app, upstream):
    upstream.on("api.openai.com", lambda r: httpx.Response(200, json=openai_completion()))
    async with make_app() as h:
        r = await h.client.patch("/admin/models/openai/gpt-4.1-mini", headers=ADMIN, json={"enabled": False})
        assert r.status_code == 200 and r.json()["available"] is False
        r = await h.client.post("/v1/chat/completions", headers=AUTH, json={"model": "openai/gpt-4.1-mini", "messages": MSG})
        assert r.status_code == 404
        ids = {m["id"] for m in (await h.client.get("/v1/models", headers=AUTH)).json()["data"]}
        assert "openai/gpt-4.1-mini" not in ids
        await h.client.patch("/admin/models/openai/gpt-4.1-mini", headers=ADMIN, json={"enabled": True})
        r = await h.client.post("/v1/chat/completions", headers=AUTH, json={"model": "openai/gpt-4.1-mini", "messages": MSG})
        assert r.status_code == 200
        assert (await h.client.patch("/admin/models/no/such", headers=ADMIN, json={"enabled": False})).status_code == 404


async def test_price_version_enables_cost(make_app, upstream):
    upstream.on("api.groq.com", lambda r: httpx.Response(200, json=openai_completion(prompt_tokens=2000,
                                                                                    completion_tokens=1000)))
    req = {"model": "groq/gpt-oss-20b", "messages": MSG}
    async with make_app() as h:
        await h.client.post("/v1/chat/completions", headers=AUTH, json=req)
        price = {"input_per_1m_tokens": 0.5, "output_per_1m_tokens": 1.5, "effective_from": "2026-01-01",
                 "source": "https://example.com/pricing"}
        r = await h.client.post("/admin/pricing/groq/gpt-oss-20b", headers=ADMIN, json=price)
        assert r.status_code == 201 and r.json()["current_price"]["input_per_1m_tokens"] == 0.5
        assert (await h.client.post("/admin/pricing/groq/gpt-oss-20b", headers=ADMIN, json=price)).status_code == 409, \
            "price history is append-only"
        await h.client.post("/v1/chat/completions", headers=AUTH, json=req)
        await h.flush()
        unpriced, priced = reversed(await h.recent(2))
    assert unpriced["estimated_cost"] is None, "no price -> no invented cost"
    assert priced["estimated_cost"] == pytest.approx((2000 * 0.5 + 1000 * 1.5) / 1e6)


async def test_admin_changes_persist_across_restart(make_app, upstream):
    async with make_app() as h:
        await h.client.patch("/admin/models/groq/gpt-oss-20b", headers=ADMIN, json={"enabled": False})
        await h.client.post("/admin/pricing/groq/gpt-oss-20b", headers=ADMIN, json={
            "input_per_1m_tokens": 0.1, "output_per_1m_tokens": 0.2, "effective_from": "2026-02-01"})
        await h.client.post("/admin/providers", headers=ADMIN, json={"id": "extra", "base_url": "https://e.example.com/v1"})
        await h.client.post("/admin/models", headers=ADMIN,
                            json={"id": "extra/m", "provider": "extra", "provider_model_id": "m"})
    async with make_app() as h:  # same database, fresh process state
        models = {m["id"]: m for m in (await h.client.get("/admin/models", headers=ADMIN)).json()["data"]}
        providers = {p["id"] for p in (await h.client.get("/admin/providers", headers=ADMIN)).json()["data"]}
    assert models["groq/gpt-oss-20b"]["enabled"] is False
    assert models["groq/gpt-oss-20b"]["current_price"]["input_per_1m_tokens"] == 0.1
    assert "extra/m" in models and "extra" in providers


async def test_readiness_and_health(make_app):
    async with make_app() as h:
        r = await h.client.get("/ready")
        assert r.status_code == 200 and r.json()["checks"]["database"] is True
        assert (await h.client.get("/health")).json()["status"] == "ok"
        metrics = (await h.client.get("/metrics", headers=ADMIN)).text
    assert "routy_requests_total" in metrics
