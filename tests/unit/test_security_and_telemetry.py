"""Authentication, rate limiting, SSRF, settings validation, cost and telemetry aggregation."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import httpx
import pytest
from pydantic import ValidationError
from sqlalchemy import select

from routy.config.settings import Settings
from routy.core.exceptions import redact
from routy.core.security import (
    EndpointNotAllowed,
    KeyStore,
    RateLimiter,
    check_endpoint_resolves_safely,
    key_id,
    validate_endpoint_url,
)
from routy.db.repository import percentile
from routy.providers.base import Usage
from routy.registry.schemas import PriceVersion
from routy.telemetry.cost import estimate_cost
from tests.conftest import ADMIN, ADMIN_KEY, AUTH, INFER_KEY, PROVIDER_ENV, openai_completion

MSG = {"model": "openai/gpt-4.1-mini", "messages": [{"role": "user", "content": "hi"}]}


# ------------------------------------------------------------------------- auth
def test_keystore_and_key_id():
    ks = KeyStore(["k1-aaaaaaaaaaaaaaaa", "k2-bbbbbbbbbbbbbbbb"], "admin-cccccccccccccc")
    assert ks.is_inference_key("k2-bbbbbbbbbbbbbbbb") and not ks.is_inference_key("admin-cccccccccccccc")
    assert ks.is_admin_key("admin-cccccccccccccc") and not ks.is_admin_key("k1-aaaaaaaaaaaaaaaa")
    assert key_id("abc").startswith("key_") and "abc" not in key_id("abc")


async def test_gateway_auth_paths(make_app, upstream):
    upstream.on("api.openai.com", lambda r: httpx.Response(200, json=openai_completion()))
    async with make_app() as h:
        c = h.client
        assert (await c.post("/v1/chat/completions", json=MSG)).status_code == 401
        r = await c.post("/v1/chat/completions", json=MSG, headers={"Authorization": "Bearer wrong"})
        assert r.status_code == 401 and r.json()["error"]["type"] == "authentication_error"
        assert (await c.post("/v1/chat/completions", json=MSG, headers=ADMIN)).status_code == 401, \
            "admin key is not an inference key"
        assert (await c.post("/v1/chat/completions", json=MSG, headers={"Authorization": INFER_KEY})).status_code == 401
        assert (await c.get("/v1/models", headers=AUTH)).status_code == 200
        assert (await c.get("/admin/providers", headers=AUTH)).status_code == 401, "inference key is not admin"
        assert (await c.get("/admin/providers")).status_code == 401
        assert (await c.get("/metrics")).status_code == 401
        assert (await c.get("/metrics", headers=ADMIN)).status_code == 200
        assert (await c.get("/health")).status_code == 200, "liveness is public"
    assert len(upstream.requests) == 0, "unauthenticated requests never reach a provider"


async def test_admin_providers_never_expose_secrets(make_app):
    async with make_app() as h:
        r = await h.client.get("/admin/providers", headers=ADMIN)
    text = r.text
    for secret in PROVIDER_ENV.values():
        assert secret not in text
    assert INFER_KEY not in text and ADMIN_KEY not in text
    data = {p["id"]: p for p in r.json()["data"]}
    assert data["openai"]["api_key_configured"] is True and data["openai"]["api_key_env"] == "OPENAI_API_KEY"


def test_rate_limiter_token_bucket():
    t = [0.0]
    rl = RateLimiter(rpm=2, clock=lambda: t[0])
    assert rl.check("k") is None and rl.check("k") is None
    wait = rl.check("k")
    assert wait == pytest.approx(30.0)
    assert rl.check("other") is None, "buckets are per key"
    t[0] = 30.0
    assert rl.check("k") is None
    assert RateLimiter(rpm=0).check("k") is None, "0 disables limiting"


async def test_rate_limit_returns_429_with_retry_after(make_app, settings, upstream):
    upstream.on("api.openai.com", lambda r: httpx.Response(200, json=openai_completion()))
    async with make_app(settings_override=settings.model_copy(update={"rate_limit_rpm": 1})) as h:
        assert (await h.client.post("/v1/chat/completions", json=MSG, headers=AUTH)).status_code == 200
        r = await h.client.post("/v1/chat/completions", json=MSG, headers=AUTH)
    assert r.status_code == 429 and int(r.headers["retry-after"]) >= 1
    assert r.json()["error"]["code"] == "rate_limit_exceeded"


def test_settings_validation(tmp_path):
    base = {"ROUTY_API_KEY": "k" * 20, "ROUTY_ADMIN_API_KEY": "a" * 20, "_env_file": None}
    Settings(**base)
    with pytest.raises(ValidationError, match="ROUTY_API_KEY"):
        Settings(ROUTY_ADMIN_API_KEY="a" * 20, _env_file=None)
    with pytest.raises(ValidationError, match="ROUTY_ADMIN_API_KEY is required"):
        Settings(ROUTY_API_KEY="k" * 20, _env_file=None)
    with pytest.raises(ValidationError, match="must differ"):
        Settings(ROUTY_API_KEY="same" * 5, ROUTY_ADMIN_API_KEY="same" * 5, _env_file=None)
    with pytest.raises(ValidationError, match="at least 16"):
        Settings(ROUTY_ENV="production", ROUTY_API_KEY="short", ROUTY_ADMIN_API_KEY="a" * 20, _env_file=None)
    with pytest.raises(ValidationError, match="PRIVATE"):
        Settings(**base, ROUTY_ENV="production", ROUTY_ALLOW_PRIVATE_ENDPOINTS=True)
    s = Settings(**base, ROUTY_API_KEYS="x" * 20 + ", " + "y" * 20)
    assert len(s.inference_keys) == 3


def test_redaction():
    text = "key sk-abcdefghijklmnop and AIzaSyA0123456789abcdefghij Bearer tok_1234567890 api_key=zzzzzzzzzz"
    out = redact(text)
    assert "sk-abc" not in out and "AIza" not in out and "tok_123" not in out and "zzzzzzzz" not in out


# ------------------------------------------------------------------------- SSRF
@pytest.mark.parametrize("url", [
    "http://example.com/v1",            # plain http to a public host
    "https://localhost/v1", "https://127.0.0.1/v1", "https://10.1.2.3/v1", "https://192.168.0.1/v1",
    "https://169.254.169.254/latest", "https://[::1]/v1", "https://[::ffff:127.0.0.1]/v1",
    "https://100.64.0.1/v1", "https://metadata.google.internal/", "https://user:pw@example.com/v1",
    "ftp://example.com/", "https://0.0.0.0/",
])
def test_blocked_urls(url):
    with pytest.raises(EndpointNotAllowed):
        validate_endpoint_url(url)


def test_private_allowed_but_metadata_never():
    validate_endpoint_url("http://10.0.0.5:8000/v1", allow_private=True)
    validate_endpoint_url("http://localhost:11434/v1", allow_private=True)
    with pytest.raises(EndpointNotAllowed, match="metadata"):
        validate_endpoint_url("http://169.254.169.254/", allow_private=True)
    validate_endpoint_url("https://api.together.example.com/v1")


async def test_dns_resolution_is_checked():
    async def private(host, port):
        return ["10.0.0.7"]

    async def public(host, port):
        return ["93.184.216.34", "2606:2800:220:1:248:1893:25c8:1946"]

    with pytest.raises(EndpointNotAllowed, match="resolves to a private"):
        await check_endpoint_resolves_safely("https://rebind.example.com/v1", resolver=private)
    await check_endpoint_resolves_safely("https://ok.example.com/v1", resolver=public)


async def test_admin_cannot_register_internal_endpoint(make_app):
    async with make_app() as h:
        for url in ("https://127.0.0.1/v1", "http://internal.example.com/v1", "https://169.254.169.254/v1"):
            r = await h.client.post("/admin/providers", headers=ADMIN, json={"id": "evil", "base_url": url})
            assert r.status_code == 400, url
            assert r.json()["error"]["param"] == "base_url"


async def test_request_time_dns_rebinding_blocked(make_app, upstream):
    from tests.conftest import base_config
    resolved = {"ip": "93.184.216.34"}

    async def resolver(host, port):
        return [resolved["ip"]]

    upstream.on("custom.example.com", lambda r: httpx.Response(200, json=openai_completion("ok")))
    async with make_app(base_config(), dns_resolver=resolver) as h:
        ok = await h.client.post("/v1/chat/completions", headers=AUTH,
                                 json={"model": "custom/llm", "messages": [{"role": "user", "content": "hi"}]})
        resolved["ip"] = "169.254.169.254"
        blocked = await h.client.post("/v1/chat/completions", headers=AUTH,
                                      json={"model": "custom/llm", "messages": [{"role": "user", "content": "hi"}]})
    assert ok.status_code == 200
    assert blocked.status_code == 503 and blocked.json()["error"]["code"] == "provider_not_configured"
    assert upstream.count("custom.example.com") == 1


# ------------------------------------------------------------------- middleware
async def test_body_size_limit_and_request_id(make_app, settings):
    async with make_app(settings_override=settings.model_copy(update={"max_request_bytes": 2048})) as h:
        big = {"model": "openai/gpt-4.1-mini", "messages": [{"role": "user", "content": "x" * 5000}]}
        r = await h.client.post("/v1/chat/completions", headers=AUTH, json=big)
        assert r.status_code == 413 and r.json()["error"]["code"] == "request_too_large"

        async def chunked():
            yield b'{"model": "openai/gpt-4.1-mini", "messages": [{"role": "user", "content": "'
            for _ in range(10):
                yield b"y" * 500
            yield b'"}]}'

        r = await h.client.post("/v1/chat/completions", headers={**AUTH, "content-type": "application/json"},
                                content=chunked())
        assert r.status_code == 413, "counted bytes, not just Content-Length"
        r = await h.client.get("/health")
        assert len(r.headers["x-request-id"]) == 32


# ------------------------------------------------------------------- cost
def test_cost_estimation():
    price = PriceVersion(input_per_1m_tokens=2.0, output_per_1m_tokens=10.0, effective_from=date(2026, 1, 1))
    usage = Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500, source="provider")
    est = estimate_cost(usage, price)
    assert est.usd == pytest.approx((2.0 * 1000 + 10.0 * 500) / 1e6) and est.price is price
    assert estimate_cost(usage, None).usd is None
    assert estimate_cost(Usage(), price).usd is None and estimate_cost(Usage(), price).price is price
    assert estimate_cost(usage, PriceVersion(input_per_1m_tokens=1.0)).reason == "pricing incomplete"


def test_percentile_matches_linear_interpolation():
    assert percentile([], 0.5) is None
    assert percentile([5], 0.95) == 5
    assert percentile([1, 2, 3, 4], 0.5) == 2.5
    assert percentile(list(range(1, 101)), 0.95) == pytest.approx(95.05)


# --------------------------------------------------------------- telemetry
async def test_summary_aggregates(make_app, upstream):
    upstream.on("api.openai.com", lambda r: httpx.Response(200, json=openai_completion(prompt_tokens=1000,
                                                                                      completion_tokens=100)))
    upstream.on("integrate.api.nvidia.com", lambda r: httpx.Response(200, json=openai_completion(prompt_tokens=None)))
    async with make_app() as h:
        for _ in range(3):
            await h.client.post("/v1/chat/completions", headers=AUTH, json=MSG)
        await h.client.post("/v1/chat/completions", headers=AUTH,
                            json={"model": "nvidia/llama-3.3-70b", "messages": [{"role": "user", "content": "x"}]})
        await h.client.post("/v1/chat/completions", headers=AUTH, json={"model": "nope/x", "messages": MSG["messages"]})
        s = (await h.client.get("/admin/telemetry/summary", headers=ADMIN)).json()
        recent = (await h.client.get("/admin/telemetry/requests?limit=2", headers=ADMIN)).json()["data"]
    assert s["requests"] == {"total": 5, "successful": 4, "failed": 1, "success_rate": 0.8,
                             "by_status": {"success": 4, "error": 1}, "errors_by_type": {"model_not_found": 1}}
    assert s["tokens"]["input"] == 3000 and s["tokens"]["requests_with_provider_usage"] == 3
    assert s["cost"]["estimated_usd"] == pytest.approx(3 * (1.0 * 1000 + 2.0 * 100) / 1e6)
    assert s["cost"]["requests_with_cost"] == 3 and s["cost"]["coverage"] == 0.6
    assert s["distribution"]["provider"] == {"openai": 3, "nvidia_nim": 1}
    assert s["latency_ms"]["sample_size"] == 4 and s["latency_ms"]["p95"] is not None
    assert s["fallbacks"]["count"] == 0
    assert len(recent) == 2 and recent[0]["requested_model"] == "nope/x" and recent[0]["status"] == "error"


async def test_telemetry_snapshot_of_price_version(make_app, upstream):
    upstream.on("api.openai.com", lambda r: httpx.Response(200, json=openai_completion(prompt_tokens=10,
                                                                                      completion_tokens=10)))
    async with make_app() as h:
        await h.client.post("/v1/chat/completions", headers=AUTH, json=MSG)
        await h.flush()
        from routy.db.models import InferenceRequestRow
        async with h.gateway.repo.sessions() as s:
            row = (await s.scalars(select(InferenceRequestRow))).one()
    assert (row.price_input_per_1m, row.price_output_per_1m, row.price_source) == (1.0, 2.0, "test")
    assert row.price_effective_from == date(2026, 1, 1)


async def test_prompts_not_stored_by_default_but_opt_in(make_app, settings, upstream):
    from routy.db.models import RequestBodyRow
    upstream.on("api.openai.com", lambda r: httpx.Response(200, json=openai_completion("reply")))
    async with make_app() as h:
        await h.client.post("/v1/chat/completions", headers=AUTH, json=MSG)
        await h.flush()
        async with h.gateway.repo.sessions() as s:
            assert (await s.scalars(select(RequestBodyRow))).all() == []
    async with make_app(settings_override=settings.model_copy(update={"log_prompts": True})) as h:
        await h.client.post("/v1/chat/completions", headers=AUTH, json=MSG)
        await h.flush()
        async with h.gateway.repo.sessions() as s:
            body = (await s.scalars(select(RequestBodyRow))).one()
    assert body.request["messages"][0]["content"] == "hi"


async def test_telemetry_persistence_failure_does_not_break_requests(make_app, upstream):
    upstream.on("api.openai.com", lambda r: httpx.Response(200, json=openai_completion()))
    async with make_app() as h:
        async def broken(_records):
            raise RuntimeError("db down")
        h.gateway.repo.insert_records = broken
        r = await h.client.post("/v1/chat/completions", headers=AUTH, json=MSG)
        await h.flush()
        assert r.status_code == 200
        assert h.gateway.metrics.telemetry_failures._value.get() == 1


async def test_summary_window_excludes_old_rows(tmp_path):
    from routy.db.engine import make_async_engine, upgrade_head
    from routy.db.repository import Repository
    from routy.telemetry.usage import TelemetryRecord

    url = f"sqlite:///{(tmp_path / 'w.db').as_posix()}"
    upgrade_head(url)
    repo = Repository(make_async_engine(url))
    old = datetime.now(UTC) - timedelta(days=3)
    await repo.insert_records([
        TelemetryRecord(request_id="old", created_at=old, endpoint="chat.completions", requested_model="m",
                        status="success", streaming=False, latency_ms=10),
        TelemetryRecord(request_id="new", created_at=datetime.now(UTC), endpoint="chat.completions",
                        requested_model="m", status="success", streaming=False, latency_ms=20)])
    assert (await repo.summary(24, 100))["requests"]["total"] == 1
    assert (await repo.summary(24 * 7, 100))["requests"]["total"] == 2
    await repo.engine.dispose()


def test_env_example_loads(tmp_path, monkeypatch):
    """.env.example must parse into valid Settings exactly as shipped."""
    import shutil
    from pathlib import Path
    for k in list(__import__("os").environ):
        if k.startswith("ROUTY_") or k == "DATABASE_URL":
            monkeypatch.delenv(k)
    env = tmp_path / ".env"
    shutil.copy(Path(__file__).resolve().parents[2] / ".env.example", env)
    s = Settings(_env_file=env)
    assert s.env == "development" and s.rate_limit_rpm == 600 and s.log_prompts is False
    assert s.database_url == "sqlite:///./data/routy.db" and s.cors_origins in ([], "", None)
