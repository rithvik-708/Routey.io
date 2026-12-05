"""Provider errors, timeouts, retries and fallback execution through the full app."""

from __future__ import annotations

import httpx

from tests.conftest import AUTH, base_config, openai_completion, openai_stream, sse_response

NIM = "integrate.api.nvidia.com"
OAI = "api.openai.com"
GROQ = "api.groq.com"
REQ = {"model": "nvidia/llama-3.3-70b", "messages": [{"role": "user", "content": "hi"}]}


def ok(content="from fallback"):
    return lambda r: httpx.Response(200, json=openai_completion(content))


async def test_transient_failure_falls_back_with_trace(make_app, upstream):
    upstream.on(NIM, lambda r: httpx.Response(503, text="unavailable"))
    upstream.on(OAI, ok())
    async with make_app() as h:
        r = await h.client.post("/v1/chat/completions", headers=AUTH, json=REQ)
        await h.flush()
        rec = (await h.recent(1))[0]
    assert r.status_code == 200
    assert r.json()["model"] == "openai/gpt-4.1-mini"
    assert r.headers["x-routy-fallback"] == "1" and r.headers["x-routy-retries"] == "2"
    assert upstream.count(NIM) == 3 and upstream.count(OAI) == 1
    assert rec["requested_model"] == "nvidia/llama-3.3-70b" and rec["routed_model"] == "nvidia/llama-3.3-70b"
    assert rec["selected_model"] == "openai/gpt-4.1-mini" and rec["fallback_used"] is True
    attempts = rec["routing"]["attempts"]
    assert [a["model_id"] for a in attempts] == ["nvidia/llama-3.3-70b"] * 3 + ["openai/gpt-4.1-mini"]
    assert [a["status"] for a in attempts] == ["error", "error", "error", "success"]
    assert attempts[0]["error_kind"] == "upstream_server" and attempts[0]["upstream_status"] == 503


async def test_second_fallback_used_when_first_fails(make_app, upstream):
    upstream.on(NIM, lambda r: httpx.Response(500))
    upstream.on(OAI, lambda r: httpx.Response(429, json={"error": {"message": "slow down"}}, headers={"retry-after": "60"}))
    upstream.on(GROQ, ok("groq"))
    async with make_app() as h:
        r = await h.client.post("/v1/chat/completions", headers=AUTH, json=REQ)
    assert r.status_code == 200 and r.json()["model"] == "groq/gpt-oss-20b"
    assert upstream.count(OAI) == 1, "Retry-After beyond the cap skips straight to the next fallback"


async def test_auth_failure_neither_retried_nor_fallback(make_app, upstream):
    upstream.on(NIM, lambda r: httpx.Response(401, json={"error": {"message": "bad key nvapi-SECRET123456"}}))
    upstream.on(OAI, ok())
    async with make_app() as h:
        r = await h.client.post("/v1/chat/completions", headers=AUTH, json=REQ)
    assert r.status_code == 502
    err = r.json()["error"]
    assert err["code"] == "provider_authentication_failed"
    assert "SECRET" not in r.text and "nvapi" not in r.text
    assert upstream.count(NIM) == 1 and upstream.count(OAI) == 0


async def test_upstream_invalid_request_surfaces_as_400_without_fallback(make_app, upstream):
    upstream.on(NIM, lambda r: httpx.Response(400, json={"error": {"message": "max_tokens is too large"}}))
    upstream.on(OAI, ok())
    async with make_app() as h:
        r = await h.client.post("/v1/chat/completions", headers=AUTH, json=REQ)
    assert r.status_code == 400 and "max_tokens is too large" in r.json()["error"]["message"]
    assert upstream.count(OAI) == 0


async def test_timeout_retried_then_504(make_app, upstream):
    cfg = base_config()
    cfg["models"][1]["fallbacks"] = []

    def timeout(r):
        raise httpx.ReadTimeout("read timed out", request=r)

    upstream.on(NIM, timeout)
    async with make_app(cfg) as h:
        r = await h.client.post("/v1/chat/completions", headers=AUTH, json=REQ)
        await h.flush()
        rec = (await h.recent(1))[0]
    assert r.status_code == 504 and r.json()["error"]["code"] == "upstream_timeout"
    assert upstream.count(NIM) == 3
    assert rec["status"] == "error" and rec["error_type"] == "timeout" and rec["retry_count"] == 2


async def test_connection_error_falls_back(make_app, upstream):
    def boom(r):
        raise httpx.ConnectError("connection refused", request=r)

    upstream.on(NIM, boom)
    upstream.on(OAI, ok())
    async with make_app() as h:
        r = await h.client.post("/v1/chat/completions", headers=AUTH, json=REQ)
    assert r.status_code == 200 and r.headers["x-routy-provider"] == "openai"


async def test_all_candidates_fail_returns_last_error(make_app, upstream):
    for host in (NIM, OAI, GROQ):
        upstream.on(host, lambda r: httpx.Response(502))
    async with make_app() as h:
        r = await h.client.post("/v1/chat/completions", headers=AUTH, json=REQ)
    assert r.status_code == 502
    # max_total_attempts (6) caps the work across all candidates: no retry storm
    assert len(upstream.requests) == 6


async def test_fallback_can_be_disabled_per_request(make_app, upstream):
    upstream.on(NIM, lambda r: httpx.Response(503))
    upstream.on(OAI, ok())
    async with make_app() as h:
        r = await h.client.post("/v1/chat/completions", headers=AUTH, json={**REQ, "routy": {"fallback": False}})
    assert r.status_code == 502 and upstream.count(OAI) == 0


async def test_request_level_fallback_models(make_app, upstream):
    upstream.on(NIM, lambda r: httpx.Response(503))
    upstream.on(GROQ, ok("groq"))
    async with make_app() as h:
        r = await h.client.post("/v1/chat/completions", headers=AUTH,
                                json={**REQ, "routy": {"fallback_models": ["groq/gpt-oss-20b", "nvidia/llama-3.3-70b"]}})
    assert r.json()["model"] == "groq/gpt-oss-20b" and upstream.count(OAI) == 0


async def test_alias_with_fallbacks(make_app, upstream):
    upstream.on(GROQ, lambda r: httpx.Response(500))
    upstream.on(OAI, ok())
    async with make_app() as h:
        r = await h.client.post("/v1/chat/completions", headers=AUTH,
                                json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]})
        await h.flush()
        rec = (await h.recent(1))[0]
    assert r.status_code == 200 and r.json()["model"] == "openai/gpt-4.1-mini"
    assert rec["requested_model"] == "fast" and rec["routed_model"] == "groq/gpt-oss-20b"
    assert "alias 'fast'" in rec["routing"]["reason"]


async def test_streaming_falls_back_before_first_token(make_app, upstream):
    upstream.on(NIM, lambda r: httpx.Response(503))
    upstream.on(OAI, lambda r: sse_response(openai_stream(["ok"])))
    async with make_app() as h:
        r = await h.client.post("/v1/chat/completions", headers=AUTH, json={**REQ, "stream": True})
    assert r.status_code == 200 and r.headers["x-routy-model"] == "openai/gpt-4.1-mini"
    assert '"content":"ok"' in r.text


async def test_streaming_error_before_commit_is_http_error(make_app, upstream):
    cfg = base_config()
    cfg["models"][1]["fallbacks"] = []
    upstream.on(NIM, lambda r: httpx.Response(429, json={"error": {"message": "rate"}}, headers={"retry-after": "30"}))
    async with make_app(cfg) as h:
        r = await h.client.post("/v1/chat/completions", headers=AUTH, json={**REQ, "stream": True})
    assert r.status_code == 429
    assert r.headers["retry-after"] == "30"
    assert r.json()["error"]["type"] == "rate_limit_error"


async def test_fallback_skips_models_that_cannot_honour_params(make_app, upstream):
    cfg = base_config()
    cfg["models"][1]["fallbacks"] = ["anthropic/sonnet", "openai/gpt-4.1-mini"]
    upstream.on(NIM, lambda r: httpx.Response(503))
    upstream.on(OAI, ok())
    async with make_app(cfg) as h:
        r = await h.client.post("/v1/chat/completions", headers=AUTH, json={**REQ, "seed": 3})
        await h.flush()
        rec = (await h.recent(1))[0]
    assert r.status_code == 200 and r.json()["model"] == "openai/gpt-4.1-mini"
    skipped = [a for a in rec["routing"]["attempts"] if a["status"] == "skipped"]
    assert skipped[0]["model_id"] == "anthropic/sonnet" and "seed" in skipped[0]["detail"]


async def test_deadline_bounds_total_time(make_app, upstream, settings):
    """A per-request routy.timeout shorter than the backoff stops retrying early."""
    upstream.on(NIM, lambda r: httpx.Response(503))
    cfg = base_config()
    cfg["models"][1]["fallbacks"] = []
    import asyncio

    async def real_sleep(s):
        await asyncio.sleep(s)

    s = settings.model_copy(update={"retry_base_delay": 5.0, "retry_max_delay": 5.0})
    async with make_app(cfg, settings_override=s, sleep=real_sleep, rng=lambda: 1.0) as h:
        r = await h.client.post("/v1/chat/completions", headers=AUTH, json={**REQ, "routy": {"timeout": 1}})
    assert r.status_code == 502
    assert upstream.count(NIM) == 1, "a 5s backoff does not fit in a 1s deadline, so no retry"


async def test_retired_model_410_falls_back(make_app, upstream):
    """NIM answers 410 Gone for end-of-life models: treated as not_found, so fallback applies."""
    upstream.on(NIM, lambda r: httpx.Response(410, json={"title": "Gone", "status": 410,
                                                         "detail": "The model has reached its end of life"}))
    upstream.on(OAI, ok())
    async with make_app() as h:
        r = await h.client.post("/v1/chat/completions", headers=AUTH, json=REQ)
        await h.flush()
        rec = (await h.recent(1))[0]
    assert r.status_code == 200 and r.json()["model"] == "openai/gpt-4.1-mini"
    assert upstream.count(NIM) == 1, "not retried"
    assert rec["routing"]["attempts"][0]["error_kind"] == "not_found"
