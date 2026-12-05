"""Contract test: the official ``openai`` Python SDK talks to Routy unmodified."""

from __future__ import annotations

import httpx
import openai
import pytest

from tests.conftest import ADMIN, INFER_KEY, openai_completion, openai_stream, sse_response

OAI = "api.openai.com"


def sdk(h, key: str = INFER_KEY) -> openai.AsyncOpenAI:
    return openai.AsyncOpenAI(base_url="http://routy/v1", api_key=key, http_client=h.client, max_retries=0)


async def test_chat_completion_via_sdk(make_app, upstream):
    upstream.on(OAI, lambda r: httpx.Response(200, json=openai_completion("hello from sdk")))
    async with make_app() as h:
        c = sdk(h)
        resp = await c.chat.completions.create(model="openai/gpt-4.1-mini",
                                               messages=[{"role": "user", "content": "hi"}], temperature=0.2)
        raw = await c.chat.completions.with_raw_response.create(model="openai/gpt-4.1-mini",
                                                                messages=[{"role": "user", "content": "hi"}])
        await h.flush()
        recs = (await h.recent(5))
    assert resp.choices[0].message.content == "hello from sdk"
    assert resp.model == "openai/gpt-4.1-mini" and resp.id.startswith("chatcmpl-")
    assert resp.usage.prompt_tokens == 10 and resp.usage.total_tokens == 15
    assert raw.headers["x-routy-provider"] == "openai" and raw.headers["x-request-id"]
    assert len(recs) == 2 and all(r["status"] == "success" for r in recs)
    assert recs[0]["estimated_cost"] == pytest.approx((10 * 1.0 + 5 * 2.0) / 1e6)


async def test_streaming_via_sdk(make_app, upstream):
    upstream.on(OAI, lambda r: sse_response(openai_stream(["Hel", "lo", "!"])))
    async with make_app() as h:
        stream = await sdk(h).chat.completions.create(
            model="openai/gpt-4.1-mini", messages=[{"role": "user", "content": "hi"}], stream=True,
            stream_options={"include_usage": True})
        text, usage, ids = "", None, set()
        async for chunk in stream:
            ids.add(chunk.id)
            assert chunk.model == "openai/gpt-4.1-mini"
            if chunk.choices and chunk.choices[0].delta.content:
                text += chunk.choices[0].delta.content
            if chunk.usage:
                usage = chunk.usage
        await h.flush()
        rec = (await h.recent(1))[0]
    assert text == "Hello!" and len(ids) == 1
    assert usage.completion_tokens == 3
    assert rec["streaming"] is True and rec["status"] == "success" and rec["time_to_first_token_ms"] is not None
    assert rec["output_tokens"] == 3


async def test_models_list_via_sdk(make_app):
    async with make_app() as h:
        page = await sdk(h).models.list()
        one = await sdk(h).models.retrieve("anthropic/sonnet")
    ids = {m.id for m in page.data}
    assert {"openai/gpt-4.1-mini", "anthropic/sonnet", "custom/llm", "fast"} <= ids
    assert one.id == "anthropic/sonnet" and one.owned_by == "anthropic"


async def test_legacy_completions_via_sdk(make_app, upstream):
    upstream.on("custom.example.com", lambda r: httpx.Response(200, json={
        "id": "cmpl-u", "object": "text_completion", "created": 1, "model": "my-llm",
        "choices": [{"index": 0, "text": " world", "finish_reason": "stop", "logprobs": None}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}))
    async with make_app() as h:
        resp = await sdk(h).completions.create(model="custom/llm", prompt="hello", max_tokens=5)
    assert resp.choices[0].text == " world" and resp.model == "custom/llm"
    assert upstream.requests[0].headers["authorization"] == "Bearer custom-test-key"
    assert upstream.requests[0].url.path == "/v1/completions"


async def test_sdk_error_types(make_app, upstream):
    upstream.on("custom.example.com", lambda r: httpx.Response(
        429, json={"error": {"message": "slow"}}, headers={"retry-after": "120"}))
    msgs = [{"role": "user", "content": "hi"}]
    async with make_app() as h:
        with pytest.raises(openai.AuthenticationError):
            await sdk(h, "wrong-key").chat.completions.create(model="openai/gpt-4.1-mini", messages=msgs)
        with pytest.raises(openai.NotFoundError) as nf:
            await sdk(h).chat.completions.create(model="nope/model", messages=msgs)
        assert nf.value.code == "model_not_found"
        with pytest.raises(openai.BadRequestError) as br:
            await sdk(h).chat.completions.create(model="openai/gpt-4.1-mini", messages=msgs,
                                                 extra_body={"frobnicate": True})
        assert br.value.code == "unsupported_parameter"
        with pytest.raises(openai.RateLimitError) as rl:
            await sdk(h).chat.completions.create(model="custom/llm", messages=msgs)
        assert rl.value.response.headers["retry-after"] == "120"
        await h.flush()
        summary = (await h.client.get("/admin/telemetry/summary", headers=ADMIN)).json()
    # 401 and request-schema 400s are rejected before routing (access log only); routed failures are telemetry.
    assert summary["requests"]["failed"] == 2
    assert summary["requests"]["errors_by_type"] == {"model_not_found": 1, "rate_limit": 1}
