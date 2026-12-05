"""Native Gemini provider against a mocked generativelanguage.googleapis.com."""

from __future__ import annotations

import json

import httpx

from tests.conftest import AUTH, PROVIDER_ENV, parse_sse, sse_body, sse_response

HOST = "generativelanguage.googleapis.com"


def gemini_response(text="Bonjour", thoughts=4, finish="STOP"):
    return {"candidates": [{"index": 0, "finishReason": finish,
                            "content": {"role": "model", "parts": [{"text": "thinking...", "thought": True},
                                                                   {"text": text}]}}],
            "usageMetadata": {"promptTokenCount": 11, "candidatesTokenCount": 6, "thoughtsTokenCount": thoughts,
                              "totalTokenCount": 21}, "responseId": "g-1"}


async def test_generate_translation_and_usage(make_app, upstream):
    upstream.on(HOST, lambda r: httpx.Response(200, json=gemini_response()))
    async with make_app() as h:
        r = await h.client.post("/v1/chat/completions", headers=AUTH, json={
            "model": "gemini/flash", "temperature": 0.2, "top_p": 0.9, "max_tokens": 64, "stop": ["END"],
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Hi"},
                         {"role": "assistant", "content": "Hello"}, {"role": "user", "content": [
                             {"type": "text", "text": "What is this?"},
                             {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}]}]})
    assert r.status_code == 200, r.text
    sent = upstream.requests[-1]
    assert sent.url.path == "/v1beta/models/gemini-2.5-flash:generateContent"
    assert sent.headers["x-goog-api-key"] == PROVIDER_ENV["GEMINI_API_KEY"]
    assert "authorization" not in sent.headers
    p = json.loads(sent.content)
    assert p["systemInstruction"] == {"parts": [{"text": "You are terse."}]}
    assert [c["role"] for c in p["contents"]] == ["user", "model", "user"]
    assert p["contents"][2]["parts"][1] == {"inlineData": {"mimeType": "image/png", "data": "iVBORw0KGgo="}}
    assert p["generationConfig"] == {"temperature": 0.2, "topP": 0.9, "maxOutputTokens": 64, "stopSequences": ["END"],
                                     "responseMimeType": "application/json"}
    body = r.json()
    assert body["choices"][0]["message"]["content"] == "Bonjour", "thought parts are excluded from the answer"
    assert body["choices"][0]["finish_reason"] == "stop"
    # completion tokens = candidates + thoughts (reasoning counted, as in Orco-ai)
    assert body["usage"] == {"prompt_tokens": 11, "completion_tokens": 10, "total_tokens": 21,
                             "completion_tokens_details": {"reasoning_tokens": 4}}


async def test_stream(make_app, upstream):
    events = [
        {"candidates": [{"index": 0, "content": {"parts": [{"text": "Bon"}]}}]},
        {"candidates": [{"index": 0, "content": {"parts": [{"text": "jour"}]}, "finishReason": "MAX_TOKENS"}],
         "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 2, "totalTokenCount": 5}},
    ]
    upstream.on(HOST, lambda r: sse_response(sse_body(events)))
    async with make_app() as h:
        r = await h.client.post("/v1/chat/completions", headers=AUTH, json={
            "model": "gemini/flash", "stream": True, "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": "hi"}]})
        out = parse_sse(r.text)
    assert upstream.requests[-1].url.path.endswith(":streamGenerateContent")
    assert upstream.requests[-1].url.params["alt"] == "sse"
    assert out[0]["choices"][0]["delta"] == {"role": "assistant", "content": "Bon"}
    assert out[1]["choices"][0]["delta"] == {"content": "jour"} and out[1]["choices"][0]["finish_reason"] == "length"
    assert out[2]["usage"] == {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
    assert out[3] == "[DONE]"


async def test_unsupported_params_rejected_not_dropped(make_app, upstream):
    async with make_app() as h:
        r = await h.client.post("/v1/chat/completions", headers=AUTH, json={
            "model": "gemini/flash", "logprobs": True, "messages": [{"role": "user", "content": "hi"}]})
        assert r.status_code == 400
        assert r.json()["error"]["code"] == "unsupported_parameter" and r.json()["error"]["param"] == "logprobs"
        r2 = await h.client.post("/v1/chat/completions", headers=AUTH, json={
            "model": "gemini/flash", "response_format": {"type": "json_schema", "json_schema": {"name": "x"}},
            "messages": [{"role": "user", "content": "hi"}]})
        assert r2.status_code == 400 and "json_object only" in r2.json()["error"]["message"]
        # tools: the Gemini model is registered without the tools capability
        r3 = await h.client.post("/v1/chat/completions", headers=AUTH, json={
            "model": "gemini/flash", "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]})
        assert r3.status_code == 400 and "tools" in r3.json()["error"]["message"]
    assert upstream.count(HOST) == 0, "rejected before any upstream call"


async def test_no_op_params_dropped_and_reported(make_app, upstream):
    upstream.on(HOST, lambda r: httpx.Response(200, json=gemini_response()))
    async with make_app() as h:
        r = await h.client.post("/v1/chat/completions", headers=AUTH, json={
            "model": "gemini/flash", "user": "u-1", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200
    assert r.headers["x-routy-ignored-params"] == "user"


async def test_rate_limit_retry_info_is_honoured(make_app, upstream):
    calls = {"n": 0}
    sleeps: list[float] = []

    def handler(r):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, json={"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "quota",
                                                       "details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo",
                                                                    "retryDelay": "2s"}]}})
        return httpx.Response(200, json=gemini_response())

    async def fake_sleep(s):
        sleeps.append(s)

    upstream.on(HOST, handler)
    async with make_app(sleep=fake_sleep) as h:
        r = await h.client.post("/v1/chat/completions", headers=AUTH, json={
            "model": "gemini/flash", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200 and r.headers["x-routy-retries"] == "1"
    assert sleeps == [2.0]


async def test_blocked_prompt_is_content_filter(make_app, upstream):
    upstream.on(HOST, lambda r: httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}}))
    async with make_app() as h:
        r = await h.client.post("/v1/chat/completions", headers=AUTH, json={
            "model": "gemini/flash", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 400 and r.json()["error"]["code"] == "content_filter"
    assert upstream.count(HOST) == 1, "content filter is neither retried nor falls back"
