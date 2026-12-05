"""OpenAI, NVIDIA NIM, Groq and custom OpenAI-compatible providers against mocked upstreams."""

from __future__ import annotations

import json

import httpx
import pytest

from tests.conftest import AUTH, PROVIDER_ENV, openai_completion, openai_stream, parse_sse, sse_response

CHAT = {"messages": [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}]}


@pytest.mark.parametrize("model,host,path,key_env,provider_model", [
    ("openai/gpt-4.1-mini", "api.openai.com", "/v1/chat/completions", "OPENAI_API_KEY", "gpt-4.1-mini"),
    ("nvidia/llama-3.3-70b", "integrate.api.nvidia.com", "/v1/chat/completions", "NVIDIA_NIM_API_KEY",
     "meta/llama-3.3-70b-instruct"),
    ("groq/gpt-oss-20b", "api.groq.com", "/openai/v1/chat/completions", "GROQ_API_KEY", "openai/gpt-oss-20b"),
    ("custom/llm", "custom.example.com", "/v1/chat/completions", "CUSTOM_LLM_KEY", "my-llm"),
])
async def test_forwarding_and_normalisation(make_app, upstream, model, host, path, key_env, provider_model):
    upstream.on(host, lambda r: httpx.Response(200, json=openai_completion("pong", prompt_tokens=12, completion_tokens=3)))
    async with make_app() as h:
        r = await h.client.post("/v1/chat/completions", headers=AUTH,
                                json={"model": model, **CHAT, "temperature": 0.3, "max_tokens": 50, "seed": 7,
                                      "routy": {"tags": {"feature": "test"}}})
    assert r.status_code == 200, r.text
    sent = upstream.requests[-1]
    assert sent.url.host == host and sent.url.path == path
    assert sent.headers["authorization"] == f"Bearer {PROVIDER_ENV[key_env]}"
    payload = json.loads(sent.content)
    assert payload["model"] == provider_model
    assert payload["temperature"] == 0.3 and payload["max_tokens"] == 50 and payload["seed"] == 7
    assert "routy" not in payload, "Routy extension must never be forwarded upstream"
    body = r.json()
    assert body["model"] == model
    assert body["id"].startswith("chatcmpl-") and body["id"] != "chatcmpl-upstream"
    assert body["choices"][0]["message"]["content"] == "pong"
    assert body["usage"] == {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15}
    assert r.headers["x-routy-model"] == model
    assert r.headers["x-routy-fallback"] == "0"
    assert r.headers["x-request-id"] == r.headers["x-routy-request-id"]


async def test_usage_absent_is_not_invented(make_app, upstream):
    upstream.on("api.openai.com", lambda r: httpx.Response(200, json=openai_completion("x", prompt_tokens=None)))
    async with make_app() as h:
        r = await h.client.post("/v1/chat/completions", headers=AUTH, json={"model": "openai/gpt-4.1-mini", **CHAT})
        assert r.status_code == 200
        assert "usage" not in r.json()
        await h.flush()
        rec = (await h.recent(1))[0]
    assert rec["usage_source"] == "unavailable"
    assert rec["input_tokens"] is None and rec["estimated_cost"] is None


async def test_stream_passthrough_with_and_without_usage(make_app, upstream):
    upstream.on("api.openai.com", lambda r: sse_response(openai_stream(["Hel", "lo"])))
    async with make_app() as h:
        r = await h.client.post("/v1/chat/completions", headers=AUTH,
                                json={"model": "openai/gpt-4.1-mini", **CHAT, "stream": True})
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        events = parse_sse(r.text)
        assert events[-1] == "[DONE]"
        chunks = events[:-1]
        assert "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"]) == "Hello"
        assert all(c["model"] == "openai/gpt-4.1-mini" and c["object"] == "chat.completion.chunk" for c in chunks)
        assert len({c["id"] for c in chunks}) == 1
        assert not any("usage" in c for c in chunks), "usage chunk only when the client asks for it"
        # Upstream is always asked for usage so telemetry has it.
        assert json.loads(upstream.requests[-1].content)["stream_options"] == {"include_usage": True}

        r2 = await h.client.post("/v1/chat/completions", headers=AUTH,
                                 json={"model": "openai/gpt-4.1-mini", **CHAT, "stream": True,
                                       "stream_options": {"include_usage": True}})
        ev2 = parse_sse(r2.text)
        assert ev2[-2]["choices"] == [] and ev2[-2]["usage"]["total_tokens"] == 9
        await h.flush()
        recs = (await h.recent(2))
    assert all(rec["streaming"] and rec["status"] == "success" for rec in recs)
    assert recs[0]["output_tokens"] == 2 and recs[0]["time_to_first_token_ms"] is not None


async def test_stream_usage_disabled_per_provider(make_app, upstream):
    from tests.conftest import base_config
    cfg = base_config()
    cfg["providers"][5]["stream_usage"] = False
    upstream.on("custom.example.com", lambda r: sse_response(openai_stream(["a"], usage=False)))
    async with make_app(cfg) as h:
        r = await h.client.post("/v1/chat/completions", headers=AUTH,
                                json={"model": "custom/llm", **CHAT, "stream": True})
        assert r.status_code == 200
    assert "stream_options" not in json.loads(upstream.requests[-1].content)


async def test_legacy_completions_on_custom_provider(make_app, upstream):
    def handler(r: httpx.Request) -> httpx.Response:
        assert r.url.path == "/v1/completions"
        return httpx.Response(200, json={"id": "cmpl-up", "object": "text_completion", "created": 1, "model": "my-llm",
                                         "choices": [{"index": 0, "text": " world", "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}})
    upstream.on("custom.example.com", handler)
    async with make_app() as h:
        r = await h.client.post("/v1/completions", headers=AUTH, json={"model": "custom/llm", "prompt": "hello"})
        assert r.status_code == 200, r.text
        assert r.json()["object"] == "text_completion" and r.json()["choices"][0]["text"] == " world"
        assert r.json()["id"].startswith("cmpl-")
        # A chat-only model rejects legacy completions clearly.
        r2 = await h.client.post("/v1/completions", headers=AUTH, json={"model": "openai/gpt-4.1-mini", "prompt": "x"})
        assert r2.status_code == 400 and r2.json()["error"]["code"] == "unsupported_operation"


async def test_mid_stream_error_is_reported_in_stream(make_app, upstream):
    body = (b'data: {"choices":[{"index":0,"delta":{"role":"assistant","content":"par"}}]}\n\n'
            b'data: {"error":{"message":"upstream exploded"}}\n\n')
    upstream.on("api.openai.com", lambda r: sse_response(body))
    async with make_app() as h:
        r = await h.client.post("/v1/chat/completions", headers=AUTH,
                                json={"model": "openai/gpt-4.1-mini", **CHAT, "stream": True})
        events = parse_sse(r.text)
        assert events[0]["choices"][0]["delta"]["content"] == "par"
        assert "error" in events[-2] and events[-1] == "[DONE]"
        assert "exploded" not in json.dumps(events[-2]), "internal provider detail must not leak"
        await h.flush()
        assert (await h.recent(1))[0]["status"] == "stream_error"
