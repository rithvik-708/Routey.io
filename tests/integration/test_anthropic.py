"""Anthropic Messages provider against a mocked api.anthropic.com."""

from __future__ import annotations

import json

import httpx

from tests.conftest import AUTH, PROVIDER_ENV, base_config, parse_sse, sse_body, sse_response

HOST = "api.anthropic.com"
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Weather",
                                           "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]


def message(content, stop="end_turn"):
    return {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-sonnet-5-5", "content": content,
            "stop_reason": stop, "usage": {"input_tokens": 20, "output_tokens": 8, "cache_read_input_tokens": 5,
                                           "cache_creation_input_tokens": 0}}


async def test_messages_translation(make_app, upstream):
    upstream.on(HOST, lambda r: httpx.Response(200, json=message([{"type": "text", "text": "It is sunny."}])))
    async with make_app() as h:
        r = await h.client.post("/v1/chat/completions", headers=AUTH, json={
            "model": "anthropic/sonnet", "stop": "END", "user": "user-42", "tools": TOOLS, "tool_choice": "required",
            "parallel_tool_calls": False,
            "messages": [
                {"role": "system", "content": "Be helpful."},
                {"role": "user", "content": "Weather in Paris and Rome?"},
                {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "toolu_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}},
                    {"id": "toolu_2", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Rome\"}"}}]},
                {"role": "tool", "tool_call_id": "toolu_1", "content": "22C"},
                {"role": "tool", "tool_call_id": "toolu_2", "content": "25C"},
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]},
            ]})
    assert r.status_code == 200, r.text
    sent = upstream.requests[-1]
    assert sent.url.path == "/v1/messages"
    assert sent.headers["x-api-key"] == PROVIDER_ENV["ANTHROPIC_API_KEY"]
    assert sent.headers["anthropic-version"] == "2026-10-21"
    p = json.loads(sent.content)
    assert p["model"] == "claude-sonnet-5-5"
    assert p["max_tokens"] == 1024, "Anthropic requires max_tokens: provider default used"
    assert p["system"] == "Be helpful."
    assert p["stop_sequences"] == ["END"] and p["metadata"] == {"user_id": "user-42"}
    assert p["tools"] == [{"name": "get_weather", "description": "Weather",
                           "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}}]
    assert p["tool_choice"] == {"type": "any", "disable_parallel_tool_use": True}
    roles = [m["role"] for m in p["messages"]]
    assert roles == ["user", "assistant", "user"], "tool results + following user turn merged into one user message"
    assert p["messages"][1]["content"][0] == {"type": "tool_use", "id": "toolu_1", "name": "get_weather",
                                              "input": {"city": "Paris"}}
    tool_results = [b for b in p["messages"][2]["content"] if b["type"] == "tool_result"]
    assert [b["tool_use_id"] for b in tool_results] == ["toolu_1", "toolu_2"]
    assert p["messages"][2]["content"][-1] == {"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}}
    assert "temperature" not in p
    body = r.json()
    assert body["choices"][0]["message"]["content"] == "It is sunny."
    assert body["usage"] == {"prompt_tokens": 25, "completion_tokens": 8, "total_tokens": 33,
                             "prompt_tokens_details": {"cached_tokens": 5}}


async def test_tool_use_response(make_app, upstream):
    upstream.on(HOST, lambda r: httpx.Response(200, json=message(
        [{"type": "text", "text": "Checking."}, {"type": "tool_use", "id": "toolu_9", "name": "get_weather",
                                                 "input": {"city": "Oslo"}}], stop="tool_use")))
    async with make_app() as h:
        r = await h.client.post("/v1/chat/completions", headers=AUTH, json={
            "model": "anthropic/sonnet", "tools": TOOLS, "messages": [{"role": "user", "content": "Oslo?"}]})
    c = r.json()["choices"][0]
    assert c["finish_reason"] == "tool_calls"
    assert c["message"]["tool_calls"] == [{"id": "toolu_9", "type": "function",
                                           "function": {"name": "get_weather", "arguments": "{\"city\": \"Oslo\"}"}}]


async def test_sampling_params_rejected_on_2026_version(make_app, upstream):
    async with make_app() as h:
        r = await h.client.post("/v1/chat/completions", headers=AUTH, json={
            "model": "anthropic/sonnet", "temperature": 0.2, "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 400
    err = r.json()["error"]
    assert err["code"] == "unsupported_parameter" and err["param"] == "temperature"
    assert "2026-10-21" in err["message"]
    assert upstream.count(HOST) == 0


async def test_sampling_params_dropped_when_configured(make_app, upstream):
    cfg = base_config()
    cfg["providers"][3]["unsupported_params"] = "drop"
    upstream.on(HOST, lambda r: httpx.Response(200, json=message([{"type": "text", "text": "ok"}])))
    async with make_app(cfg) as h:
        r = await h.client.post("/v1/chat/completions", headers=AUTH, json={
            "model": "anthropic/sonnet", "temperature": 0.2, "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200
    assert r.headers["x-routy-ignored-params"] == "temperature"
    assert "temperature" not in json.loads(upstream.requests[-1].content)


async def test_legacy_version_forwards_temperature(make_app, upstream):
    cfg = base_config()
    cfg["providers"][3]["options"] = {"anthropic_version": "2023-06-01"}
    upstream.on(HOST, lambda r: httpx.Response(200, json=message([{"type": "text", "text": "ok"}])))
    async with make_app(cfg) as h:
        ok = await h.client.post("/v1/chat/completions", headers=AUTH, json={
            "model": "anthropic/sonnet", "temperature": 0.5, "messages": [{"role": "user", "content": "hi"}]})
        bad = await h.client.post("/v1/chat/completions", headers=AUTH, json={
            "model": "anthropic/sonnet", "temperature": 1.5, "messages": [{"role": "user", "content": "hi"}]})
    assert ok.status_code == 200 and json.loads(upstream.requests[-1].content)["temperature"] == 0.5
    assert upstream.requests[-1].headers["anthropic-version"] == "2023-06-01"
    assert bad.status_code == 400 and "[0, 1]" in bad.json()["error"]["message"]


async def test_stream_text_and_tool_calls(make_app, upstream):
    events = [
        {"type": "message_start", "message": {"id": "msg_1", "usage": {"input_tokens": 15, "output_tokens": 1}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "ping"},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Let me check"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "id": "toolu_5",
                                                                      "name": "get_weather", "input": {}}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": "{\"city\":"}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": "\"Oslo\"}"}},
        {"type": "content_block_stop", "index": 1},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 12}},
        {"type": "message_stop"},
    ]
    upstream.on(HOST, lambda r: sse_response(sse_body(events, named=True)))
    async with make_app() as h:
        r = await h.client.post("/v1/chat/completions", headers=AUTH, json={
            "model": "anthropic/sonnet", "stream": True, "stream_options": {"include_usage": True}, "tools": TOOLS,
            "messages": [{"role": "user", "content": "Oslo?"}]})
        out = parse_sse(r.text)
        await h.flush()
        rec = (await h.recent(1))[0]
    assert json.loads(upstream.requests[-1].content)["stream"] is True
    deltas = [c["choices"][0]["delta"] for c in out if isinstance(c, dict) and c.get("choices")]
    assert deltas[0] == {"role": "assistant", "content": ""}
    assert deltas[1] == {"content": "Let me check"}
    assert deltas[2]["tool_calls"][0] == {"index": 0, "id": "toolu_5", "type": "function",
                                          "function": {"name": "get_weather", "arguments": ""}}
    args = "".join(d["tool_calls"][0]["function"]["arguments"] for d in deltas[3:5])
    assert json.loads(args) == {"city": "Oslo"}
    finish = [c["choices"][0]["finish_reason"] for c in out if isinstance(c, dict) and c.get("choices")]
    assert finish[-1] == "tool_calls"
    assert out[-2]["usage"] == {"prompt_tokens": 15, "completion_tokens": 12, "total_tokens": 27}
    assert rec["input_tokens"] == 15 and rec["output_tokens"] == 12
    assert rec["estimated_cost"] == round((2.0 * 15 + 10.0 * 12) / 1e6, 10)


async def test_stream_error_event_before_tokens_falls_back(make_app, upstream):
    """An overloaded error before any event is received triggers fallback, not a broken stream."""
    cfg = base_config()
    cfg["models"][3]["fallbacks"] = ["openai/gpt-4.1-mini"]
    upstream.on(HOST, lambda r: httpx.Response(529, json={"type": "error", "error": {"type": "overloaded_error",
                                                                                      "message": "Overloaded"}}))
    from tests.conftest import openai_stream
    upstream.on("api.openai.com", lambda r: sse_response(openai_stream(["fine"])))
    async with make_app(cfg) as h:
        r = await h.client.post("/v1/chat/completions", headers=AUTH, json={
            "model": "anthropic/sonnet", "stream": True, "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200
    assert r.headers["x-routy-model"] == "openai/gpt-4.1-mini" and r.headers["x-routy-fallback"] == "1"
    assert upstream.count(HOST) == 3, "529 is retried (max_retries=2) before falling back"
    assert "fine" in r.text


async def test_mid_stream_error_event(make_app, upstream):
    events = [
        {"type": "message_start", "message": {"id": "m", "usage": {"input_tokens": 3, "output_tokens": 0}}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hi"}},
        {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}},
    ]
    upstream.on(HOST, lambda r: sse_response(sse_body(events, named=True)))
    async with make_app() as h:
        r = await h.client.post("/v1/chat/completions", headers=AUTH, json={
            "model": "anthropic/sonnet", "stream": True, "messages": [{"role": "user", "content": "hi"}]})
    out = parse_sse(r.text)
    assert out[1]["choices"][0]["delta"]["content"] == "Hi"
    assert out[-2]["error"]["code"] == "upstream_upstream_server" and out[-1] == "[DONE]"


async def test_n_greater_than_one_rejected(make_app, upstream):
    async with make_app() as h:
        r = await h.client.post("/v1/chat/completions", headers=AUTH, json={
            "model": "anthropic/sonnet", "n": 2, "messages": [{"role": "user", "content": "hi"}]})
        r1 = await h.client.post("/v1/chat/completions", headers=AUTH, json={
            "model": "anthropic/sonnet", "n": 1, "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 400 and r.json()["error"]["param"] == "n"
    assert r1.status_code != 400 or r1.json()["error"]["param"] != "n"
