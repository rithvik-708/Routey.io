from __future__ import annotations

import pytest
from pydantic import ValidationError

from routy.core.request_validator import ChatCompletionRequest, CompletionRequest, RequestFeatures
from routy.core.response_normalizer import normalize_chunk, normalize_response, usage_chunk
from routy.providers.base import ProviderResponse, Usage
from tests.conftest import AUTH

MSG = [{"role": "user", "content": "hello"}]


def test_known_params_accepted_and_tracked():
    r = ChatCompletionRequest(model="a/b", messages=MSG, temperature=0.5, max_tokens=10, user="u",
                              routy={"tags": {"team": "x"}, "fallback_models": ["c/d"]})
    assert r.used_params() == {"temperature", "max_tokens", "user"}
    assert r.routy.tags == {"team": "x"}


@pytest.mark.parametrize("payload,match", [
    ({"temperature": 3}, "less than or equal"),
    ({"top_p": -0.1}, "greater than or equal"),
    ({"stop": ["a", "b", "c", "d", "e"]}, "at most 4"),
    ({"tool_choice": "auto"}, "requires tools"),
    ({"stream_options": {"include_usage": True}}, "only allowed when stream"),
    ({"tool_choice": "sometimes", "tools": [{"type": "function", "function": {"name": "f"}}]}, "tool_choice"),
    ({"response_format": {"type": "yaml"}}, "response_format"),
    ({"messages": []}, "at least 1"),
    ({"messages": [{"role": "tool", "content": "x"}]}, "tool_call_id"),
    ({"messages": [{"role": "robot", "content": "x"}]}, "role"),
    ({"model": "has spaces"}, "model"),
    ({"routy": {"unknown": 1}}, "Extra inputs"),
])
def test_invalid_requests(payload, match):
    with pytest.raises(ValidationError, match=match):
        ChatCompletionRequest(**{"model": "a/b", "messages": MSG, **payload})


def test_unknown_top_level_parameter_rejected():
    with pytest.raises(ValidationError, match="Extra inputs"):
        ChatCompletionRequest(model="a/b", messages=MSG, frobnicate=True)


def test_features_are_content_free():
    r = ChatCompletionRequest(model="a/b", messages=[
        {"role": "system", "content": "secret system prompt"},
        {"role": "user", "content": [{"type": "text", "text": "abc"},
                                     {"type": "image_url", "image_url": {"url": "data:image/png;base64,xx"}}]}],
        tools=[{"type": "function", "function": {"name": "f"}}], response_format={"type": "json_object"})
    f = RequestFeatures.from_request(r).as_dict()
    assert f["n_messages"] == 2 and f["input_chars"] == len("secret system prompt") + 3
    assert f["has_images"] and f["has_tools"] and f["json_mode"] and f["has_system"]
    assert "secret" not in str(f)
    c = RequestFeatures.from_request(CompletionRequest(model="a/b", prompt=["ab", "cde"]))
    assert c.endpoint == "completions" and c.input_chars == 5


async def test_http_validation_errors_use_openai_envelope(make_app):
    async with make_app() as h:
        r = await h.client.post("/v1/chat/completions", headers=AUTH,
                                json={"model": "openai/gpt-4.1-mini", "messages": MSG, "frobnicate": 1, "zap": 2})
        assert r.status_code == 400
        err = r.json()["error"]
        assert err["code"] == "unsupported_parameter" and "frobnicate" in err["message"] and "zap" in err["message"]
        r = await h.client.post("/v1/chat/completions", headers={**AUTH, "content-type": "application/json"},
                                content=b"{not json")
        assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_json"
        r = await h.client.post("/v1/chat/completions", headers=AUTH,
                                json={"model": "openai/gpt-4.1-mini", "messages": MSG, "temperature": 9})
        assert r.status_code == 400 and r.json()["error"]["param"] == "temperature"
        r = await h.client.post("/v1/chat/completions", headers=AUTH,
                                json={"model": "does/not-exist", "messages": MSG})
        assert r.status_code == 404 and r.json()["error"]["code"] == "model_not_found"


def test_normalize_response_stamps_ids_and_model():
    resp = ProviderResponse(body={"id": "upstream", "model": "provider-model", "choices": []},
                            usage=Usage.from_openai({"prompt_tokens": 1, "completion_tokens": 2}))
    out = normalize_response(resp, request_id="abc", model_id="routy/m", endpoint="chat.completions")
    assert out["id"] == "chatcmpl-abc" and out["model"] == "routy/m" and out["object"] == "chat.completion"
    assert out["usage"] == {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}
    no_usage = normalize_response(ProviderResponse(body={"choices": [], "usage": {"junk": 1}}, usage=Usage()),
                                  request_id="x", model_id="m", endpoint="completions")
    assert "usage" not in no_usage and no_usage["object"] == "text_completion" and no_usage["id"] == "cmpl-x"


def test_normalize_chunk_and_usage_chunk():
    c = normalize_chunk({"id": "u", "model": "pm", "usage": {"x": 1}, "choices": [{"delta": {"content": "a"}}]},
                        request_id="r", model_id="m", endpoint="chat.completions", created=5)
    assert c == {"id": "chatcmpl-r", "model": "m", "object": "chat.completion.chunk", "created": 5,
                 "choices": [{"delta": {"content": "a"}}]}
    assert usage_chunk(Usage(), request_id="r", model_id="m", endpoint="chat.completions", created=5) is None
    u = usage_chunk(Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2, source="provider"),
                    request_id="r", model_id="m", endpoint="chat.completions", created=5)
    assert u["choices"] == [] and u["usage"]["total_tokens"] == 2


def test_usage_parsing_never_invents():
    assert Usage.from_openai(None).source == "unavailable"
    assert Usage.from_openai({}).source == "unavailable"
    u = Usage.from_openai({"prompt_tokens": 3, "completion_tokens": 4,
                           "completion_tokens_details": {"reasoning_tokens": 2},
                           "prompt_tokens_details": {"cached_tokens": 1}})
    assert (u.total_tokens, u.reasoning_tokens, u.cached_prompt_tokens, u.source) == (7, 2, 1, "provider")
