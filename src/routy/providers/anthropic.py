"""Anthropic Messages API provider (raw HTTP, POST /v1/messages).

Translation from OpenAI chat completions:
* ``system``/``developer`` messages -> top-level ``system`` (joined in order)
* ``assistant.tool_calls`` -> ``tool_use`` blocks; ``tool`` messages -> ``tool_result`` blocks in a
  user turn (consecutive tool results are merged into ONE user message, as the API expects for
  parallel tool use); consecutive same-role messages are merged
* images: ``data:`` URLs -> base64 source, http(s) URLs -> url source
* ``tools``/``tool_choice``/``parallel_tool_calls`` -> ``tools``/``tool_choice``/``disable_parallel_tool_use``
* ``stop`` -> ``stop_sequences``; ``user`` -> ``metadata.user_id``
* ``max_tokens`` is required by Anthropic: taken from max_completion_tokens / max_tokens, else the
  model's configured ``metadata.max_output_tokens``, else provider option ``default_max_tokens``.

API version: ``anthropic_version`` provider option, default ``2026-10-21``. On that version the
API rejects ``temperature``/``top_p``/``top_k`` on every model, so those parameters are reported as
unsupported (rejected, or dropped if the provider is configured with ``unsupported_params: drop``).
Set ``anthropic_version: "2023-06-01"`` to forward temperature/top_p (temperature must be <= 1).
"""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator
from typing import Any

import httpx

from ..core.exceptions import ErrorKind, ProviderError
from ..core.request_validator import ChatCompletionRequest, CompletionRequest
from .base import (
    BaseLLMProvider,
    ProviderHealth,
    ProviderRequest,
    ProviderResponse,
    StreamEvent,
    Usage,
    iter_sse_data,
)

DEFAULT_VERSION = "2026-10-21"
SAMPLING_REMOVED_FROM = "2026-10-21"
_STOP = {"end_turn": "stop", "stop_sequence": "stop", "pause_turn": "stop", "max_tokens": "length",
         "tool_use": "tool_calls", "refusal": "content_filter", "model_context_window_exceeded": "length"}
_ERROR_KIND = {"invalid_request_error": ErrorKind.INVALID_REQUEST, "authentication_error": ErrorKind.AUTHENTICATION,
               "permission_error": ErrorKind.PERMISSION, "billing_error": ErrorKind.PERMISSION,
               "not_found_error": ErrorKind.NOT_FOUND, "request_too_large": ErrorKind.INVALID_REQUEST,
               "rate_limit_error": ErrorKind.RATE_LIMIT, "api_error": ErrorKind.UPSTREAM_SERVER,
               "timeout_error": ErrorKind.TIMEOUT, "overloaded_error": ErrorKind.UPSTREAM_SERVER}
_DATA_URL = re.compile(r"^data:(?P<mime>[\w.+/-]+);base64,(?P<data>.+)$", re.S)


class AnthropicProvider(BaseLLMProvider):
    provider_type = "anthropic"
    default_base_url = "https://api.anthropic.com"
    unsupported_chat_params = frozenset({
        "presence_penalty", "frequency_penalty", "logit_bias", "logprobs", "top_logprobs", "seed",
        "response_format", "functions", "function_call", "audio", "modalities", "prediction",
        "web_search_options", "reasoning_effort", "verbosity", "metadata", "store", "service_tier",
    })

    @property
    def version(self) -> str:
        return str(self.config.options.get("anthropic_version", DEFAULT_VERSION))

    @property
    def sampling_removed(self) -> bool:
        return self.version >= SAMPLING_REMOVED_FROM

    def _headers(self) -> dict[str, str]:
        return {"Content-Type": "application/json", "x-api-key": self.api_key or "",
                "anthropic-version": self.version}

    def _extra_checks(self, body: ChatCompletionRequest | CompletionRequest) -> tuple[set[str], str | None]:
        bad: set[str] = set()
        reasons = []
        used = body.used_params()
        if self.sampling_removed:
            s = used & {"temperature", "top_p"}
            if s:
                bad |= s
                reasons.append(f"Anthropic API version {self.version} does not accept sampling parameters.")
        elif isinstance(body, ChatCompletionRequest) and body.temperature is not None and body.temperature > 1:
            bad.add("temperature")
            reasons.append("Anthropic accepts temperature in [0, 1].")
        if isinstance(body, ChatCompletionRequest) and body.n not in (None, 1):
            bad.add("n")
        return bad, " ".join(reasons) or None

    # ------------------------------------------------------------- translation
    def _max_tokens(self, req: ProviderRequest) -> int:
        body = req.body
        limit = body.output_token_limit
        if limit:
            return limit
        if req.model.metadata.max_output_tokens:
            return req.model.metadata.max_output_tokens
        return int(self.config.options.get("default_max_tokens", 4096))

    def _payload(self, req: ProviderRequest) -> dict[str, Any]:
        body = req.body
        assert isinstance(body, ChatCompletionRequest)
        system: list[str] = []
        messages: list[dict[str, Any]] = []

        def push(role: str, blocks: list[dict[str, Any]]) -> None:
            if not blocks:
                return
            if messages and messages[-1]["role"] == role:
                messages[-1]["content"].extend(blocks)
            else:
                messages.append({"role": role, "content": blocks})

        for i, m in enumerate(body.messages):
            if m.role in ("system", "developer"):
                system.extend(t for t in m.text_parts() if t)
            elif m.role == "user":
                push("user", self._blocks(m.content, i))
            elif m.role == "assistant":
                blocks = self._blocks(m.content, i)
                for tc in m.tool_calls or []:
                    try:
                        args = json.loads(tc.function.arguments or "{}")
                    except json.JSONDecodeError:
                        raise ProviderError(ErrorKind.INVALID_REQUEST, "bad tool arguments", provider=self.config.id,
                                            client_message=f"messages[{i}].tool_calls: arguments must be valid JSON.") from None
                    blocks.append({"type": "tool_use", "id": tc.id, "name": tc.function.name, "input": args})
                push("assistant", blocks)
            elif m.role == "tool":
                content = "\n".join(m.text_parts()) if isinstance(m.content, list) else (m.content or "")
                push("user", [{"type": "tool_result", "tool_use_id": m.tool_call_id, "content": content}])
            else:  # legacy "function" role
                raise ProviderError(ErrorKind.UNSUPPORTED, "function role", provider=self.config.id,
                                    client_message="The legacy 'function' role is not supported by the Anthropic adapter; use tools.")

        payload: dict[str, Any] = {"model": req.model.provider_model_id, "max_tokens": self._max_tokens(req),
                                   "messages": messages}
        if system:
            payload["system"] = "\n\n".join(system)
        drop = req.drop_params
        if not self.sampling_removed:
            if body.temperature is not None and "temperature" not in drop:
                payload["temperature"] = body.temperature
            if body.top_p is not None and "top_p" not in drop:
                payload["top_p"] = body.top_p
        if body.stop is not None:
            payload["stop_sequences"] = [body.stop] if isinstance(body.stop, str) else body.stop
        if body.user:
            payload["metadata"] = {"user_id": body.user}
        if body.tools:
            tools = []
            for t in body.tools:
                tool: dict[str, Any] = {"name": t.function.name,
                                        "input_schema": t.function.parameters or {"type": "object", "properties": {}}}
                if t.function.description:
                    tool["description"] = t.function.description
                if t.function.strict:
                    tool["strict"] = True
                tools.append(tool)
            payload["tools"] = tools
            choice = self._tool_choice(body)
            if choice:
                payload["tool_choice"] = choice
        if body.stream:
            payload["stream"] = True
        return payload

    @staticmethod
    def _tool_choice(body: ChatCompletionRequest) -> dict[str, Any] | None:
        tc = body.tool_choice
        choice: dict[str, Any] | None
        if tc is None:
            choice = None
        elif tc == "auto":
            choice = {"type": "auto"}
        elif tc == "none":
            choice = {"type": "none"}
        elif tc == "required":
            choice = {"type": "any"}
        else:
            assert isinstance(tc, dict)
            choice = {"type": "tool", "name": tc["function"]["name"]}
        if body.parallel_tool_calls is False:
            choice = choice or {"type": "auto"}
            if choice["type"] != "none":
                choice["disable_parallel_tool_use"] = True
        return choice

    def _blocks(self, content: str | list[dict[str, Any]] | None, idx: int) -> list[dict[str, Any]]:
        if content is None:
            return []
        if isinstance(content, str):
            return [{"type": "text", "text": content}] if content else []
        blocks: list[dict[str, Any]] = []
        for p in content:
            t = p.get("type")
            if t == "text":
                if p.get("text"):
                    blocks.append({"type": "text", "text": p["text"]})
            elif t == "image_url":
                url = (p.get("image_url") or {}).get("url", "")
                m = _DATA_URL.match(url)
                if m:
                    blocks.append({"type": "image", "source": {"type": "base64", "media_type": m["mime"],
                                                               "data": m["data"]}})
                elif url.startswith(("https://", "http://")):
                    blocks.append({"type": "image", "source": {"type": "url", "url": url}})
                else:
                    raise ProviderError(ErrorKind.INVALID_REQUEST, "bad image url", provider=self.config.id,
                                        client_message=f"messages[{idx}]: image_url must be a data: or http(s) URL.")
            else:
                raise ProviderError(ErrorKind.UNSUPPORTED, f"content part {t}", provider=self.config.id,
                                    client_message=f"messages[{idx}]: content part type '{t}' is not supported "
                                                   "by the Anthropic adapter.")
        return blocks

    @staticmethod
    def _usage(u: dict[str, Any] | None) -> Usage:
        if not u or (u.get("input_tokens") is None and u.get("output_tokens") is None):
            return Usage.unavailable()
        cache_create = u.get("cache_creation_input_tokens") or 0
        cache_read = u.get("cache_read_input_tokens") or 0
        inp = u.get("input_tokens")
        prompt = None if inp is None else int(inp) + int(cache_create) + int(cache_read)
        out = u.get("output_tokens")
        total = prompt + out if prompt is not None and out is not None else None
        return Usage(prompt_tokens=prompt, completion_tokens=out, total_tokens=total,
                     cached_prompt_tokens=cache_read or None, source="provider", raw=u)

    def _error_event(self, err: dict[str, Any]) -> ProviderError:
        kind = _ERROR_KIND.get(str(err.get("type")), ErrorKind.UPSTREAM_SERVER)
        return ProviderError(kind, f"stream error: {err.get('message', '')}", provider=self.config.id)

    # -------------------------------------------------------------- operations
    async def generate(self, request: ProviderRequest) -> ProviderResponse:
        data = await self._post_json(f"{self.base_url}/v1/messages", self._payload(request), self._headers(),
                                     request.timeout)
        if data.get("type") == "error":
            raise self._error_event(data.get("error") or {})
        text_parts: list[str] = []
        tool_calls = []
        for block in data.get("content") or []:
            if block.get("type") == "text":
                text_parts.append(block.get("text", ""))
            elif block.get("type") == "tool_use":
                tool_calls.append({"id": block.get("id"), "type": "function",
                                   "function": {"name": block.get("name"),
                                                "arguments": json.dumps(block.get("input") or {})}})
        finish = _STOP.get(str(data.get("stop_reason")), "stop") if data.get("stop_reason") else None
        message: dict[str, Any] = {"role": "assistant", "content": "".join(text_parts) if text_parts or not tool_calls else None}
        if tool_calls:
            message["tool_calls"] = tool_calls
        body = {"object": "chat.completion",
                "choices": [{"index": 0, "message": message, "finish_reason": finish, "logprobs": None}]}
        return ProviderResponse(body=body, usage=self._usage(data.get("usage")), finish_reason=finish,
                                upstream_id=data.get("id"))

    async def generate_stream(self, request: ProviderRequest) -> AsyncIterator[StreamEvent]:
        payload = self._payload(request)
        prompt_usage: dict[str, Any] = {}
        output_tokens: int | None = None
        tool_index: dict[int, int] = {}   # anthropic content block index -> openai tool_calls index
        try:
            async with self.client.stream("POST", f"{self.base_url}/v1/messages", json=payload,
                                          headers=self._headers(), timeout=self._timeout(request.timeout)) as r:
                if r.status_code != 200:
                    body = (await r.aread()).decode("utf-8", "replace")
                    raise self._error_from_response(r.status_code, body, r.headers)
                async for event, data in iter_sse_data(r):
                    try:
                        ev = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    etype = ev.get("type") or event
                    if etype == "message_start":
                        msg = ev.get("message") or {}
                        prompt_usage = dict(msg.get("usage") or {})
                        output_tokens = prompt_usage.get("output_tokens")
                        yield StreamEvent(chunk=_chunk({"role": "assistant", "content": ""}))
                    elif etype == "content_block_start":
                        block = ev.get("content_block") or {}
                        if block.get("type") == "tool_use":
                            oi = tool_index[ev.get("index", 0)] = len(tool_index)
                            yield StreamEvent(chunk=_chunk({"tool_calls": [{
                                "index": oi, "id": block.get("id"), "type": "function",
                                "function": {"name": block.get("name"), "arguments": ""}}]}))
                        elif block.get("type") == "text" and block.get("text"):
                            yield StreamEvent(chunk=_chunk({"content": block["text"]}))
                    elif etype == "content_block_delta":
                        delta = ev.get("delta") or {}
                        if delta.get("type") == "text_delta" and delta.get("text"):
                            yield StreamEvent(chunk=_chunk({"content": delta["text"]}))
                        elif delta.get("type") == "input_json_delta":
                            ti = tool_index.get(ev.get("index", 0))
                            if ti is not None and delta.get("partial_json"):
                                yield StreamEvent(chunk=_chunk({"tool_calls": [{
                                    "index": ti, "function": {"arguments": delta["partial_json"]}}]}))
                        # thinking_delta / signature_delta are intentionally not surfaced
                    elif etype == "message_delta":
                        u = ev.get("usage") or {}
                        if u.get("output_tokens") is not None:
                            output_tokens = u["output_tokens"]
                        for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"):
                            if u.get(k) is not None:
                                prompt_usage[k] = u[k]
                        sr = (ev.get("delta") or {}).get("stop_reason")
                        if sr:
                            finish = _STOP.get(sr, "stop")
                            yield StreamEvent(chunk=_chunk({}, finish), finish_reason=finish)
                    elif etype == "error":
                        raise self._error_event(ev.get("error") or {})
                    elif etype == "message_stop":
                        break
        except httpx.HTTPError as e:
            raise self._transport_error(e) from None
        usage = self._usage({**prompt_usage, "output_tokens": output_tokens})
        if usage.source == "provider":
            yield StreamEvent(usage=usage)

    async def health_check(self) -> ProviderHealth:
        return await self._probe(f"{self.base_url}/v1/models?limit=1", self._headers())


def _chunk(delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
    return {"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
