"""OpenAI-compatible chat/completions provider (ported and made async from Orco-ai's
``inference/openai_compatible.py``). Base class for OpenAI, NVIDIA NIM, Groq and custom endpoints.

Requests are forwarded with every OpenAI parameter intact (the upstream speaks the same API),
except that ``model`` is replaced by the provider model id and, when streaming, usage is requested
via ``stream_options.include_usage`` (configurable per provider: ``stream_usage``).
"""

from __future__ import annotations

import json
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


class OpenAICompatibleProvider(BaseLLMProvider):
    provider_type = "openai_compatible"
    supports_completions = True

    @property
    def requires_api_key(self) -> bool:
        # Custom endpoints (e.g. a self-hosted vLLM) may legitimately need no key.
        return self.config.api_key_env is not None

    def _headers(self, stream: bool) -> dict[str, str]:
        h = {"Content-Type": "application/json", "Accept": "text/event-stream" if stream else "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def _payload(self, req: ProviderRequest) -> dict[str, Any]:
        body = req.body
        payload = body.model_dump(exclude_none=True, exclude_unset=True, exclude={"routy"}, mode="json")
        for p in req.drop_params:
            payload.pop(p, None)
        payload["model"] = req.model.provider_model_id
        if body.stream:
            payload["stream"] = True
            if self.config.stream_usage:
                opts = dict(payload.get("stream_options") or {})
                opts["include_usage"] = True
                payload["stream_options"] = opts
        else:
            payload.pop("stream", None)
            payload.pop("stream_options", None)
        return payload

    # ------------------------------------------------------------------ chat
    async def generate(self, request: ProviderRequest) -> ProviderResponse:
        assert isinstance(request.body, ChatCompletionRequest)
        data = await self._post_json(f"{self.base_url}/chat/completions", self._payload(request),
                                     self._headers(False), request.timeout)
        return self._parse_full(data)

    def generate_stream(self, request: ProviderRequest) -> AsyncIterator[StreamEvent]:
        assert isinstance(request.body, ChatCompletionRequest)
        return self._stream(f"{self.base_url}/chat/completions", request)

    # ------------------------------------------------------- legacy completions
    async def complete(self, request: ProviderRequest) -> ProviderResponse:
        if not self.supports_completions:
            return await super().complete(request)
        assert isinstance(request.body, CompletionRequest)
        data = await self._post_json(f"{self.base_url}/completions", self._payload(request),
                                     self._headers(False), request.timeout)
        return self._parse_full(data)

    def complete_stream(self, request: ProviderRequest) -> AsyncIterator[StreamEvent]:
        if not self.supports_completions:
            return super().complete_stream(request)
        assert isinstance(request.body, CompletionRequest)
        return self._stream(f"{self.base_url}/completions", request)

    # ---------------------------------------------------------------- parsing
    def _parse_full(self, data: dict[str, Any]) -> ProviderResponse:
        choices = data.get("choices")
        if not isinstance(choices, list):
            raise ProviderError(ErrorKind.PROTOCOL, "response has no choices", provider=self.config.id)
        if data.get("error"):
            raise ProviderError(ErrorKind.UPSTREAM_SERVER, str(data["error"]), provider=self.config.id)
        usage = Usage.from_openai(data.get("usage"))
        finish = choices[0].get("finish_reason") if choices else None
        return ProviderResponse(body=data, usage=usage, finish_reason=finish, upstream_id=data.get("id"))

    async def _stream(self, url: str, request: ProviderRequest) -> AsyncIterator[StreamEvent]:
        payload = self._payload(request)
        try:
            async with self.client.stream("POST", url, json=payload, headers=self._headers(True),
                                          timeout=self._timeout(request.timeout)) as r:
                if r.status_code != 200:
                    body = (await r.aread()).decode("utf-8", "replace")
                    raise self._error_from_response(r.status_code, body, r.headers)
                async for _event, data in iter_sse_data(r):
                    if data.strip() == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(chunk, dict):
                        continue
                    if chunk.get("error"):
                        err = chunk["error"]
                        msg = err.get("message") if isinstance(err, dict) else str(err)
                        raise ProviderError(ErrorKind.UPSTREAM_SERVER, f"stream error: {msg}", provider=self.config.id)
                    usage = Usage.from_openai(chunk.pop("usage", None)) if chunk.get("usage") else None
                    choices = chunk.get("choices") or []
                    finish = next((c.get("finish_reason") for c in choices if c.get("finish_reason")), None)
                    if choices:
                        yield StreamEvent(chunk=chunk, usage=usage, finish_reason=finish)
                    elif usage is not None:
                        yield StreamEvent(usage=usage)
        except httpx.HTTPError as e:
            raise self._transport_error(e) from None

    async def health_check(self) -> ProviderHealth:
        return await self._probe(f"{self.base_url}/models", self._headers(False))
