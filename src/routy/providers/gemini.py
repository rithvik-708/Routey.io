"""Native Google Gemini provider (generateContent / streamGenerateContent SSE).

Ported from Orco-ai ``inference/gemini.py``. The native API is used (rather than Google's
OpenAI-compatible shim) because ``usageMetadata`` exposes ``thoughtsTokenCount`` separately;
completion_tokens = candidates + thoughts, matching OpenAI's convention that completion tokens
include reasoning tokens (and Orco-ai's length labels).

Phase 1 scope (anything else is rejected with an explicit 400, never silently dropped):
* text chat with system/developer instructions, multi-turn user/assistant history
* images as ``data:`` URLs (inlineData); remote image URLs are rejected
* temperature, top_p, max_tokens/max_completion_tokens, stop, n (non-streaming), seed,
  presence/frequency penalty, response_format json_object
* NOT supported yet: tools / tool messages, json_schema, logprobs, logit_bias, n>1 when streaming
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

_FINISH = {
    "STOP": "stop", "MAX_TOKENS": "length", "SAFETY": "content_filter", "RECITATION": "content_filter",
    "BLOCKLIST": "content_filter", "PROHIBITED_CONTENT": "content_filter", "SPII": "content_filter",
    "IMAGE_SAFETY": "content_filter",
}
_DATA_URL = re.compile(r"^data:(?P<mime>[\w.+/-]+);base64,(?P<data>.+)$", re.S)


class GeminiProvider(BaseLLMProvider):
    provider_type = "gemini"
    default_base_url = "https://generativelanguage.googleapis.com/v1beta"
    unsupported_chat_params = frozenset({
        "logit_bias", "logprobs", "top_logprobs", "tools", "tool_choice", "parallel_tool_calls",
        "functions", "function_call", "audio", "modalities", "prediction", "web_search_options",
        "reasoning_effort", "verbosity", "user", "metadata", "store", "service_tier",
    })

    def _headers(self) -> dict[str, str]:
        return {"Content-Type": "application/json", "x-goog-api-key": self.api_key or ""}

    def _extra_checks(self, body: ChatCompletionRequest | CompletionRequest) -> tuple[set[str], str | None]:
        bad: set[str] = set()
        reasons = []
        if isinstance(body, ChatCompletionRequest):
            if body.response_format and body.response_format.get("type") == "json_schema":
                bad.add("response_format")
                reasons.append("Gemini adapter supports response_format json_object only.")
            if body.stream and (body.n or 1) > 1:
                bad.add("n")
                reasons.append("n>1 is not supported when streaming from Gemini.")
            if any(m.role in ("tool", "function") or m.tool_calls for m in body.messages):
                bad.add("messages")
                reasons.append("Tool-call messages are not supported by the Gemini adapter in Phase 1.")
        return bad, " ".join(reasons) or None

    # ------------------------------------------------------------- translation
    def _payload(self, req: ProviderRequest) -> dict[str, Any]:
        body = req.body
        assert isinstance(body, ChatCompletionRequest)
        system_texts: list[str] = []
        contents: list[dict[str, Any]] = []
        for i, m in enumerate(body.messages):
            if m.role in ("system", "developer"):
                system_texts.extend(m.text_parts())
                continue
            role = "model" if m.role == "assistant" else "user"
            parts = self._parts(m.content, i)
            if not parts:
                continue
            if contents and contents[-1]["role"] == role:
                contents[-1]["parts"].extend(parts)
            else:
                contents.append({"role": role, "parts": parts})
        if not contents:
            raise ProviderError(ErrorKind.INVALID_REQUEST, "at least one user message is required",
                                provider=self.config.id,
                                client_message="Gemini requires at least one non-system message.")
        payload: dict[str, Any] = {"contents": contents}
        if system_texts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_texts)}]}
        gc: dict[str, Any] = {}
        drop = req.drop_params
        if body.temperature is not None and "temperature" not in drop:
            gc["temperature"] = body.temperature
        if body.top_p is not None and "top_p" not in drop:
            gc["topP"] = body.top_p
        if body.output_token_limit is not None:
            gc["maxOutputTokens"] = body.output_token_limit
        if body.stop is not None:
            gc["stopSequences"] = [body.stop] if isinstance(body.stop, str) else body.stop
        if body.n is not None and "n" not in drop:
            gc["candidateCount"] = body.n
        if body.seed is not None:
            gc["seed"] = body.seed
        if body.presence_penalty is not None:
            gc["presencePenalty"] = body.presence_penalty
        if body.frequency_penalty is not None:
            gc["frequencyPenalty"] = body.frequency_penalty
        if body.response_format and body.response_format.get("type") == "json_object":
            gc["responseMimeType"] = "application/json"
        if gc:
            payload["generationConfig"] = gc
        return payload

    def _parts(self, content: str | list[dict[str, Any]] | None, idx: int) -> list[dict[str, Any]]:
        if content is None:
            return []
        if isinstance(content, str):
            return [{"text": content}] if content else []
        parts: list[dict[str, Any]] = []
        for p in content:
            t = p.get("type")
            if t == "text":
                parts.append({"text": p.get("text", "")})
            elif t == "image_url":
                url = (p.get("image_url") or {}).get("url", "")
                m = _DATA_URL.match(url)
                if not m:
                    raise ProviderError(ErrorKind.UNSUPPORTED, "remote image URL", provider=self.config.id,
                                        client_message=f"messages[{idx}]: the Gemini adapter accepts images only "
                                                       "as base64 data: URLs.")
                parts.append({"inlineData": {"mimeType": m["mime"], "data": m["data"]}})
            else:
                raise ProviderError(ErrorKind.UNSUPPORTED, f"content part {t}", provider=self.config.id,
                                    client_message=f"messages[{idx}]: content part type '{t}' is not supported "
                                                   "by the Gemini adapter.")
        return parts

    @staticmethod
    def _usage(meta: dict[str, Any] | None) -> Usage:
        if not meta:
            return Usage.unavailable()
        prompt = meta.get("promptTokenCount")
        cand = meta.get("candidatesTokenCount")
        thoughts = meta.get("thoughtsTokenCount")
        if prompt is None and cand is None:
            return Usage.unavailable()
        completion = None if cand is None and thoughts is None else int(cand or 0) + int(thoughts or 0)
        total = meta.get("totalTokenCount")
        if total is None and prompt is not None and completion is not None:
            total = prompt + completion
        return Usage(prompt_tokens=prompt, completion_tokens=completion, total_tokens=total,
                     reasoning_tokens=thoughts, cached_prompt_tokens=meta.get("cachedContentTokenCount"),
                     source="provider", raw=meta)

    def _blocked(self, data: dict[str, Any]) -> None:
        fb = data.get("promptFeedback") or {}
        if fb.get("blockReason") and not data.get("candidates"):
            raise ProviderError(ErrorKind.CONTENT_FILTER, f"prompt blocked: {fb['blockReason']}",
                                provider=self.config.id)

    # -------------------------------------------------------------- operations
    async def generate(self, request: ProviderRequest) -> ProviderResponse:
        url = f"{self.base_url}/models/{request.model.provider_model_id}:generateContent"
        data = await self._post_json(url, self._payload(request), self._headers(), request.timeout)
        self._blocked(data)
        choices = []
        for i, cand in enumerate(data.get("candidates") or []):
            parts = (cand.get("content") or {}).get("parts") or []
            text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
            fr = cand.get("finishReason")
            choices.append({"index": cand.get("index", i), "message": {"role": "assistant", "content": text},
                            "finish_reason": _FINISH.get(fr, "stop") if fr else None, "logprobs": None})
        if not choices:
            raise ProviderError(ErrorKind.PROTOCOL, "response has no candidates", provider=self.config.id)
        usage = self._usage(data.get("usageMetadata"))
        body = {"object": "chat.completion", "choices": choices}
        return ProviderResponse(body=body, usage=usage, finish_reason=choices[0]["finish_reason"],
                                upstream_id=data.get("responseId"))

    async def generate_stream(self, request: ProviderRequest) -> AsyncIterator[StreamEvent]:
        url = f"{self.base_url}/models/{request.model.provider_model_id}:streamGenerateContent?alt=sse"
        payload = self._payload(request)
        usage: Usage | None = None
        started: set[int] = set()
        try:
            async with self.client.stream("POST", url, json=payload, headers=self._headers(),
                                          timeout=self._timeout(request.timeout)) as r:
                if r.status_code != 200:
                    body = (await r.aread()).decode("utf-8", "replace")
                    raise self._error_from_response(r.status_code, body, r.headers)
                async for _event, data in iter_sse_data(r):
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(chunk, dict):
                        continue
                    if chunk.get("error"):
                        raise ProviderError(ErrorKind.UPSTREAM_SERVER, f"stream error: {chunk['error']}",
                                            provider=self.config.id)
                    self._blocked(chunk)
                    if chunk.get("usageMetadata"):
                        usage = self._usage(chunk["usageMetadata"])
                    for i, cand in enumerate(chunk.get("candidates") or []):
                        idx = cand.get("index", i)
                        parts = (cand.get("content") or {}).get("parts") or []
                        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
                        fr = cand.get("finishReason")
                        finish = _FINISH.get(fr, "stop") if fr else None
                        if not text and finish is None:
                            continue
                        delta: dict[str, Any] = {}
                        if idx not in started:
                            delta["role"] = "assistant"
                            started.add(idx)
                        if text:
                            delta["content"] = text
                        yield StreamEvent(chunk={"object": "chat.completion.chunk", "choices": [
                            {"index": idx, "delta": delta, "finish_reason": finish}]}, finish_reason=finish)
        except httpx.HTTPError as e:
            raise self._transport_error(e) from None
        if usage is not None:
            yield StreamEvent(usage=usage)

    async def health_check(self) -> ProviderHealth:
        return await self._probe(f"{self.base_url}/models?pageSize=1", self._headers())
