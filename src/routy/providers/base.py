"""Provider abstraction: every LLM integration implements ``BaseLLMProvider``.

Contract
--------
* Providers perform exactly ONE upstream attempt per call. Retries, fallback and deadlines live in
  ``resilience`` so that per-attempt latency is measured cleanly (same design as Orco-ai's
  adapters).
* Requests arrive as validated OpenAI-shaped objects; providers translate them to their native
  wire format and translate responses back to OpenAI ``chat.completion`` / ``chat.completion.chunk``
  shapes. Gateway-level stamping (``id``, ``model``, ``created``) is done by the response
  normaliser, not here.
* Failures are raised as ``ProviderError`` with a classified ``ErrorKind``.
* Usage is reported only when the provider reports it (``Usage.source == "provider"``); providers
  never estimate or invent token counts.
"""

from __future__ import annotations

import json
import logging
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx

from ..core.exceptions import ErrorKind, ProviderError, classify_http, parse_retry_after, redact
from ..core.request_validator import ChatCompletionRequest, CompletionRequest
from ..registry.schemas import ModelConfig, ProviderConfig

log = logging.getLogger(__name__)

# Parameters that change nothing about the generated output. Providers that cannot forward them
# drop them and report them in the ``x-routy-ignored-params`` response header.
NO_OP_PARAMS = frozenset({"user", "metadata", "store", "service_tier"})


@dataclass
class Usage:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None     # includes reasoning/thinking tokens when reported
    total_tokens: int | None = None
    reasoning_tokens: int | None = None
    cached_prompt_tokens: int | None = None
    source: Literal["provider", "unavailable"] = "unavailable"
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def unavailable(cls) -> Usage:
        return cls()

    @classmethod
    def from_openai(cls, usage: dict[str, Any] | None) -> Usage:
        """Parse an OpenAI-style usage object (ported from Orco-ai ``_apply_usage``).

        OpenAI convention: completion_tokens already includes reasoning tokens."""
        if not usage:
            return cls.unavailable()
        pt, ct = usage.get("prompt_tokens"), usage.get("completion_tokens")
        tt = usage.get("total_tokens")
        if tt is None and pt is not None and ct is not None:
            tt = pt + ct
        details = usage.get("completion_tokens_details") or {}
        pdetails = usage.get("prompt_tokens_details") or {}
        return cls(prompt_tokens=pt, completion_tokens=ct, total_tokens=tt,
                   reasoning_tokens=details.get("reasoning_tokens"),
                   cached_prompt_tokens=pdetails.get("cached_tokens"),
                   source="provider" if (pt is not None or ct is not None) else "unavailable", raw=usage)

    def to_openai(self) -> dict[str, Any] | None:
        if self.source != "provider":
            return None
        out: dict[str, Any] = {"prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens,
                               "total_tokens": self.total_tokens}
        if self.reasoning_tokens is not None:
            out["completion_tokens_details"] = {"reasoning_tokens": self.reasoning_tokens}
        if self.cached_prompt_tokens is not None:
            out["prompt_tokens_details"] = {"cached_tokens": self.cached_prompt_tokens}
        return out


@dataclass
class ProviderRequest:
    """One attempt's input: the validated client request, the resolved model and the budget."""

    body: ChatCompletionRequest | CompletionRequest
    model: ModelConfig
    request_id: str
    timeout: float
    drop_params: frozenset[str] = frozenset()   # params this provider must not forward


@dataclass
class ProviderResponse:
    body: dict[str, Any]                 # OpenAI-shaped (chat.completion or text_completion)
    usage: Usage
    finish_reason: str | None = None
    upstream_id: str | None = None


@dataclass
class StreamEvent:
    """A normalised streaming event. ``chunk`` is an OpenAI chunk *without* id/model stamping;
    ``usage`` carries provider-reported usage (emitted by the normaliser only if requested)."""

    chunk: dict[str, Any] | None = None
    usage: Usage | None = None
    finish_reason: str | None = None


@dataclass
class ParamCheck:
    rejected: set[str] = field(default_factory=set)
    dropped: set[str] = field(default_factory=set)
    reason: str | None = None


@dataclass
class ProviderHealth:
    provider: str
    ok: bool
    latency_ms: float | None = None
    detail: str | None = None


class BaseLLMProvider(ABC):
    """Interface every provider integration implements."""

    provider_type: str = "base"
    default_base_url: str | None = None
    supports_completions: bool = False
    # Params this provider can never honour (rejected or dropped per config.unsupported_params).
    unsupported_chat_params: frozenset[str] = frozenset()

    def __init__(self, config: ProviderConfig, api_key: str | None, client: httpx.AsyncClient):
        self.config = config
        self.api_key = api_key
        self.client = client
        self.base_url = (config.base_url or self.default_base_url or "").rstrip("/")

    # ------------------------------------------------------------------ identity
    def get_provider_name(self) -> str:
        return self.config.id

    @property
    def requires_api_key(self) -> bool:
        return True

    @property
    def is_configured(self) -> bool:
        return bool(self.base_url) and (bool(self.api_key) or not self.requires_api_key)

    @property
    def uses_default_endpoint(self) -> bool:
        return self.default_base_url is not None and self.base_url == self.default_base_url.rstrip("/")

    # --------------------------------------------------------------- operations
    @abstractmethod
    async def generate(self, request: ProviderRequest) -> ProviderResponse:
        """Non-streaming chat completion."""

    @abstractmethod
    def generate_stream(self, request: ProviderRequest) -> AsyncIterator[StreamEvent]:
        """Streaming chat completion (async generator). Must close the upstream connection when
        the generator is closed, including on client disconnect."""

    async def complete(self, request: ProviderRequest) -> ProviderResponse:
        raise ProviderError(ErrorKind.UNSUPPORTED, f"{self.provider_type} does not support legacy completions",
                            provider=self.config.id)

    def complete_stream(self, request: ProviderRequest) -> AsyncIterator[StreamEvent]:
        raise ProviderError(ErrorKind.UNSUPPORTED, f"{self.provider_type} does not support legacy completions",
                            provider=self.config.id)

    @abstractmethod
    async def health_check(self) -> ProviderHealth:
        """Cheap credential/connectivity probe (lists models; never generates)."""

    # ------------------------------------------------------------- validation
    def check_params(self, body: ChatCompletionRequest | CompletionRequest) -> ParamCheck:
        """Which explicitly-set params cannot be honoured. Subclasses extend ``_extra_checks``."""
        used = body.used_params()
        check = ParamCheck()
        hard = (used & self.unsupported_chat_params) - NO_OP_PARAMS
        noop = used & self.unsupported_chat_params & NO_OP_PARAMS
        check.dropped |= noop
        extra_rejected, reason = self._extra_checks(body)
        hard |= extra_rejected
        if hard:
            if self.config.unsupported_params == "drop":
                check.dropped |= hard
            else:
                check.rejected |= hard
        check.reason = reason
        return check

    def _extra_checks(self, body: ChatCompletionRequest | CompletionRequest) -> tuple[set[str], str | None]:
        return set(), None

    # ----------------------------------------------------------------- helpers
    def _timeout(self, seconds: float) -> httpx.Timeout:
        return httpx.Timeout(seconds, connect=min(10.0, seconds))

    def _error_from_response(self, status: int, body: str, headers: httpx.Headers | None) -> ProviderError:
        kind = classify_http(status)
        message = _extract_error_message(body) or body
        log.warning("upstream error", extra={"provider": self.config.id, "upstream_status": status,
                                              "error_kind": kind.value, "detail": redact(message, 300)})
        return ProviderError(kind, message, provider=self.config.id, upstream_status=status,
                             retry_after=parse_retry_after(headers) or _google_retry_delay(body))

    def _transport_error(self, e: Exception) -> ProviderError:
        if isinstance(e, httpx.TimeoutException):
            kind = ErrorKind.TIMEOUT
        elif isinstance(e, httpx.TransportError):
            kind = ErrorKind.NETWORK
        else:
            kind = ErrorKind.PROTOCOL
        return ProviderError(kind, f"{type(e).__name__}: {e}", provider=self.config.id)

    async def _post_json(self, url: str, payload: dict[str, Any], headers: dict[str, str],
                         timeout: float) -> dict[str, Any]:
        try:
            r = await self.client.post(url, json=payload, headers=headers, timeout=self._timeout(timeout))
        except httpx.HTTPError as e:
            raise self._transport_error(e) from None
        if r.status_code != 200:
            raise self._error_from_response(r.status_code, r.text, r.headers)
        try:
            data = r.json()
        except ValueError:
            raise ProviderError(ErrorKind.PROTOCOL, "upstream returned non-JSON body", provider=self.config.id) from None
        if not isinstance(data, dict):
            raise ProviderError(ErrorKind.PROTOCOL, "upstream returned non-object JSON", provider=self.config.id)
        return data

    async def _probe(self, url: str, headers: dict[str, str]) -> ProviderHealth:
        t0 = time.perf_counter()
        try:
            r = await self.client.get(url, headers=headers, timeout=self._timeout(10.0))
        except httpx.HTTPError as e:
            return ProviderHealth(self.config.id, False, detail=f"{type(e).__name__}")
        ms = (time.perf_counter() - t0) * 1000
        if r.status_code == 200:
            return ProviderHealth(self.config.id, True, latency_ms=round(ms, 1))
        return ProviderHealth(self.config.id, False, latency_ms=round(ms, 1),
                              detail=f"HTTP {r.status_code} ({classify_http(r.status_code).value})")


async def iter_sse_data(response: httpx.Response) -> AsyncIterator[tuple[str | None, str]]:
    """Yield (event, data) pairs from a text/event-stream response.

    Handles multi-line ``data:`` fields, comments and ``event:`` names per the SSE spec."""
    event: str | None = None
    data_lines: list[str] = []
    async for line in response.aiter_lines():
        if line == "":
            if data_lines:
                yield event, "\n".join(data_lines)
            event, data_lines = None, []
            continue
        if line.startswith(":"):
            continue
        name, _, value = line.partition(":")
        if value.startswith(" "):
            value = value[1:]
        if name == "data":
            data_lines.append(value)
        elif name == "event":
            event = value
    if data_lines:
        yield event, "\n".join(data_lines)


def _extract_error_message(body: str) -> str | None:
    try:
        data = json.loads(body)
    except (ValueError, TypeError):
        return None
    if isinstance(data, list) and data:
        data = data[0]
    if not isinstance(data, dict):
        return None
    err = data.get("error")
    if isinstance(err, dict):
        return str(err.get("message") or err.get("type") or err)
    if isinstance(err, str):
        return err
    return str(data.get("message")) if data.get("message") else None


def _google_retry_delay(body: str) -> float | None:
    """Gemini reports retry delays in google.rpc.RetryInfo ("retryDelay": "34s")."""
    try:
        data = json.loads(body)
    except (ValueError, TypeError):
        return None
    if isinstance(data, list) and data:
        data = data[0]
    err = data.get("error") if isinstance(data, dict) else None
    for d in (err or {}).get("details", []) if isinstance(err, dict) else []:
        if isinstance(d, dict) and str(d.get("@type", "")).endswith("RetryInfo"):
            delay = str(d.get("retryDelay", "")).rstrip("s")
            try:
                return max(0.0, float(delay))
            except ValueError:
                return None
    return None
