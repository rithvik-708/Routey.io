"""Request execution with retries, fallback and a shared deadline.

For each candidate in the routing decision (primary first):
  1. check the provider can honour the request's parameters (primary: 400 if not; fallback: skip),
  2. for custom endpoints, re-validate DNS against the SSRF policy,
  3. attempt; on a retryable failure retry with backoff (bounded by the retry budget, the per-model
     retry limit, the total-attempt cap and the request deadline),
  4. on a fallback-eligible failure move to the next candidate; otherwise stop.
Every attempt is recorded in an execution trace.

Streaming: an attempt "commits" once the first upstream event has been received. Failures before
that point are retried / fall back exactly like non-streaming requests and can still produce a
proper HTTP error status. After commit, the stream belongs to the client and errors are reported
inside the stream (fallback is impossible once tokens have been sent).
"""

from __future__ import annotations

import asyncio
import logging
import random
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from ..core.exceptions import (
    DeadlineExceeded,
    ErrorKind,
    GatewayError,
    ProviderError,
    UnsupportedParameterError,
)
from ..core.request_validator import AnyRequest, CompletionRequest
from ..core.security import EndpointNotAllowed, check_endpoint_resolves_safely
from ..providers.base import BaseLLMProvider, ProviderRequest, ProviderResponse, StreamEvent
from ..providers.registry import ProviderRegistry, ProviderSource
from ..registry.schemas import ModelConfig
from ..routing.base import RoutingDecision
from .retry import RetryBudget, RetryPolicy
from .timeout import Deadline

log = logging.getLogger(__name__)

EndpointChecker = Callable[[BaseLLMProvider, bool], Awaitable[None]]


@dataclass
class Attempt:
    model_id: str
    provider: str
    attempt: int                       # 1-based, per model
    status: Literal["success", "error", "skipped"]
    error_kind: str | None = None
    upstream_status: int | None = None
    latency_ms: float | None = None
    detail: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if v is not None}


@dataclass
class ExecutionTrace:
    attempts: list[Attempt] = field(default_factory=list)
    model: ModelConfig | None = None
    provider: str | None = None
    ignored_params: set[str] = field(default_factory=set)
    upstream_latency_ms: float | None = None
    last_error: ProviderError | None = None

    @property
    def retry_count(self) -> int:
        return sum(1 for a in self.attempts if a.status != "skipped" and a.attempt > 1)

    @property
    def models_tried(self) -> list[str]:
        out: list[str] = []
        for a in self.attempts:
            if a.status != "skipped" and a.model_id not in out:
                out.append(a.model_id)
        return out

    @property
    def fallback_used(self) -> bool:
        """True when a model other than the primary served (or last handled) the request.
        The primary is always the first attempt: it is never skipped (that raises instead)."""
        if not self.attempts:
            return False
        final = self.model.id if self.model is not None else self.attempts[-1].model_id
        return final != self.attempts[0].model_id


@dataclass
class StreamHandle:
    first: StreamEvent | None
    rest: AsyncIterator[StreamEvent]
    first_event_at: float

    async def aclose(self) -> None:
        aclose = getattr(self.rest, "aclose", None)
        if aclose is not None:
            try:
                await aclose()
            except Exception:  # pragma: no cover - best effort cleanup
                log.debug("error closing upstream stream", exc_info=True)


class Executor:
    def __init__(self, providers: ProviderRegistry, policy: RetryPolicy, budget: RetryBudget,
                 *, default_timeout: float, sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
                 rng: Callable[[], float] = random.random, clock: Callable[[], float] = time.perf_counter,
                 endpoint_checker: EndpointChecker | None = None, metrics: Any | None = None):
        self.providers = providers
        self.policy = policy
        self.budget = budget
        self.default_timeout = default_timeout
        self._sleep = sleep
        self._rng = rng
        self._clock = clock
        self._check_endpoint = endpoint_checker or self._default_endpoint_check
        self.metrics = metrics

    async def _default_endpoint_check(self, provider: BaseLLMProvider, allow_private: bool) -> None:
        await check_endpoint_resolves_safely(provider.base_url, allow_private=allow_private)

    # ------------------------------------------------------------------ public
    async def execute(self, body: AnyRequest, decision: RoutingDecision, request_id: str,
                      deadline: Deadline, trace: ExecutionTrace,
                      providers: ProviderSource | None = None) -> ProviderResponse:
        async def call(provider: BaseLLMProvider, req: ProviderRequest) -> ProviderResponse:
            if isinstance(body, CompletionRequest):
                return await provider.complete(req)
            return await provider.generate(req)

        return await self._run(body, decision, request_id, deadline, trace, call, providers)

    async def execute_stream(self, body: AnyRequest, decision: RoutingDecision, request_id: str,
                             deadline: Deadline, trace: ExecutionTrace,
                             providers: ProviderSource | None = None) -> StreamHandle:
        async def call(provider: BaseLLMProvider, req: ProviderRequest) -> StreamHandle:
            agen = provider.complete_stream(req) if isinstance(body, CompletionRequest) else provider.generate_stream(req)
            try:
                first = await asyncio.wait_for(agen.__anext__(), timeout=max(req.timeout, 0.001))
            except StopAsyncIteration:
                first = None
            except TimeoutError:
                await _aclose(agen)
                raise ProviderError(ErrorKind.TIMEOUT, "no stream event before timeout",
                                    provider=provider.config.id) from None
            except BaseException:
                await _aclose(agen)
                raise
            return StreamHandle(first=first, rest=agen, first_event_at=self._clock())

        return await self._run(body, decision, request_id, deadline, trace, call, providers)

    # ---------------------------------------------------------------- internals
    async def _run(self, body: AnyRequest, decision: RoutingDecision, request_id: str, deadline: Deadline,
                   trace: ExecutionTrace, call: Callable[[BaseLLMProvider, ProviderRequest], Awaitable[Any]],
                   providers: ProviderSource | None = None) -> Any:
        source: ProviderSource = providers or self.providers
        self.budget.record_request()
        total_attempts = 0
        last_error: ProviderError | None = None
        candidates = decision.candidates
        for idx, model in enumerate(candidates):
            is_primary = idx == 0
            provider = source.get(model.provider)
            check = provider.check_params(body)
            if check.rejected:
                if is_primary:
                    raise UnsupportedParameterError(sorted(check.rejected),
                                                    f"model '{model.id}' (provider {provider.provider_type})",
                                                    check.reason)
                trace.attempts.append(Attempt(model.id, provider.config.id, 1, "skipped",
                                              detail=f"unsupported params: {', '.join(sorted(check.rejected))}"))
                continue
            if not is_primary and self.metrics is not None:
                self.metrics.fallback(model.id, last_error.kind.value if last_error else "unknown")
            if source.needs_ssrf_check(model.provider):
                try:
                    await self._check_endpoint(provider, source.private_allowed(provider.config))
                except EndpointNotAllowed as e:
                    last_error = ProviderError(ErrorKind.CONFIG, f"endpoint blocked: {e}", provider=provider.config.id)
                    trace.attempts.append(Attempt(model.id, provider.config.id, 1, "error", ErrorKind.CONFIG.value,
                                                  detail="endpoint blocked by SSRF policy"))
                    log.error("custom endpoint blocked", extra={"provider": provider.config.id, "detail": str(e)})
                    continue

            retry_number = 0
            while True:
                if total_attempts >= self.policy.max_total_attempts:
                    break
                if deadline.expired:
                    last_error = DeadlineExceeded()
                    break
                per_attempt = provider.config.timeout or self.default_timeout
                req = ProviderRequest(body=body, model=model, request_id=request_id,
                                      timeout=deadline.attempt_timeout(per_attempt), drop_params=frozenset(check.dropped))
                total_attempts += 1
                t0 = self._clock()
                try:
                    result = await asyncio.wait_for(call(provider, req), timeout=req.timeout + 1.0)
                except TimeoutError:
                    err: ProviderError = ProviderError(ErrorKind.TIMEOUT, "attempt timed out", provider=provider.config.id)
                except ProviderError as e:
                    err = e
                except GatewayError:
                    raise
                else:
                    ms = (self._clock() - t0) * 1000
                    trace.attempts.append(Attempt(model.id, provider.config.id, retry_number + 1, "success",
                                                  latency_ms=round(ms, 1)))
                    trace.model, trace.provider = model, provider.config.id
                    trace.ignored_params = set(check.dropped)
                    trace.upstream_latency_ms = round(ms, 1)
                    return result

                ms = (self._clock() - t0) * 1000
                trace.attempts.append(Attempt(model.id, provider.config.id, retry_number + 1, "error",
                                              err.kind.value, err.upstream_status, round(ms, 1)))
                last_error = err
                trace.last_error = err
                log.warning("attempt failed", extra={"model": model.id, "provider": provider.config.id,
                                                     "attempt": retry_number + 1, "error_kind": err.kind.value,
                                                     "upstream_status": err.upstream_status})
                if self.metrics is not None:
                    self.metrics.provider_error(provider.config.id, err.kind.value)
                if err.kind == ErrorKind.UNSUPPORTED and not is_primary:
                    break  # translation could not express this request for a fallback: try the next
                delay = self.policy.delay_for(err, retry_number, self._rng)
                if delay is None or delay >= deadline.remaining():
                    break
                if not self.budget.try_acquire():
                    log.warning("retry budget exhausted; not retrying", extra={"model": model.id})
                    break
                if self.metrics is not None:
                    self.metrics.retry(model.id, err.kind.value)
                retry_number += 1
                if delay > 0:
                    await self._sleep(delay)

            if last_error is not None and not last_error.fallback_eligible \
                    and not (last_error.kind == ErrorKind.UNSUPPORTED and not is_primary):
                raise last_error
            if total_attempts >= self.policy.max_total_attempts or deadline.expired:
                break

        if deadline.expired and (last_error is None or last_error.kind != ErrorKind.TIMEOUT):
            last_error = DeadlineExceeded()
        if last_error is None:
            raise GatewayError(503, "No candidate model could serve this request.", code="no_available_model")
        raise last_error


async def _aclose(agen: Any) -> None:
    aclose = getattr(agen, "aclose", None)
    if aclose is not None:
        try:
            await aclose()
        except Exception:  # pragma: no cover
            pass
