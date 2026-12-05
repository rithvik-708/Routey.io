"""Gateway service: wires the components and implements the inference flow.

    validate -> RequestContext -> router.select_model -> executor (retry/fallback/deadline)
             -> provider -> response normaliser -> telemetry collector -> client
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import anyio
import httpx

from .config.loader import load_config
from .config.settings import Settings
from .core.apikeys import KeyHasher
from .core.auth import Authenticator
from .core.exceptions import GatewayError, InvalidRequestError, ProviderError
from .core.request_context import RequestContext
from .core.request_validator import AnyRequest, RequestFeatures
from .core.response_normalizer import SSE_DONE, normalize_chunk, normalize_response, sse, usage_chunk
from .core.security import (
    EndpointNotAllowed,
    KeyStore,
    RateLimiter,
    check_endpoint_resolves_safely,
)
from .db.engine import aping, make_async_engine, upgrade_head
from .db.repository import Repository
from .db.tenancy import TenancyRepository
from .providers.base import BaseLLMProvider, StreamEvent, Usage
from .providers.registry import ProviderRegistry
from .registry.models import ModelRegistry
from .registry.schemas import ModelConfig, PriceVersion, ProviderConfig, ProviderType, RoutyConfig
from .resilience.fallback import EndpointChecker, ExecutionTrace, Executor, StreamHandle
from .resilience.retry import RetryBudget, RetryPolicy
from .resilience.timeout import Deadline
from .routing.base import BaseRouter, RoutingContext, RoutingDecision
from .routing.static_router import StaticRouter
from .telemetry.collector import TelemetryCollector
from .telemetry.cost import estimate_cost
from .telemetry.metrics import Metrics
from .telemetry.usage import TelemetryRecord

log = logging.getLogger(__name__)


def model_provider_problems(model: ModelConfig, provider: BaseLLMProvider) -> list[str]:
    """Provider/model compatibility rules enforced at registration and startup."""
    problems = []
    if model.capabilities.completions and not provider.supports_completions:
        problems.append(f"provider type {provider.provider_type} does not support legacy completions")
    if model.capabilities.tools and provider.provider_type == ProviderType.GEMINI:
        problems.append("the Gemini adapter does not support tools in Phase 1")
    return problems


@dataclass
class InferenceResult:
    body: dict[str, Any] | None
    stream: AsyncIterator[bytes] | None
    headers: dict[str, str]


class Gateway:
    def __init__(self, settings: Settings, *, config: RoutyConfig | None = None,
                 http_client: httpx.AsyncClient | None = None, router: BaseRouter | None = None,
                 endpoint_checker: EndpointChecker | None = None, dns_resolver: Any = None,
                 sleep: Any = None, rng: Any = None):
        self.settings = settings
        self.config = config or load_config(settings.config_path)
        self.metrics = Metrics()
        self.keys = KeyStore(settings.inference_keys, settings.admin_api_key or "")
        self.rate_limiter = RateLimiter(settings.rate_limit_rpm)
        self._own_client = http_client is None
        self.http = http_client or httpx.AsyncClient(
            follow_redirects=False, limits=httpx.Limits(max_connections=512, max_keepalive_connections=128),
            timeout=httpx.Timeout(settings.default_timeout, connect=10.0))
        self.engine = make_async_engine(settings.database_url)
        self.repo = Repository(self.engine)
        self.tenancy = TenancyRepository(self.engine)
        self.hasher = KeyHasher.from_settings(settings.key_pepper, settings.admin_api_key)
        self.auth = Authenticator(self.keys, self.tenancy, self.hasher, ttl=settings.auth_cache_ttl)
        self.providers = ProviderRegistry(self.http, allow_private_endpoints=settings.allow_private_endpoints)
        self.registry = ModelRegistry(provider_available=self.providers.is_usable,
                                      known_providers=self.providers.ids,
                                      aliases=self.config.aliases, fallback_policy=self.config.fallback)
        self.router: BaseRouter = router or StaticRouter(self.registry)
        self._dns_resolver = dns_resolver
        policy = RetryPolicy(max_retries=settings.max_retries, base_delay=settings.retry_base_delay,
                             max_delay=settings.retry_max_delay, max_retry_after=settings.max_retry_after,
                             max_total_attempts=settings.max_total_attempts)
        budget = RetryBudget(ratio=settings.retry_budget_ratio, min_retries=settings.retry_budget_min)
        kwargs: dict[str, Any] = {}
        if sleep is not None:
            kwargs["sleep"] = sleep
        if rng is not None:
            kwargs["rng"] = rng
        self.executor = Executor(self.providers, policy, budget, default_timeout=settings.default_timeout,
                                 endpoint_checker=endpoint_checker or self._endpoint_check, metrics=self.metrics,
                                 **kwargs)
        self.collector = TelemetryCollector(self.repo, self.metrics, enabled=settings.enable_telemetry,
                                            queue_size=settings.telemetry_queue_size)
        self.ready = False

    async def _endpoint_check(self, provider: BaseLLMProvider, allow_private: bool) -> None:
        await check_endpoint_resolves_safely(provider.base_url, allow_private=allow_private,
                                             resolver=self._dns_resolver)

    # ---------------------------------------------------------------- lifecycle
    async def startup(self) -> None:
        if self.settings.auto_migrate:
            await asyncio.to_thread(upgrade_head, self.settings.database_url)
        await self.tenancy.ensure_default_tenant()
        await self.repo.sync_config(self.config)
        providers, models = await self.repo.load_state(self.config)
        for p in providers:
            self.providers.add(p, replace=True)
        # Register models in dependency order (fallback targets first).
        pending = {m.id: m for m in models}
        while pending:
            progressed = False
            for mid, m in list(pending.items()):
                if all(f in self.registry or f not in pending for f in m.fallbacks):
                    m = m.model_copy(update={"fallbacks": [f for f in m.fallbacks if f in self.registry or f in pending]})
                    problems = model_provider_problems(m, self.providers.get(m.provider))
                    if problems:
                        raise RuntimeError(f"model {m.id!r} is incompatible with its provider: {'; '.join(problems)}")
                    self.registry.register(m, overwrite=True)
                    del pending[mid]
                    progressed = True
            if not progressed:
                raise RuntimeError(f"fallback cycle among models: {sorted(pending)}")
        self.collector.start()
        self.ready = True
        usable = sorted(p.config.id for p in self.providers.all() if self.providers.is_usable(p.config.id))
        log.info("gateway ready", extra={"providers_usable": usable, "models_available": len(self.registry.available()),
                                          "models_registered": len(self.registry)})
        if not usable:
            log.warning("no provider has credentials configured; set provider API keys (see .env.example)")

    async def shutdown(self) -> None:
        self.ready = False
        await self.collector.stop()
        if self._own_client:
            await self.http.aclose()
        await self.engine.dispose()

    async def readiness(self) -> dict[str, Any]:
        db_ok = await aping(self.engine)
        available = len(self.registry.available())
        checks = {"started": self.ready, "database": db_ok, "available_models": available > 0}
        return {"ready": all(checks.values()), "checks": checks, "available_models": available}

    # --------------------------------------------------------------- inference
    async def infer(self, body: AnyRequest, ctx: RequestContext) -> InferenceResult:
        features = RequestFeatures.from_request(body)
        rec = TelemetryRecord(request_id=ctx.request_id, created_at=ctx.started_at, endpoint=features.endpoint,
                              requested_model=body.model, status="error", streaming=body.stream,
                              api_key_id=ctx.api_key_id, organization_id=ctx.org_id, project_id=ctx.project_id,
                              features=features.as_dict(),
                              tags=dict(body.routy.tags) if body.routy else {})
        if self.settings.log_prompts:
            rec.request_body = body.model_dump(mode="json", exclude_none=True)
        trace = ExecutionTrace()
        decision: RoutingDecision | None = None
        try:
            decision = await self.router.select_model(RoutingContext(
                request_id=ctx.request_id, requested_model=body.model, request=body, features=features,
                api_key_id=ctx.api_key_id, options=body.routy))
            self._apply_decision(rec, decision)
            limit = self.settings.request_deadline
            if body.routy and body.routy.timeout:
                limit = min(limit, body.routy.timeout)
            deadline = Deadline(limit)
            if body.stream:
                handle = await self.executor.execute_stream(body, decision, ctx.request_id, deadline, trace)
                self._apply_trace(rec, trace)
                return InferenceResult(None, self._stream(body, ctx, handle, trace, rec), self._headers(trace, decision))
            resp = await self.executor.execute(body, decision, ctx.request_id, deadline, trace)
        except ProviderError as e:
            self._fail(rec, trace, e.to_gateway_error(), e.kind.value, ctx)
            raise e.to_gateway_error() from None
        except GatewayError as e:
            self._fail(rec, trace, e, e.code or "gateway_error", ctx)
            raise
        except Exception:
            log.exception("unexpected error during inference")
            err = GatewayError(500, "Internal gateway error.", code="internal_error")
            self._fail(rec, trace, err, "internal_error", ctx)
            raise err from None

        assert trace.model is not None
        out = normalize_response(resp, request_id=ctx.request_id, model_id=trace.model.id, endpoint=features.endpoint)
        self._apply_trace(rec, trace)
        self._apply_usage(rec, resp.usage, trace.model, ctx)
        rec.status, rec.http_status, rec.finish_reason = "success", 200, resp.finish_reason
        rec.latency_ms = ctx.elapsed_ms()
        if self.settings.log_prompts:
            rec.response_body = out
        self.collector.record(rec)
        log.info("inference succeeded", extra={"model": trace.model.id, "provider": trace.provider,
                                               "latency_ms": rec.latency_ms, "retries": trace.retry_count,
                                               "fallback_used": trace.fallback_used})
        return InferenceResult(out, None, self._headers(trace, decision))

    def _stream(self, body: AnyRequest, ctx: RequestContext, handle: StreamHandle, trace: ExecutionTrace,
                rec: TelemetryRecord) -> AsyncIterator[bytes]:
        assert trace.model is not None
        model_id, endpoint = trace.model.id, rec.endpoint
        created = int(time.time())
        log_bodies = self.settings.log_prompts

        async def gen() -> AsyncIterator[bytes]:
            usage: Usage | None = None
            finish: str | None = None
            ttft: float | None = None
            status = "client_disconnected"
            error_type: str | None = None
            collected: list[str] = []

            def take(ev: StreamEvent, at: float) -> bytes | None:
                nonlocal usage, finish, ttft
                if ev.usage is not None:
                    usage = ev.usage
                if ev.finish_reason:
                    finish = ev.finish_reason
                if ev.chunk is None:
                    return None
                if ttft is None and _has_output(ev.chunk):
                    ttft = (at - ctx.t0) * 1000
                if log_bodies:
                    collected.extend(_chunk_text(ev.chunk))
                return sse(normalize_chunk(ev.chunk, request_id=ctx.request_id, model_id=model_id,
                                           endpoint=endpoint, created=created))

            try:
                if handle.first is not None:
                    data = take(handle.first, handle.first_event_at)
                    if data:
                        yield data
                async for ev in handle.rest:
                    data = take(ev, time.perf_counter())
                    if data:
                        yield data
                if body.wants_stream_usage and usage is not None:
                    uc = usage_chunk(usage, request_id=ctx.request_id, model_id=model_id, endpoint=endpoint,
                                     created=created)
                    if uc:
                        yield sse(uc)
                status = "success"
                yield SSE_DONE
            except ProviderError as e:
                # Tokens may already have been sent: fallback is impossible, report in-stream.
                status, error_type = "stream_error", e.kind.value
                log.warning("upstream stream failed after commit", extra={"model": model_id, "error_kind": e.kind.value})
                ge = e.to_gateway_error()
                yield sse(ge.to_body())
                yield SSE_DONE
            except (asyncio.CancelledError, GeneratorExit):
                status = "client_disconnected"
                raise
            except Exception:
                status, error_type = "stream_error", "internal_error"
                log.exception("unexpected error while streaming")
                yield sse(GatewayError(500, "Internal gateway error.", code="internal_error").to_body())
                yield SSE_DONE
            finally:
                with anyio.CancelScope(shield=True):
                    await handle.aclose()
                rec.status = status
                rec.http_status = 200
                rec.error_type = error_type
                rec.finish_reason = finish
                rec.ttft_ms = round(ttft, 1) if ttft is not None else None
                rec.latency_ms = ctx.elapsed_ms()
                self._apply_usage(rec, usage, trace.model, ctx)
                if log_bodies:
                    rec.response_body = {"streamed_text": "".join(collected)}
                self.collector.record(rec)
                log.info("stream finished", extra={"model": model_id, "status": status,
                                                   "latency_ms": rec.latency_ms, "ttft_ms": rec.ttft_ms})

        return gen()

    # ----------------------------------------------------------------- helpers
    @staticmethod
    def _apply_decision(rec: TelemetryRecord, d: RoutingDecision) -> None:
        rec.routed_model = d.primary.id
        rec.routing_strategy = d.strategy
        rec.router_version = d.router_version
        rec.selection_reason = d.reason
        rec.alias = d.alias
        rec.skipped_candidates = [s.__dict__ for s in d.skipped]

    @staticmethod
    def _apply_trace(rec: TelemetryRecord, trace: ExecutionTrace) -> None:
        rec.attempts = [a.to_dict() for a in trace.attempts]
        rec.retry_count = trace.retry_count
        rec.fallback_used = trace.fallback_used
        rec.upstream_latency_ms = trace.upstream_latency_ms
        rec.ignored_params = sorted(trace.ignored_params)
        if trace.model is not None:
            rec.selected_model = trace.model.id
            rec.provider_id = trace.provider
            rec.provider_model_id = trace.model.provider_model_id
        elif trace.attempts:
            last = trace.attempts[-1]
            rec.provider_id = last.provider

    def _apply_usage(self, rec: TelemetryRecord, usage: Usage | None, model: ModelConfig | None,
                     ctx: RequestContext) -> None:
        if usage is not None and usage.source == "provider":
            rec.input_tokens, rec.output_tokens = usage.prompt_tokens, usage.completion_tokens
            rec.total_tokens, rec.reasoning_tokens = usage.total_tokens, usage.reasoning_tokens
            rec.cached_input_tokens = usage.cached_prompt_tokens
            rec.usage_source = "provider"
        if model is not None:
            price = self.registry.price_at(model.id, ctx.started_at)
            est = estimate_cost(usage, price)
            rec.estimated_cost_usd = est.usd
            if est.price is not None:
                rec.price_input_per_1m = est.price.input_per_1m_tokens
                rec.price_output_per_1m = est.price.output_per_1m_tokens
                rec.price_effective_from = est.price.effective_from
                rec.price_source = est.price.source
                rec.price_notional = est.price.notional

    def _fail(self, rec: TelemetryRecord, trace: ExecutionTrace, err: GatewayError, error_type: str,
              ctx: RequestContext) -> None:
        self._apply_trace(rec, trace)
        rec.status, rec.http_status, rec.error_type = "error", err.status_code, error_type
        rec.latency_ms = ctx.elapsed_ms()
        self.collector.record(rec)
        log.warning("inference failed", extra={"requested_model": rec.requested_model, "http_status": err.status_code,
                                               "error_type": error_type, "attempts": len(trace.attempts)})

    @staticmethod
    def _headers(trace: ExecutionTrace, decision: RoutingDecision) -> dict[str, str]:
        h = {"x-routy-routing-strategy": decision.strategy,
             "x-routy-fallback": "1" if trace.fallback_used else "0",
             "x-routy-retries": str(trace.retry_count)}
        if trace.model is not None:
            h["x-routy-model"] = trace.model.id
        if trace.provider:
            h["x-routy-provider"] = trace.provider
        if trace.ignored_params:
            h["x-routy-ignored-params"] = ",".join(sorted(trace.ignored_params))
        return h

    # -------------------------------------------------------------------- admin
    async def register_provider(self, cfg: ProviderConfig) -> dict[str, Any]:
        if cfg.id in self.providers.ids():
            raise GatewayError(409, f"provider {cfg.id!r} already exists", code="conflict")
        # Admin-registered providers can never opt into private networks.
        cfg = cfg.model_copy(update={"source": "admin", "allow_private_network": False})
        try:
            provider = self.providers.build(cfg)
        except ValueError as e:
            raise InvalidRequestError(str(e), param="base_url") from None
        if not provider.uses_default_endpoint:
            try:
                await check_endpoint_resolves_safely(provider.base_url,
                                                     allow_private=self.providers.private_allowed(cfg),
                                                     resolver=self._dns_resolver)
            except EndpointNotAllowed as e:
                raise InvalidRequestError(f"base_url not allowed: {e}", param="base_url") from None
        await self.repo.save_provider(cfg)
        self.providers.add(cfg)
        return self.providers.describe(self.providers.get(cfg.id))

    async def register_model(self, model: ModelConfig) -> ModelConfig:
        model = model.model_copy(update={"source": "admin"})
        if model.id in self.registry or self.registry.alias(model.id):
            raise GatewayError(409, f"model {model.id!r} already exists", code="conflict")
        provider = self.providers.find(model.provider)
        if provider is None:
            raise InvalidRequestError(f"unknown provider {model.provider!r}", param="provider")
        problems = model_provider_problems(model, provider)
        if problems:
            raise InvalidRequestError("; ".join(problems), param="capabilities")
        missing = [f for f in model.fallbacks if f not in self.registry]
        if missing:
            raise InvalidRequestError(f"unknown fallback models: {', '.join(missing)}", param="fallbacks")
        await self.repo.save_model(model)
        return self.registry.register(model)

    async def set_model_enabled(self, model_id: str, enabled: bool) -> ModelConfig:
        if model_id not in self.registry:
            raise GatewayError(404, f"model {model_id!r} not found", code="model_not_found")
        await self.repo.set_model_enabled(model_id, enabled)
        return self.registry.set_enabled(model_id, enabled)

    async def add_price(self, model_id: str, price: PriceVersion) -> ModelConfig:
        if model_id not in self.registry:
            raise GatewayError(404, f"model {model_id!r} not found", code="model_not_found")
        try:
            await self.repo.add_price(model_id, price)
        except ValueError as e:
            raise GatewayError(409, str(e), code="conflict") from None
        return self.registry.add_price(model_id, price)

    async def provider_health(self) -> dict[str, Any]:
        async def one(p: BaseLLMProvider) -> tuple[str, dict[str, Any]]:
            if not self.providers.is_usable(p.config.id):
                return p.config.id, {"ok": False, "detail": "not configured or disabled"}
            h = await p.health_check()
            return p.config.id, {"ok": h.ok, "latency_ms": h.latency_ms, "detail": h.detail}

        results = await asyncio.gather(*(one(p) for p in self.providers.all()))
        return dict(results)


def _has_output(chunk: dict[str, Any]) -> bool:
    for c in chunk.get("choices") or []:
        d = c.get("delta") or {}
        if d.get("content") or d.get("tool_calls") or c.get("text"):
            return True
    return False


def _chunk_text(chunk: dict[str, Any]) -> list[str]:
    out = []
    for c in chunk.get("choices") or []:
        d = c.get("delta") or {}
        if d.get("content"):
            out.append(d["content"])
        elif c.get("text"):
            out.append(c["text"])
    return out


