"""Gateway service: wires the components and implements the inference flow.

    validate -> RequestContext -> router.select_model -> executor (retry/fallback/deadline)
             -> provider -> response normaliser -> telemetry collector -> client
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any

import anyio
import httpx

from .config.loader import load_config
from .config.settings import Settings
from .core.apikeys import KeyHasher, new_id
from .core.auth import Authenticator
from .core.crypto import CryptoError, EnvKeyProvider, SecretBox, credential_aad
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
from .db.finance import FinanceRepository
from .db.intel import IntelRepository
from .db.jobs import JobRepository
from .db.repository import Repository
from .db.tenancy import TenancyRepository, TenantScope, credential_view
from .providers.base import BaseLLMProvider, StreamEvent, Usage
from .providers.registry import ProviderRegistry
from .registry.models import ModelRegistry
from .registry.schemas import ModelConfig, PriceVersion, ProviderConfig, ProviderType, RoutyConfig
from .resilience.fallback import EndpointChecker, ExecutionTrace, Executor, StreamHandle
from .resilience.retry import RetryBudget, RetryPolicy
from .resilience.timeout import Deadline
from .routing.base import BaseRouter, RoutingContext, RoutingDecision
from .routing.learned.artifact import LatencyFit
from .routing.learned_router import (
    AUTO_MODEL,
    PROJECT_DEFAULTS,
    VIRTUAL_MODELS,
    LearnedEngine,
    LearnedRouter,
    Policy,
)
from .routing.static_router import StaticRouter
from .services.byok import BASE_URL_OVERRIDABLE, TenantProviderResolver, tenant_provider_config
from .services.calibration import recalibrate
from .services.finance import FinanceHandle, FinanceService
from .services.jobs import JobContext, JobRunner
from .services.price_sync import sync_prices
from .telemetry.collector import TelemetryCollector
from .telemetry.cost import estimate_cost
from .telemetry.metrics import Metrics
from .telemetry.usage import TelemetryRecord

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ProjectSettings:
    log_bodies: bool
    shadow_mode: bool
    shadow_policy: str

_ENGINES: dict[tuple[str, int], LearnedEngine | None] = {}


def load_learned_engine(settings: Settings) -> LearnedEngine | None:
    """Load (once per process) the router artifact; None if disabled or unavailable."""
    if not settings.learned_routing:
        return None
    key = (settings.router_artifact, settings.router_threads)
    if key not in _ENGINES:
        try:
            _ENGINES[key] = LearnedEngine.load(settings.router_artifact, threads=settings.router_threads)
            log.info("learned router loaded", extra={"router_version": _ENGINES[key].version,  # type: ignore[union-attr]
                                                     "path": settings.router_artifact})
        except Exception as e:
            log.warning("learned routing disabled: router artifact not loadable",
                        extra={"path": settings.router_artifact, "detail": f"{type(e).__name__}: {e}"[:300]})
            _ENGINES[key] = None
    return _ENGINES[key]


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
        self.secret_box = SecretBox(EnvKeyProvider.parse(settings.master_keys)) if settings.master_keys else None
        self.tenant_providers = TenantProviderResolver(self.providers, self.tenancy, self.secret_box,
                                                       ttl=settings.auth_cache_ttl)
        self.registry = ModelRegistry(provider_available=self.providers.is_usable,
                                      known_providers=self.providers.ids,
                                      aliases=self.config.aliases, fallback_policy=self.config.fallback)
        self.static_router = StaticRouter(self.registry)
        self.learned: LearnedRouter | None = None
        if router is None:
            self.learned = LearnedRouter(self.registry, self.static_router, load_learned_engine(settings),
                                         self._policy_lookup, metrics=self.metrics,
                                         latency_lookup=self._latency_lookup)
        self._latency_cache: dict[tuple[str | None, str], tuple[float, dict[str, LatencyFit]]] = {}
        self.router: BaseRouter = router or self.learned  # type: ignore[assignment]
        self._policy_cache: dict[tuple[str, str, str], tuple[float, Policy | None]] = {}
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
        self.finance_repo = FinanceRepository(self.engine, settings.database_url)
        self.finance = FinanceService(self.finance_repo, self.tenancy, self.registry, metrics=self.metrics,
                                      default_output_cap=settings.budget_default_output_cap,
                                      reservation_ttl_s=settings.budget_reservation_ttl, cache_ttl=settings.auth_cache_ttl)
        self._sweeper: asyncio.Task[None] | None = None
        self.intel = IntelRepository(self.engine)
        self.jobs_repo = JobRepository(self.engine)
        self.jobs = JobRunner(self.jobs_repo)
        self.jobs.register("price_sync", self._job_price_sync)
        self.jobs.register("latency_recalibrate", self._job_recalibrate)
        self._tasks: set[asyncio.Task[Any]] = set()
        self._project_cache: dict[tuple[str, str], tuple[float, ProjectSettings]] = {}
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
        await self.jobs.startup()
        self.collector.start()
        self._sweeper = asyncio.create_task(self._sweep_loop(), name="routy-budget-sweeper")
        self.ready = True
        usable = sorted(p.config.id for p in self.providers.all() if self.providers.is_usable(p.config.id))
        log.info("gateway ready", extra={"providers_usable": usable, "models_available": len(self.registry.available()),
                                          "models_registered": len(self.registry)})
        if not usable:
            log.warning("no provider has credentials configured; set provider API keys (see .env.example)")

    async def _sweep_loop(self) -> None:
        while True:
            await asyncio.sleep(60)
            try:
                await self.finance.sweep()
            except Exception:  # pragma: no cover - keep the loop alive
                log.exception("budget reservation sweep failed")

    async def shutdown(self) -> None:
        self.ready = False
        if self._sweeper is not None:
            self._sweeper.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._sweeper
        await self.jobs.shutdown()
        if self._tasks:
            await asyncio.wait(list(self._tasks), timeout=5)
        await self.finance.flush()
        await self.collector.stop()
        await self.finance_repo.dispose()
        if self._own_client:
            await self.http.aclose()
        await self.engine.dispose()

    async def readiness(self) -> dict[str, Any]:
        db_ok = await aping(self.engine)
        available = len(self.registry.available())
        checks = {"started": self.ready, "database": db_ok, "available_models": available > 0}
        return {"ready": all(checks.values()), "checks": checks, "available_models": available}

    # --------------------------------------------------------------- inference
    async def route(self, body: AnyRequest, ctx: RequestContext) -> dict[str, Any]:
        """The routing decision for a request, without calling any model (``POST /v1/route``)."""
        features = RequestFeatures.from_request(body)
        tenant = await self.tenant_providers.for_org(ctx.org_id)
        rctx = RoutingContext(request_id=ctx.request_id, requested_model=body.model, request=body, features=features,
                              api_key_id=ctx.api_key_id, options=body.routy, org_id=ctx.org_id,
                              project_id=ctx.project_id, provider_usable=tenant.is_usable if tenant else None)
        decision = await self.router.select_model(rctx)
        return {"object": "routing.decision", "request_id": ctx.request_id, "requested_model": body.model,
                **decision.to_dict()}

    async def infer(self, body: AnyRequest, ctx: RequestContext) -> InferenceResult:
        features = RequestFeatures.from_request(body)
        rec = TelemetryRecord(request_id=ctx.request_id, created_at=ctx.started_at, endpoint=features.endpoint,
                              requested_model=body.model, status="error", streaming=body.stream,
                              api_key_id=ctx.api_key_id, organization_id=ctx.org_id, project_id=ctx.project_id,
                              features=features.as_dict(),
                              tags=dict(body.routy.tags) if body.routy else {})
        log_bodies = self.settings.log_prompts
        trace = ExecutionTrace()
        decision: RoutingDecision | None = None
        fin: FinanceHandle | None = None
        tenant = None
        try:
            tenant = await self.tenant_providers.for_org(ctx.org_id)
            ps = await self._project_settings(ctx)
            log_bodies = ps.log_bodies
            if log_bodies:
                rec.request_body = body.model_dump(mode="json", exclude_none=True)
            rctx = RoutingContext(
                request_id=ctx.request_id, requested_model=body.model, request=body, features=features,
                api_key_id=ctx.api_key_id, options=body.routy, org_id=ctx.org_id, project_id=ctx.project_id,
                provider_usable=tenant.is_usable if tenant else None)
            decision = await self.router.select_model(rctx)
            shadow = self._shadow_hook(rctx, decision, rec, ps, ctx)
            if ctx.org_id is not None:
                fin, decision = await self.finance.prepare(ctx, body, decision, rctx)
            self._apply_decision(rec, decision)
            limit = self.settings.request_deadline
            if body.routy and body.routy.timeout:
                limit = min(limit, body.routy.timeout)
            deadline = Deadline(limit)
            if body.stream:
                handle = await self.executor.execute_stream(body, decision, ctx.request_id, deadline, trace, tenant)
                self._apply_trace(rec, trace)
                return InferenceResult(None, self._stream(body, ctx, handle, trace, rec, fin, tenant,
                                                          log_bodies=log_bodies, on_success=shadow),
                                       self._headers(trace, decision, fin))
            resp = await self.executor.execute(body, decision, ctx.request_id, deadline, trace, tenant)
        except ProviderError as e:
            self._fail(rec, trace, e.to_gateway_error(), e.kind.value, ctx)
            self._settle(fin, rec, None, None, tenant)
            raise e.to_gateway_error() from None
        except GatewayError as e:
            self._fail(rec, trace, e, e.code or "gateway_error", ctx)
            self._settle(fin, rec, None, None, tenant)
            raise
        except Exception:
            log.exception("unexpected error during inference")
            err = GatewayError(500, "Internal gateway error.", code="internal_error")
            self._fail(rec, trace, err, "internal_error", ctx)
            self._settle(fin, rec, None, None, tenant)
            raise err from None

        assert trace.model is not None
        out = normalize_response(resp, request_id=ctx.request_id, model_id=trace.model.id, endpoint=features.endpoint)
        self._apply_trace(rec, trace)
        self._apply_usage(rec, resp.usage, trace.model, ctx)
        rec.status, rec.http_status, rec.finish_reason = "success", 200, resp.finish_reason
        rec.latency_ms = ctx.elapsed_ms()
        if log_bodies:
            rec.response_body = out
        self.collector.record(rec)
        if shadow is not None:
            shadow()
        self._settle(fin, rec, trace.model, _output_chars(out), tenant)
        log.info("inference succeeded", extra={"model": trace.model.id, "provider": trace.provider,
                                               "latency_ms": rec.latency_ms, "retries": trace.retry_count,
                                               "fallback_used": trace.fallback_used})
        return InferenceResult(out, None, self._headers(trace, decision, fin))

    def _settle(self, fin: FinanceHandle | None, rec: TelemetryRecord, model: ModelConfig | None,
                output_chars: int | None, tenant: Any) -> None:
        if fin is None:
            return
        try:
            key_source = None
            if rec.provider_id:
                key_source = tenant.source_of(rec.provider_id) if tenant is not None else "platform"
            self.finance.settle_later(fin, self.finance.ledger_entry(fin, rec, model, output_chars, key_source))
        except Exception:  # pragma: no cover - accounting must never break a response
            log.exception("could not schedule ledger settlement")

    def _stream(self, body: AnyRequest, ctx: RequestContext, handle: StreamHandle, trace: ExecutionTrace,
                rec: TelemetryRecord, fin: FinanceHandle | None = None, tenant: Any = None, *,
                log_bodies: bool = False, on_success: Callable[[], None] | None = None) -> AsyncIterator[bytes]:
        assert trace.model is not None
        model_id, endpoint = trace.model.id, rec.endpoint
        created = int(time.time())

        async def gen() -> AsyncIterator[bytes]:
            usage: Usage | None = None
            finish: str | None = None
            ttft: float | None = None
            status = "client_disconnected"
            error_type: str | None = None
            collected: list[str] = []
            out_chars = 0

            def take(ev: StreamEvent, at: float) -> bytes | None:
                nonlocal usage, finish, ttft, out_chars
                if ev.usage is not None:
                    usage = ev.usage
                if ev.finish_reason:
                    finish = ev.finish_reason
                if ev.chunk is None:
                    return None
                if ttft is None and _has_output(ev.chunk):
                    ttft = (at - ctx.t0) * 1000
                texts = _chunk_text(ev.chunk)
                out_chars += sum(len(t) for t in texts)
                if log_bodies:
                    collected.extend(texts)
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
                self._settle(fin, rec, trace.model, out_chars, tenant)
                if on_success is not None and status == "success":
                    on_success()
                log.info("stream finished", extra={"model": model_id, "status": status,
                                                   "latency_ms": rec.latency_ms, "ttft_ms": rec.ttft_ms})

        return gen()

    # ----------------------------------------------------------------- helpers
    async def _project_settings(self, ctx: RequestContext) -> ProjectSettings:
        default = ProjectSettings(self.settings.log_prompts, False, "balance")
        if ctx.org_id is None or ctx.project_id is None:
            return default
        key = (ctx.org_id, ctx.project_id)
        now = time.monotonic()
        hit = self._project_cache.get(key)
        if hit is not None and hit[0] > now:
            return hit[1]
        prj = await self.tenancy.get_project(TenantScope(ctx.org_id), ctx.project_id)
        ps = default if prj is None else ProjectSettings(
            log_bodies=self.settings.log_prompts if prj.log_bodies is None else bool(prj.log_bodies),
            shadow_mode=bool(prj.shadow_mode), shadow_policy=prj.default_policy or "balance")
        if len(self._project_cache) > 10_000:
            self._project_cache.clear()
        self._project_cache[key] = (now + self.settings.auth_cache_ttl, ps)
        return ps

    def _spawn(self, coro: Any) -> None:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def _shadow_hook(self, rctx: RoutingContext, decision: RoutingDecision, rec: TelemetryRecord,
                     ps: ProjectSettings, ctx: RequestContext) -> Callable[[], None] | None:
        """Shadow mode: for a pinned request, record what the learned router would have picked.
        Runs after the response in a background task; never calls the shadow candidate."""
        enabled = ps.shadow_mode if ctx.key_shadow is None else ctx.key_shadow
        learned = self.learned
        if not enabled or learned is None or learned.engine is None or decision.strategy.startswith("learned") \
                or ctx.org_id is None:
            return None
        scope = TenantScope(ctx.org_id, ctx.project_id)

        async def run() -> None:
            try:
                d = await learned.shadow(rctx, ps.shadow_policy)
                if d is None or rec.selected_model is None:
                    return
                est = {e.model_id: e for e in d.estimates}
                act, sh = est.get(rec.selected_model), est.get(d.primary.id)
                await self.intel.insert_shadow(scope, {
                    "request_id": rec.request_id, "router_version": d.router_version or "unknown",
                    "policy": ps.shadow_policy, "actual_model": rec.selected_model, "shadow_model": d.primary.id,
                    "predicted_p_actual": act.p_correct if act else None,
                    "predicted_p_shadow": sh.p_correct if sh else None,
                    "predicted_cost_actual_usd": act.estimated_cost_usd if act else None,
                    "predicted_cost_shadow_usd": sh.estimated_cost_usd if sh else None,
                    "predicted_latency_actual_ms": act.expected_latency_ms if act else None,
                    "predicted_latency_shadow_ms": sh.expected_latency_ms if sh else None,
                    "actual_model_scored": act is not None})
                self.metrics.shadow_predictions.inc()
            except Exception:  # shadow mode must never affect serving
                log.warning("shadow prediction failed", exc_info=True)

        return lambda: self._spawn(run())

    async def _latency_lookup(self, org_id: str | None, router_version: str) -> dict[str, LatencyFit]:
        key = (org_id, router_version)
        now = time.monotonic()
        hit = self._latency_cache.get(key)
        if hit is not None and hit[0] > now:
            return hit[1]
        rows = await self.jobs_repo.active_fits(org_id, router_version)
        fits = {m: LatencyFit(r.kind, r.k, r.b, r.floor, r.n_obs) for m, r in rows.items()}
        if len(self._latency_cache) > 10_000:
            self._latency_cache.clear()
        self._latency_cache[key] = (now + self.settings.auth_cache_ttl, fits)
        return fits

    def invalidate_latency(self) -> None:
        self._latency_cache.clear()

    async def _job_price_sync(self, ctx: JobContext, params: dict[str, Any]) -> dict[str, Any]:
        def ptype(pid: str) -> Any:
            p = self.providers.find(pid)
            return p.config.type if p is not None else None

        return await sync_prices(ctx, params, http=self.http, registry=self.registry, repo=self.repo,
                                 provider_type=ptype)

    async def _job_recalibrate(self, ctx: JobContext, params: dict[str, Any]) -> dict[str, Any]:
        engine = self.learned.engine if self.learned is not None else None
        try:
            return await recalibrate(ctx, params, repo=self.repo, jobs=self.jobs_repo, engine=engine)
        finally:
            self.invalidate_latency()

    def invalidate_projects(self) -> None:
        self._project_cache.clear()
        self._policy_cache.clear()

    async def _policy_lookup(self, ctx: RoutingContext) -> Policy | None:
        """Project policies by alias; for virtual models, the project's defaults. TTL-cached."""
        if ctx.org_id is None or ctx.project_id is None:
            return None
        virtual = ctx.requested_model in VIRTUAL_MODELS or ctx.requested_model == AUTO_MODEL
        alias = PROJECT_DEFAULTS if virtual else ctx.requested_model
        key = (ctx.org_id, ctx.project_id, alias)
        now = time.monotonic()
        hit = self._policy_cache.get(key)
        if hit is not None and hit[0] > now:
            return hit[1]
        scope = TenantScope(ctx.org_id, ctx.project_id)
        pol: Policy | None = None
        if virtual:
            prj = await self.tenancy.get_project(scope, ctx.project_id)
            if prj is not None:
                pol = Policy(mode=prj.default_policy or "balance", alias=PROJECT_DEFAULTS,
                             escalation_model=prj.escalation_model)
        else:
            row = await self.tenancy.find_policy(scope, alias)
            if row is not None:
                pol = Policy(mode=row.mode, alias=row.alias, accuracy_threshold=row.accuracy_threshold,
                             candidates=tuple(row.candidates) if row.candidates is not None else None,
                             excluded=tuple(row.excluded_models or ()), max_cost_usd=row.max_cost_usd,
                             max_latency_ms=row.max_latency_ms, fallback=row.fallback,
                             escalation_model=row.escalation_model)
        if len(self._policy_cache) > 10_000:
            self._policy_cache.clear()
        self._policy_cache[key] = (now + self.settings.auth_cache_ttl, pol)
        return pol

    def invalidate_policies(self) -> None:
        self._policy_cache.clear()

    @staticmethod
    def _apply_decision(rec: TelemetryRecord, d: RoutingDecision) -> None:
        rec.policy = d.extra.get("policy")
        rec.candidates = [e.__dict__ for e in d.estimates]
        rec.pareto_set = list(d.extra.get("pareto") or [])
        rec.routing_ms = d.extra.get("routing_ms")
        rec.fallback_reason = d.extra.get("fallback_reason")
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
            est = next((c for c in rec.candidates if c.get("model_id") == trace.model.id), None)
            if est is not None:  # the router's prediction for the model that actually answered
                rec.predicted_p_correct = est.get("p_correct")
                rec.predicted_output_tokens = est.get("expected_output_tokens")
                rec.predicted_latency_ms = est.get("expected_latency_ms")
                rec.predicted_cost_usd = est.get("estimated_cost_usd")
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
    def _headers(trace: ExecutionTrace, decision: RoutingDecision, fin: FinanceHandle | None = None) -> dict[str, str]:
        h = {"x-routy-routing-strategy": decision.strategy,
             "x-routy-fallback": "1" if trace.fallback_used else "0",
             "x-routy-retries": str(trace.retry_count)}
        if trace.model is not None:
            h["x-routy-model"] = trace.model.id
        if trace.provider:
            h["x-routy-provider"] = trace.provider
        if trace.ignored_params:
            h["x-routy-ignored-params"] = ",".join(sorted(trace.ignored_params))
        if fin is not None and fin.downgraded:
            h["x-routy-budget-downgraded"] = "1"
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

    # --------------------------------------------------------------------- BYOK
    def _require_box(self) -> SecretBox:
        if self.secret_box is None:
            raise GatewayError(501, "BYOK is disabled: set ROUTY_MASTER_KEYS on the gateway.", code="byok_disabled")
        return self.secret_box

    async def org_providers(self, scope: TenantScope) -> list[dict[str, Any]]:
        """Providers as one organization sees them. Never includes secrets."""
        org = await self.tenancy.get_org(scope.org_id)
        creds = {c.provider_id: c for c in await self.tenancy.list_credentials(scope)}
        view = await self.tenant_providers.for_org(scope.org_id)
        out = []
        for p in self.providers.all():
            pid = p.config.id
            c = creds.get(pid)
            usable = view.is_usable(pid) if view is not None else self.providers.is_usable(pid)
            out.append({"id": pid, "type": str(p.config.type), "enabled": p.config.enabled,
                        "credential": credential_view(c) if c else None,
                        "key_source": "byok" if c else ("platform" if org and org.allow_platform_keys else None),
                        "usable": usable, "base_url_overridable": p.config.type in BASE_URL_OVERRIDABLE,
                        "models": [m.id for m in self.registry.by_provider(pid)]})
        return out

    async def put_credential(self, scope: TenantScope, provider_id: str, *, api_key: str | None,
                             base_url: str | None, set_base_url: bool, actor: str) -> tuple[dict[str, Any], bool]:
        box = self._require_box()
        base = self.providers.find(provider_id)
        if base is None:
            raise GatewayError(404, f"provider {provider_id!r} not found", code="not_found")
        if set_base_url and base_url is not None:
            if base.config.type not in BASE_URL_OVERRIDABLE:
                raise InvalidRequestError("base_url can only be set for openai_compatible providers", param="base_url")
            try:  # tenant endpoints: never private networks; DNS checked now and before every request
                await check_endpoint_resolves_safely(base_url, allow_private=False, resolver=self._dns_resolver)
            except EndpointNotAllowed as e:
                raise InvalidRequestError(f"base_url not allowed: {e}", param="base_url") from None
        existing = await self.tenancy.get_credential_for(scope, provider_id)
        cred_id = existing.id if existing else new_id("cred")
        blob = version = hint = None
        if api_key is not None:
            blob, version = box.encrypt(api_key, credential_aad(scope.org_id, cred_id, provider_id))
            hint = api_key[-4:] if len(api_key) >= 12 else None
        try:
            row, created = await self.tenancy.upsert_credential(
                scope, credential_id=cred_id, provider_id=provider_id, encrypted_secret=blob, key_version=version,
                secret_hint=hint, base_url=base_url, set_base_url=set_base_url, actor=actor)
        except LookupError:
            raise InvalidRequestError("api_key is required when creating a credential", param="api_key") from None
        self.tenant_providers.invalidate(scope.org_id)
        return credential_view(row), created

    async def delete_credential(self, scope: TenantScope, provider_id: str, actor: str) -> bool:
        ok = await self.tenancy.delete_credential(scope, provider_id, actor)
        self.tenant_providers.invalidate(scope.org_id)
        return ok

    async def test_credential(self, scope: TenantScope, provider_id: str, actor: str) -> dict[str, Any]:
        """Connectivity test with the organization's own key (GET /models on the provider)."""
        box = self._require_box()
        c = await self.tenancy.get_credential_for(scope, provider_id)
        base = self.providers.find(provider_id)
        if c is None or base is None:
            raise GatewayError(404, f"no credential for provider {provider_id!r}", code="not_found")
        try:
            secret = box.decrypt(c.encrypted_secret, credential_aad(scope.org_id, c.id, provider_id))
        except CryptoError:
            await self.tenancy.set_credential_status(scope, provider_id, "failed", "credential cannot be decrypted")
            return {"ok": False, "detail": "credential cannot be decrypted (master key missing or rotated away)"}
        provider = self.providers.build(tenant_provider_config(base.config, c.base_url), api_key=secret)
        if not provider.uses_default_endpoint:
            try:
                await check_endpoint_resolves_safely(provider.base_url, allow_private=False,
                                                     resolver=self._dns_resolver)
            except EndpointNotAllowed as e:
                await self.tenancy.set_credential_status(scope, provider_id, "failed", f"endpoint blocked: {e}")
                return {"ok": False, "detail": f"endpoint blocked: {e}"}
        h = await provider.health_check()
        detail = None if h.ok else (h.detail or "provider check failed")[:500]
        await self.tenancy.set_credential_status(scope, provider_id, "ok" if h.ok else "failed", detail)
        await self.tenancy.record_audit(scope, actor, "provider_credential.test", "provider_credential", c.id,
                                        {"provider": provider_id, "ok": h.ok})
        return {"ok": h.ok, "latency_ms": h.latency_ms, "detail": detail}

    async def reencrypt_credentials(self) -> dict[str, int]:
        """Re-encrypt every credential under the active master key (after adding a new key version)."""
        box = self._require_box()
        done = skipped = failed = 0
        for c in await self.tenancy.all_credentials():
            try:
                res = box.reencrypt(c.encrypted_secret, credential_aad(c.organization_id, c.id, c.provider_id))
            except CryptoError:
                failed += 1
                continue
            if res is None:
                skipped += 1
            elif await self.tenancy.replace_ciphertext(c.id, c.encrypted_secret, res[0], res[1]):
                done += 1
            else:
                failed += 1
        self.tenant_providers.invalidate()
        return {"reencrypted": done, "already_current": skipped, "failed": failed}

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


def _output_chars(out: dict[str, Any]) -> int:
    n = 0
    for c in out.get("choices") or []:
        msg = c.get("message") or {}
        n += len(msg.get("content") or c.get("text") or "")
        for tc in msg.get("tool_calls") or []:
            n += len((tc.get("function") or {}).get("arguments") or "")
    return n


def _chunk_text(chunk: dict[str, Any]) -> list[str]:
    out = []
    for c in chunk.get("choices") or []:
        d = c.get("delta") or {}
        if d.get("content"):
            out.append(d["content"])
        elif c.get("text"):
            out.append(c["text"])
    return out


