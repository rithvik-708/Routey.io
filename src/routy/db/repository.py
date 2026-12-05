"""Asynchronous data access for the gateway's registry state and telemetry (SQLAlchemy asyncio)."""

from __future__ import annotations

import math
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import case, func, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from ..registry.schemas import (
    Capabilities,
    ModelConfig,
    ModelMetadata,
    PriceVersion,
    ProviderConfig,
    RoutyConfig,
)
from ..telemetry.usage import TelemetryRecord
from .engine import make_async_session_factory
from .models import (
    InferenceRequestRow,
    ModelPriceRow,
    ModelRow,
    ProviderRow,
    RequestBodyRow,
    RoutingExecutionRow,
)
from .tenancy import TenantScope


def _now() -> datetime:
    return datetime.now(UTC)


def _aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def percentile(values: list[float], q: float) -> float | None:
    """Linear-interpolated percentile (same definition as numpy's default)."""
    if not values:
        return None
    s = sorted(values)
    pos = (len(s) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


class Repository:
    def __init__(self, engine: AsyncEngine):
        self.engine = engine
        self.sessions: async_sessionmaker[AsyncSession] = make_async_session_factory(engine)

    # ============================================================ registry state
    async def sync_config(self, cfg: RoutyConfig) -> None:
        """Upsert config-sourced providers/models/prices. Admin-created rows and admin overrides
        (``admin_enabled``, admin price versions) are preserved."""
        now = _now()
        async with self.sessions.begin() as s:
            for p in cfg.providers:
                row = await s.get(ProviderRow, p.id)
                data = p.model_dump(mode="json")
                if row is None:
                    s.add(ProviderRow(id=p.id, provider_type=p.type.value, base_url=p.base_url,
                                      api_key_env=p.api_key_env, enabled=p.enabled, config=data,
                                      source="config", created_at=now, updated_at=now))
                elif row.source == "config":
                    row.provider_type, row.base_url, row.api_key_env = p.type.value, p.base_url, p.api_key_env
                    row.enabled, row.config, row.updated_at = p.enabled, data, now
            await s.flush()
            for m in cfg.models:
                mrow = await s.get(ModelRow, m.id)
                if mrow is None:
                    s.add(ModelRow(id=m.id, provider_id=m.provider, provider_model_id=m.provider_model_id,
                                   enabled=m.enabled, capabilities=m.capabilities.model_dump(),
                                   model_metadata=m.metadata.model_dump(mode="json"), fallbacks=list(m.fallbacks),
                                   source="config", created_at=now, updated_at=now))
                elif mrow.source == "config":
                    mrow.provider_id, mrow.provider_model_id, mrow.enabled = m.provider, m.provider_model_id, m.enabled
                    mrow.capabilities = m.capabilities.model_dump()
                    mrow.model_metadata = m.metadata.model_dump(mode="json")
                    mrow.fallbacks, mrow.updated_at = list(m.fallbacks), now
            await s.flush()
            for m in cfg.models:
                for price in m.pricing:
                    await self._upsert_price(s, m.id, price, origin="config")

    async def _upsert_price(self, s: AsyncSession, model_id: str, p: PriceVersion, origin: str) -> None:
        row = await s.scalar(select(ModelPriceRow).where(ModelPriceRow.model_id == model_id,
                                                   ModelPriceRow.effective_from == p.effective_from))
        if row is None:
            s.add(ModelPriceRow(model_id=model_id, input_per_1m=p.input_per_1m_tokens,
                                output_per_1m=p.output_per_1m_tokens, currency=p.currency,
                                effective_from=p.effective_from, source=p.source, notional=p.notional,
                                origin=origin, created_at=_now()))
        elif row.origin == origin and origin in ("config", "sync"):
            row.input_per_1m, row.output_per_1m = p.input_per_1m_tokens, p.output_per_1m_tokens
            row.source, row.notional = p.source, p.notional
        elif origin == "admin":
            raise ValueError(f"a price version effective {p.effective_from} already exists for {model_id}")

    async def load_state(self, cfg: RoutyConfig) -> tuple[list[ProviderConfig], list[ModelConfig]]:
        """Effective providers and models: the current config plus admin-created rows, with admin
        enable/disable overrides and all stored price versions applied."""
        cfg_providers = {p.id: p for p in cfg.providers}
        cfg_models = {m.id: m for m in cfg.models}
        async with self.sessions() as s:
            providers = list(cfg.providers)
            for row in await s.scalars(select(ProviderRow).where(ProviderRow.source == "admin")):
                if row.id not in cfg_providers:
                    providers.append(ProviderConfig(**{**row.config, "source": "admin"}))
            prices: dict[str, list[PriceVersion]] = {}
            for pr in await s.scalars(select(ModelPriceRow).order_by(ModelPriceRow.effective_from)):
                prices.setdefault(pr.model_id, []).append(PriceVersion(
                    input_per_1m_tokens=pr.input_per_1m, output_per_1m_tokens=pr.output_per_1m,
                    effective_from=pr.effective_from, source=pr.source, notional=pr.notional))
            models: list[ModelConfig] = []
            for mrow in await s.scalars(select(ModelRow)):
                base: ModelConfig | None
                if mrow.source == "config":
                    base = cfg_models.get(mrow.id)
                    if base is None:
                        continue  # removed from config
                else:
                    base = ModelConfig(id=mrow.id, provider=mrow.provider_id, provider_model_id=mrow.provider_model_id,
                                       enabled=mrow.enabled, capabilities=Capabilities(**mrow.capabilities),
                                       metadata=ModelMetadata(**mrow.model_metadata), fallbacks=mrow.fallbacks,
                                       source="admin")
                update: dict[str, Any] = {"pricing": prices.get(mrow.id, list(base.pricing))}
                if mrow.admin_enabled is not None:
                    update["enabled"] = mrow.admin_enabled
                models.append(base.model_copy(update=update))
            # Config models not yet persisted (should not happen after sync_config) keep config values.
            have = {m.id for m in models}
            models.extend(m for m in cfg.models if m.id not in have)
        return providers, models

    async def save_provider(self, p: ProviderConfig) -> None:
        now = _now()
        async with self.sessions.begin() as s:
            if await s.get(ProviderRow, p.id) is not None:
                raise ValueError(f"provider {p.id!r} already exists")
            s.add(ProviderRow(id=p.id, provider_type=p.type.value, base_url=p.base_url, api_key_env=p.api_key_env,
                              enabled=p.enabled, config=p.model_dump(mode="json"), source="admin",
                              created_at=now, updated_at=now))

    async def save_model(self, m: ModelConfig) -> None:
        now = _now()
        async with self.sessions.begin() as s:
            if await s.get(ModelRow, m.id) is not None:
                raise ValueError(f"model {m.id!r} already exists")
            s.add(ModelRow(id=m.id, provider_id=m.provider, provider_model_id=m.provider_model_id, enabled=m.enabled,
                           capabilities=m.capabilities.model_dump(), model_metadata=m.metadata.model_dump(mode="json"),
                           fallbacks=list(m.fallbacks), source="admin", created_at=now, updated_at=now))
            await s.flush()
            for p in m.pricing:
                await self._upsert_price(s, m.id, p, origin="admin")

    async def set_model_enabled(self, model_id: str, enabled: bool) -> None:
        async with self.sessions.begin() as s:
            row = await s.get(ModelRow, model_id)
            if row is None:
                raise KeyError(model_id)
            if row.source == "admin":
                row.enabled = enabled
            else:
                row.admin_enabled = enabled
            row.updated_at = _now()

    async def add_price(self, model_id: str, p: PriceVersion) -> None:
        async with self.sessions.begin() as s:
            if await s.get(ModelRow, model_id) is None:
                raise KeyError(model_id)
            await self._upsert_price(s, model_id, p, origin="admin")

    async def price_origin(self, model_id: str, when: datetime) -> str | None:
        """Origin (config | admin | sync) of the price version in effect at ``when``."""
        async with self.sessions() as s:
            return await s.scalar(select(ModelPriceRow.origin).where(
                ModelPriceRow.model_id == model_id, ModelPriceRow.effective_from <= when.date())
                .order_by(ModelPriceRow.effective_from.desc()).limit(1))

    async def add_synced_price(self, model_id: str, p: PriceVersion) -> bool:
        """Store a synced price version. Never replaces an admin-set version (returns False)."""
        async with self.sessions.begin() as s:
            row = await s.scalar(select(ModelPriceRow).where(ModelPriceRow.model_id == model_id,
                                                             ModelPriceRow.effective_from == p.effective_from))
            if row is not None and row.origin == "admin":
                return False
            await self._upsert_price(s, model_id, p, origin="sync")
            return True

    async def latency_samples(self, org_id: str | None, models: list[str], since: datetime,
                              limit: int = 20_000) -> list[tuple[str, int, float, datetime]]:
        """(model, output_tokens, latency_ms, created_at) of clean requests: successful, provider-reported
        usage, first attempt, no fallback. ``org_id`` None: all organizations."""
        R = InferenceRequestRow
        q = select(R.selected_model, R.output_tokens, R.latency_ms, R.created_at).where(
            R.status == "success", R.usage_source == "provider", R.retry_count == 0, R.fallback_used.is_(False),
            R.output_tokens.is_not(None), R.latency_ms.is_not(None), R.selected_model.in_(models),
            R.created_at >= since)
        if org_id is not None:
            q = q.where(R.organization_id == org_id)
        async with self.sessions() as s:
            rows = (await s.execute(q.order_by(R.created_at.desc()).limit(limit))).all()
        return [(str(r[0]), int(r[1] or 0), float(r[2] or 0.0), _aware(r[3])) for r in rows]

    # ================================================================ telemetry
    async def insert_records(self, records: Iterable[TelemetryRecord]) -> int:
        n = 0
        async with self.sessions.begin() as s:
            for r in records:
                f = r.features
                s.add(InferenceRequestRow(
                    request_id=r.request_id, created_at=r.created_at, endpoint=r.endpoint, api_key_id=r.api_key_id,
                    organization_id=r.organization_id, project_id=r.project_id,
                    requested_model=r.requested_model, routed_model=r.routed_model, selected_model=r.selected_model,
                    provider_id=r.provider_id, provider_model_id=r.provider_model_id, streaming=r.streaming,
                    status=r.status, http_status=r.http_status, error_type=r.error_type, finish_reason=r.finish_reason,
                    input_tokens=r.input_tokens, output_tokens=r.output_tokens, total_tokens=r.total_tokens,
                    reasoning_tokens=r.reasoning_tokens, cached_input_tokens=r.cached_input_tokens,
                    usage_source=r.usage_source, estimated_cost_usd=r.estimated_cost_usd,
                    price_input_per_1m=r.price_input_per_1m, price_output_per_1m=r.price_output_per_1m,
                    price_effective_from=r.price_effective_from, price_source=r.price_source,
                    price_notional=r.price_notional, latency_ms=r.latency_ms, ttft_ms=r.ttft_ms,
                    upstream_latency_ms=r.upstream_latency_ms, retry_count=r.retry_count,
                    fallback_used=r.fallback_used, n_messages=f.get("n_messages"), input_chars=f.get("input_chars"),
                    has_tools=f.get("has_tools"), has_images=f.get("has_images"), json_mode=f.get("json_mode"),
                    max_output_tokens=f.get("max_output_tokens"), temperature=f.get("temperature"),
                    tags=r.tags, ignored_params=r.ignored_params, policy=r.policy,
                    predicted_p_correct=r.predicted_p_correct, predicted_output_tokens=r.predicted_output_tokens,
                    predicted_latency_ms=r.predicted_latency_ms, predicted_cost_usd=r.predicted_cost_usd))
                await s.flush()
                s.add(RoutingExecutionRow(
                    request_id=r.request_id, routing_strategy=r.routing_strategy, router_version=r.router_version,
                    selection_reason=r.selection_reason, alias=r.alias, primary_model=r.routed_model,
                    attempted_models=list(dict.fromkeys(a["model_id"] for a in r.attempts if a.get("status") != "skipped")),
                    attempts=r.attempts, skipped_candidates=r.skipped_candidates, selected_model=r.selected_model,
                    execution_status=r.status, created_at=r.created_at, candidates=r.candidates,
                    pareto_set=r.pareto_set, routing_ms=r.routing_ms, fallback_reason=r.fallback_reason))
                if r.request_body is not None:
                    s.add(RequestBodyRow(request_id=r.request_id, request=r.request_body, response=r.response_body,
                                         created_at=r.created_at))
                n += 1
        return n

    async def summary(self, window_hours: float, sample_limit: int,
                      scope: TenantScope | None = None) -> dict[str, Any]:
        """Aggregates over the window; ``scope`` restricts to one organization (and project)."""
        since = _now() - timedelta(hours=window_hours)
        R = InferenceRequestRow
        win = _scoped(R.created_at >= since, scope)
        async with self.sessions() as s:
            agg = (await s.execute(select(
                func.count(R.id),
                func.sum(case((R.status == "success", 1), else_=0)),
                func.sum(case((R.fallback_used.is_(True), 1), else_=0)),
                func.coalesce(func.sum(R.retry_count), 0),
                func.sum(R.input_tokens), func.sum(R.output_tokens), func.sum(R.total_tokens),
                func.sum(case((R.usage_source == "provider", 1), else_=0)),
                func.sum(R.estimated_cost_usd),
                func.sum(case((R.estimated_cost_usd.is_not(None), 1), else_=0)),
                func.sum(case((R.price_notional.is_(True), 1), else_=0)),
                func.avg(R.latency_ms), func.avg(R.ttft_ms),
            ).where(*win))).one()
            total, ok, fb, retries, tin, tout, ttot, with_usage, cost, with_cost, notional, avg_lat, avg_ttft = agg
            total = int(total or 0)

            async def dist(col):
                rows = (await s.execute(select(col, func.count(R.id)).where(*win, col.is_not(None))
                                 .group_by(col).order_by(func.count(R.id).desc()))).all()
                return {k: int(v) for k, v in rows}

            lat_q = (select(R.latency_ms).where(*win, R.status == "success", R.latency_ms.is_not(None))
                     .order_by(R.created_at.desc()).limit(sample_limit))
            ttft_q = (select(R.ttft_ms).where(*win, R.ttft_ms.is_not(None))
                      .order_by(R.created_at.desc()).limit(sample_limit))
            lat = [float(v) for (v,) in await s.execute(lat_q) if v is not None]
            ttft = [float(v) for (v,) in await s.execute(ttft_q) if v is not None]
            status_dist = await dist(R.status)
            error_dist = await dist(R.error_type)
            provider_dist = await dist(R.provider_id)
            model_dist = await dist(R.selected_model)
            requested_dist = await dist(R.requested_model)
            per_model = []
            for row in (await s.execute(select(R.selected_model, func.count(R.id),
                                        func.sum(case((R.status == "success", 1), else_=0)),
                                        func.avg(R.latency_ms), func.sum(R.total_tokens), func.sum(R.estimated_cost_usd))
                                 .where(*win, R.selected_model.is_not(None))
                                 .group_by(R.selected_model))).all():
                m, n, okm, lm, tk, cm = row
                per_model.append({"model": m, "requests": int(n), "success": int(okm or 0),
                                  "avg_latency_ms": _r(lm), "total_tokens": int(tk) if tk is not None else None,
                                  "estimated_cost_usd": _r(cm, 8)})
        return {
            "window_hours": window_hours, "since": since.isoformat(), "generated_at": _now().isoformat(),
            "requests": {"total": total, "successful": int(ok or 0), "failed": total - int(ok or 0),
                         "success_rate": (int(ok or 0) / total) if total else None, "by_status": status_dist,
                         "errors_by_type": error_dist},
            "tokens": {"input": _i(tin), "output": _i(tout), "total": _i(ttot),
                       "requests_with_provider_usage": int(with_usage or 0),
                       "note": "Only provider-reported usage is counted; requests without usage are excluded."},
            "cost": {"estimated_usd": _r(cost, 8) if with_cost else None, "requests_with_cost": int(with_cost or 0),
                     "coverage": (int(with_cost or 0) / total) if total else None,
                     "requests_priced_with_notional_prices": int(notional or 0),
                     "note": "Estimated from configured pricing and provider-reported usage."},
            "latency_ms": {"mean": _r(avg_lat), "p50": _r(percentile(lat, 0.5)), "p95": _r(percentile(lat, 0.95)),
                           "sample_size": len(lat), "sample_limit": sample_limit, "successful_requests_only": True},
            "time_to_first_token_ms": {"mean": _r(avg_ttft), "p50": _r(percentile(ttft, 0.5)),
                                       "p95": _r(percentile(ttft, 0.95)), "sample_size": len(ttft),
                                       "streaming_requests_only": True},
            "retries": {"total": int(retries or 0)},
            "fallbacks": {"count": int(fb or 0), "rate": (int(fb or 0) / total) if total else None},
            "distribution": {"provider": provider_dist, "model": model_dist, "requested_model": requested_dist},
            "per_model": sorted(per_model, key=lambda x: -x["requests"]),
        }

    async def recent(self, limit: int, scope: TenantScope | None = None,
                     request_id: str | None = None) -> list[dict[str, Any]]:
        R = InferenceRequestRow
        E = RoutingExecutionRow
        cond = _scoped(None, scope)
        if request_id is not None:
            cond.append(R.request_id == request_id)
        async with self.sessions() as s:
            rows = (await s.execute(select(R, E).join(E, E.request_id == R.request_id, isouter=True).where(*cond)
                             .order_by(R.created_at.desc(), R.id.desc()).limit(limit))).all()
            out = []
            for r, e in rows:
                out.append({
                    "request_id": r.request_id, "timestamp": _aware(r.created_at).isoformat(), "endpoint": r.endpoint,
                    "organization_id": r.organization_id, "project_id": r.project_id, "api_key_id": r.api_key_id,
                    "requested_model": r.requested_model, "routed_model": r.routed_model,
                    "selected_model": r.selected_model, "provider": r.provider_id, "streaming": r.streaming,
                    "status": r.status, "http_status": r.http_status, "error_type": r.error_type,
                    "finish_reason": r.finish_reason, "input_tokens": r.input_tokens, "output_tokens": r.output_tokens,
                    "total_tokens": r.total_tokens, "usage_source": r.usage_source,
                    "estimated_cost": r.estimated_cost_usd, "price_notional": r.price_notional,
                    "latency_ms": r.latency_ms, "time_to_first_token_ms": r.ttft_ms, "retry_count": r.retry_count,
                    "fallback_used": r.fallback_used, "tags": r.tags,
                    "policy": r.policy, "predicted": _predicted(r),
                    "routing": None if e is None else {"strategy": e.routing_strategy, "reason": e.selection_reason,
                                                       "router_version": e.router_version,
                                                       "attempts": e.attempts, "skipped": e.skipped_candidates,
                                                       "candidates": e.candidates, "pareto": e.pareto_set,
                                                       "routing_ms": e.routing_ms,
                                                       "fallback_reason": e.fallback_reason},
                })
        return out


def _predicted(r: InferenceRequestRow) -> dict[str, Any] | None:
    if r.predicted_p_correct is None and r.predicted_cost_usd is None:
        return None
    return {"p_correct": r.predicted_p_correct, "output_tokens": r.predicted_output_tokens,
            "latency_ms": r.predicted_latency_ms, "cost_usd": r.predicted_cost_usd}


def _scoped(base: Any, scope: TenantScope | None) -> list[Any]:
    R = InferenceRequestRow
    conds = [] if base is None else [base]
    if scope is not None:
        conds.append(R.organization_id == scope.org_id)
        if scope.project_id is not None:
            conds.append(R.project_id == scope.project_id)
    return conds


def _r(v: Any, nd: int = 2) -> float | None:
    return None if v is None else round(float(v), nd)


def _i(v: Any) -> int | None:
    return None if v is None else int(v)
