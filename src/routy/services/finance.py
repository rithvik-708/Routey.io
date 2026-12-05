"""Budgets and cost accounting around one inference request.

    prepare()  before execution: conservative cost upper bound, reservation against every budget
               scope (key, project, organization), hard-limit action (reject -> 402 | downgrade).
    settle()   after execution (background task): actual cost from provider usage x the price
               effective at request time, or an *estimated* cost (flagged) when the provider reported
               no usage; baseline cost and savings (provider usage only); append-only ledger row.

Predicted/estimated amounts never enter ``cost_usd`` as if they were actual: the reservation is an
upper bound used only to hold budget, and estimated usage is labelled ``usage_source=estimated``.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any

from ..core.exceptions import GatewayError
from ..core.request_context import RequestContext
from ..core.request_validator import AnyRequest, ChatCompletionRequest
from ..db.finance import BudgetExceeded, BudgetScope, FinanceRepository, Reservation, SoftLimitEvent
from ..db.tenancy import TenancyRepository, TenantScope
from ..registry.models import ModelRegistry
from ..registry.schemas import ModelConfig, PriceVersion
from ..routing.base import RoutingContext, RoutingDecision, SkippedCandidate
from ..routing.static_router import capability_gap

log = logging.getLogger(__name__)

CHARS_PER_TOKEN_ESTIMATE = 4.0       # usage estimate when the provider reports none (flagged)


def _priced(p: PriceVersion | None) -> bool:
    return p is not None and p.input_per_1m_tokens is not None and p.output_per_1m_tokens is not None


def cost_of(price: PriceVersion | None, input_tokens: int | None, output_tokens: int | None) -> float | None:
    if not _priced(price) or input_tokens is None or output_tokens is None:
        return None
    assert price is not None and price.input_per_1m_tokens is not None and price.output_per_1m_tokens is not None
    return (input_tokens * price.input_per_1m_tokens + output_tokens * price.output_per_1m_tokens) / 1e6


def input_token_upper_bound(body: AnyRequest) -> int:
    """Conservative: UTF-8 bytes / 2 (tokens are >= ~2 bytes for virtually all tokenizers and
    scripts) plus per-message overhead. Never used as actual usage."""
    if isinstance(body, ChatCompletionRequest):
        text = body.model_dump_json(include={"messages", "tools", "response_format"}, exclude_none=True)
        n_msgs = len(body.messages)
    else:
        text = body.model_dump_json(include={"prompt"}, exclude_none=True)
        n_msgs = 1
    return len(text.encode("utf-8")) // 2 + 8 * n_msgs + 16


def output_token_cap(body: AnyRequest, model: ModelConfig, default_cap: int) -> int:
    req = getattr(body, "max_completion_tokens", None) or getattr(body, "max_tokens", None)
    caps = [c for c in (req, model.metadata.max_output_tokens) if c]
    return int(min(caps)) if caps else default_cap


@dataclass
class FinanceHandle:
    org_id: str
    project_id: str | None
    key_id: str | None
    reservation: Reservation | None = None
    baseline_model: str | None = None
    downgraded: bool = False
    budgets: list[BudgetScope] = field(default_factory=list)


@dataclass
class _Limits:
    budgets: list[BudgetScope]
    baseline_model: str | None
    expires: float


class FinanceService:
    def __init__(self, repo: FinanceRepository, tenancy: TenancyRepository, registry: ModelRegistry, *,
                 default_output_cap: int = 4096, reservation_ttl_s: float = 900.0, cache_ttl: float = 30.0,
                 metrics: Any = None, clock: Callable[[], float] = time.monotonic):
        self.repo = repo
        self.tenancy = tenancy
        self.registry = registry
        self.default_output_cap = default_output_cap
        self.reservation_ttl_s = reservation_ttl_s
        self.cache_ttl = cache_ttl
        self.metrics = metrics
        self._clock = clock
        self._cache: dict[tuple[str, str | None], _Limits] = {}
        self._tasks: set[asyncio.Task[None]] = set()

    def invalidate(self) -> None:
        self._cache.clear()

    async def _project_org_limits(self, org_id: str, project_id: str | None) -> _Limits:
        ck = (org_id, project_id)
        hit = self._cache.get(ck)
        now = self._clock()
        if hit is not None and hit.expires > now:
            return hit
        budgets: list[BudgetScope] = []
        baseline = None
        org = await self.tenancy.get_org(org_id)
        if org is not None and org.monthly_budget_usd is not None:
            budgets.append(BudgetScope("org", org_id, org.monthly_budget_usd, org.budget_action or "reject"))
        if project_id is not None:
            prj = await self.tenancy.get_project(TenantScope(org_id), project_id)
            if prj is not None:
                baseline = prj.baseline_model
                if prj.monthly_budget_usd is not None:
                    budgets.append(BudgetScope("project", project_id, prj.monthly_budget_usd,
                                               prj.budget_action or "reject"))
        lim = _Limits(budgets, baseline, now + self.cache_ttl)
        self._cache[ck] = lim
        return lim

    def upper_bound(self, body: AnyRequest, model: ModelConfig, when: datetime) -> float | None:
        price = self.registry.price_at(model.id, when)
        return cost_of(price, input_token_upper_bound(body), output_token_cap(body, model, self.default_output_cap))

    # ------------------------------------------------------------------ prepare
    async def prepare(self, ctx: RequestContext, body: AnyRequest, decision: RoutingDecision,
                      rctx: RoutingContext) -> tuple[FinanceHandle, RoutingDecision]:
        assert ctx.org_id is not None
        lim = await self._project_org_limits(ctx.org_id, ctx.project_id)
        budgets = list(lim.budgets)
        if ctx.key_budget_usd is not None and ctx.api_key_id:
            budgets.insert(0, BudgetScope("key", ctx.api_key_id, ctx.key_budget_usd, ctx.key_budget_action or "reject"))
        handle = FinanceHandle(ctx.org_id, ctx.project_id, ctx.api_key_id, baseline_model=lim.baseline_model,
                               budgets=budgets)
        if not budgets:
            return handle, decision

        decision = self._drop_unpriced_fallbacks(body, decision, ctx.started_at)
        amount = max(self.upper_bound(body, m, ctx.started_at) or 0.0 for m in decision.candidates)
        try:
            handle.reservation = await self.repo.reserve(ctx.org_id, budgets, amount, ctx.request_id,
                                                         self.reservation_ttl_s, ctx.started_at)
            return handle, decision
        except BudgetExceeded as e:
            exceeded = e.scope
        if exceeded.action == "downgrade":
            cheaper = self._cheapest(body, rctx, ctx.started_at, below=amount, allowed=self._policy_set(decision))
            if cheaper is not None:
                model, bound = cheaper
                try:
                    handle.reservation = await self.repo.reserve(ctx.org_id, budgets, bound, ctx.request_id,
                                                                 self.reservation_ttl_s, ctx.started_at)
                except BudgetExceeded:
                    pass
                else:
                    handle.downgraded = True
                    if self.metrics is not None:
                        self.metrics.budget_downgrades.labels(exceeded.scope_type).inc()
                    reason = (f"budget downgrade: {exceeded.scope_type} budget cannot cover "
                              f"'{decision.primary.id}'; cheapest capable model '{model.id}' selected")
                    return handle, replace(decision, primary=model, fallbacks=[], reason=reason,
                                           strategy=f"{decision.strategy}+budget_downgrade")
        if self.metrics is not None:
            self.metrics.budget_rejections.labels(exceeded.scope_type).inc()
        label = {"org": "organization", "project": "project", "key": "API key"}[exceeded.scope_type]
        raise GatewayError(402, f"The {label} budget for this period is exhausted "
                                f"(limit ${exceeded.limit_usd:.4f}). Raise the budget or wait for the next period.",
                           code="budget_exceeded", error_type="insufficient_quota")

    def _drop_unpriced_fallbacks(self, body: AnyRequest, d: RoutingDecision, when: datetime) -> RoutingDecision:
        if self.upper_bound(body, d.primary, when) is None:
            raise GatewayError(402, f"The model '{d.primary.id}' has no price configured, so the budget on "
                                    "this key/project/organization cannot be enforced for it.",
                               code="budget_unpriced_model", error_type="insufficient_quota")
        keep, skipped = [], list(d.skipped)
        for m in d.fallbacks:
            if self.upper_bound(body, m, when) is None:
                skipped.append(SkippedCandidate(m.id, "no price (budget enforced)"))
            else:
                keep.append(m)
        return replace(d, fallbacks=keep, skipped=skipped)

    @staticmethod
    def _policy_set(d: RoutingDecision) -> set[str] | None:
        """Models a learned policy allows (scored and not excluded by a hard limit); None: no restriction."""
        if not d.estimates:
            return None
        dropped = {s.model_id for s in d.skipped}
        return {e.model_id for e in d.estimates if e.model_id not in dropped}

    def _cheapest(self, body: AnyRequest, rctx: RoutingContext, when: datetime, below: float,
                  allowed: set[str] | None = None) -> tuple[ModelConfig, float] | None:
        best: tuple[ModelConfig, float] | None = None
        for m in self.registry.available(rctx.provider_usable):
            if allowed is not None and m.id not in allowed:
                continue
            if capability_gap(m, rctx) is not None:
                continue
            b = self.upper_bound(body, m, when)
            if b is None or b >= below:
                continue
            if best is None or b < best[1]:
                best = (m, b)
        return best

    # ------------------------------------------------------------------- settle
    def ledger_entry(self, handle: FinanceHandle, rec: Any, model: ModelConfig | None, output_chars: int | None,
                     key_source: str | None) -> dict[str, Any]:
        when: datetime = rec.created_at
        entry: dict[str, Any] = {
            "request_id": rec.request_id, "created_at": when, "organization_id": handle.org_id,
            "project_id": handle.project_id, "api_key_id": handle.key_id, "model_id": model.id if model else None,
            "provider_id": rec.provider_id, "key_source": key_source, "status": rec.status,
            "reserved_usd": handle.reservation.amount_usd if handle.reservation else None,
            "budget_downgraded": handle.downgraded, "cached": False, "usage_source": "none",
            "baseline_model": handle.baseline_model,
        }
        if model is None:
            return {**entry, "cost_usd": 0.0}
        price = self.registry.price_at(model.id, when)
        if price is not None:
            entry.update(price_input_per_1m=price.input_per_1m_tokens, price_output_per_1m=price.output_per_1m_tokens,
                         price_effective_from=price.effective_from, price_notional=price.notional)
        if rec.usage_source == "provider" and rec.input_tokens is not None and rec.output_tokens is not None:
            tin, tout, source = rec.input_tokens, rec.output_tokens, "provider"
        elif output_chars is not None and rec.status in ("success", "stream_error", "client_disconnected"):
            tin = int(round((rec.features.get("input_chars") or 0) / CHARS_PER_TOKEN_ESTIMATE))
            tout = int(round(output_chars / CHARS_PER_TOKEN_ESTIMATE))
            source = "estimated"
        else:
            return {**entry, "cost_usd": 0.0}
        cost = cost_of(price, tin, tout)
        entry.update(input_tokens=tin, output_tokens=tout, usage_source=source, cost_usd=cost)
        if source == "provider" and cost is not None and handle.baseline_model:
            base_price = self.registry.price_at(handle.baseline_model, when)
            baseline = cost_of(base_price, tin, tout)
            if baseline is not None and baseline > 0:
                entry.update(baseline_cost_usd=baseline, savings_usd=baseline - cost)
        return entry

    def settle_later(self, handle: FinanceHandle, entry: dict[str, Any]) -> None:
        task = asyncio.create_task(self._settle(handle, entry))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _settle(self, handle: FinanceHandle, entry: dict[str, Any]) -> None:
        try:
            events = await self.repo.settle(handle.reservation, entry)
        except Exception:
            log.exception("ledger settlement failed (the hold expires and is charged conservatively)",
                          extra={"telemetry_request_id": entry.get("request_id")})
            if self.metrics is not None:
                self.metrics.ledger_failures.inc()
            return
        if self.metrics is not None and entry.get("cost_usd"):
            self.metrics.cost_usd.labels(entry.get("model_id") or "", entry.get("usage_source")).inc(entry["cost_usd"])
            if entry.get("savings_usd") is not None:
                self.metrics.savings_usd.inc(entry["savings_usd"])
        for ev in events:
            await self._soft_limit(ev)

    async def _soft_limit(self, ev: SoftLimitEvent) -> None:
        log.warning("budget soft limit reached", extra={"org_id": ev.organization_id, "scope": ev.scope_type,
                                                        "scope_id": ev.scope_id, "spent_usd": round(ev.spent_usd, 6),
                                                        "limit_usd": ev.limit_usd})
        if self.metrics is not None:
            self.metrics.budget_soft_limits.labels(ev.scope_type).inc()
        await self.tenancy.record_audit(TenantScope(ev.organization_id), "system", "budget.soft_limit",
                                        ev.scope_type, ev.scope_id,
                                        {"period": ev.period, "spent_usd": round(ev.spent_usd, 6),
                                         "limit_usd": ev.limit_usd, "ratio": 0.8})

    async def flush(self) -> None:
        if self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)

    async def sweep(self) -> int:
        return await self.repo.expire_stale(datetime.now(UTC))
