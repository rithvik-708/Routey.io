"""LearnedRouter: Fused MF + FLARE selection for virtual policy models; explicit models stay pinned.

    "model": "routy/balance" | "routy/efficient" | "routy/acc"   -> learned selection
    "model": "<project policy alias>"                            -> learned selection with that policy
    "model": "<provider>/<model>" or a config alias              -> StaticRouter (Phase 1 behaviour)

Candidates are the router artifact's scored models that are routable here: registered, enabled,
usable by the caller's organization (BYOK / platform keys), capable of the request (tools, vision,
streaming...), allowed by the policy, and not excluded. No LLM is ever called to route.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np

from ..core.exceptions import GatewayError, InvalidRequestError
from ..core.request_validator import ChatCompletionRequest, CompletionRequest
from ..registry.models import ModelRegistry
from ..registry.schemas import ModelConfig
from .base import BaseRouter, CandidateEstimate, RoutingContext, RoutingDecision, SkippedCandidate
from .learned.artifact import LatencyFit, RouterArtifact
from .learned.policies import MODES, RoutingParams, select
from .learned.predictor import FusedPredictor, OnnxEncoder, Predictions
from .static_router import StaticRouter, capability_gap

log = logging.getLogger(__name__)

VIRTUAL_MODELS = {f"routy/{m}": m for m in MODES}
AUTO_MODEL = "routy/auto"            # the project's default_policy (balance if unset)
PROJECT_DEFAULTS = "__project__"     # alias of the Policy carrying project-level defaults


@dataclass(frozen=True)
class Policy:
    """Effective routing policy for one request."""

    mode: str
    alias: str
    accuracy_threshold: float | None = None
    candidates: tuple[str, ...] | None = None
    excluded: tuple[str, ...] = ()
    max_cost_usd: float | None = None
    max_latency_ms: float | None = None
    fallback: str = "relax"
    escalation_model: str | None = None


PolicyLookup = Callable[[RoutingContext], Awaitable[Policy | None]]
LatencyLookup = Callable[[str | None, str], Awaitable[dict[str, LatencyFit]]]   # (org_id, router_version)


def _text_parts(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts = []
    for p in content:
        if isinstance(p, dict):
            if p.get("type") == "text":
                parts.append(p.get("text") or "")
        elif getattr(p, "type", None) == "text":
            parts.append(getattr(p, "text", "") or "")
    return "\n".join(parts)


def query_texts(req: Any) -> tuple[str, str]:
    """(routing text, full text). The router was trained on single prompts, so it scores the last
    user message; the full conversation is used for the input side of the cost estimate."""
    if isinstance(req, CompletionRequest):
        prompt = req.prompt if isinstance(req.prompt, str) else "\n".join(map(str, req.prompt))
        return prompt, prompt
    assert isinstance(req, ChatCompletionRequest)
    texts = [_text_parts(m.content) for m in req.messages]
    last_user = next((_text_parts(m.content) for m in reversed(req.messages) if m.role == "user"), "")
    return last_user or (texts[-1] if texts else ""), "\n".join(t for t in texts if t)


@dataclass
class LearnedEngine:
    artifact: RouterArtifact
    encoder: OnnxEncoder
    predictor: FusedPredictor

    @classmethod
    def load(cls, path: str, threads: int = 2) -> LearnedEngine:
        art = RouterArtifact.load(path)
        return cls(art, OnnxEncoder(art, threads=threads), FusedPredictor(art))

    @property
    def version(self) -> str:
        return self.artifact.version

    def predict(self, text: str, full_text: str, prices: dict[str, tuple[float, float]] | None,
                latency_fits: dict[str, LatencyFit] | None = None) -> Predictions:
        """``latency_fits``: recalibrated per-model fits (from production telemetry) that replace the
        artifact's for this call; the artifact itself is never modified."""
        emb = self.encoder.encode(text)
        ref = float(self.encoder.count_tokens(text))
        total = float(self.encoder.count_tokens(full_text)) if full_text != text else ref
        out = self.predictor.predict(emb, ref, total, prices)
        if latency_fits:
            for i, m in enumerate(out.models):
                fit = latency_fits.get(m)
                if fit is not None:
                    out.latency_s[i] = float(fit.predict(np.array([out.length[i]]))[0])
        return out


class LearnedRouter(BaseRouter):
    name = "learned"

    def __init__(self, registry: ModelRegistry, static: StaticRouter, engine: LearnedEngine | None,
                 policy_lookup: PolicyLookup | None = None, metrics: Any = None,
                 latency_lookup: LatencyLookup | None = None):
        self.latency_lookup = latency_lookup
        self.registry = registry
        self.static = static
        self.engine = engine
        self.policy_lookup = policy_lookup
        self.metrics = metrics

    @property
    def version(self) -> str | None:
        return self.engine.version if self.engine else None

    async def resolve_policy(self, ctx: RoutingContext) -> Policy | None:
        requested = ctx.requested_model
        if requested in VIRTUAL_MODELS or requested == AUTO_MODEL:
            proj = await self.policy_lookup(ctx) if self.policy_lookup is not None else None
            mode = VIRTUAL_MODELS.get(requested) or (proj.mode if proj is not None else "balance")
            esc = proj.escalation_model if proj is not None else None
            return Policy(mode=mode, alias=requested, escalation_model=esc, fallback="escalate" if esc else "relax")
        if self.policy_lookup is not None and "/" not in requested and self.registry.alias(requested) is None:
            p = await self.policy_lookup(ctx)
            if p is not None and p.alias != PROJECT_DEFAULTS:
                return p
        return None

    async def select_model(self, ctx: RoutingContext) -> RoutingDecision:
        policy = await self.resolve_policy(ctx)
        if policy is None:
            return await self.static.select_model(ctx)
        if self.engine is None:
            raise GatewayError(503, "Learned routing is not available on this gateway (no router artifact loaded). "
                                    "Request an explicit model instead.", code="router_unavailable")
        return await self.decide(ctx, policy)

    def candidates(self, ctx: RoutingContext, policy: Policy) -> tuple[list[ModelConfig], list[SkippedCandidate]]:
        assert self.engine is not None
        keep: list[ModelConfig] = []
        skipped: list[SkippedCandidate] = []
        allowed = set(policy.candidates) if policy.candidates is not None else None
        for mid in self.engine.artifact.models:
            m = self.registry.find(mid)
            if m is None:
                skipped.append(SkippedCandidate(mid, "not registered on this gateway"))
            elif allowed is not None and mid not in allowed:
                skipped.append(SkippedCandidate(mid, "not in policy candidates"))
            elif mid in policy.excluded:
                skipped.append(SkippedCandidate(mid, "excluded by policy"))
            elif not self.registry.is_available(mid, ctx.provider_usable):
                skipped.append(SkippedCandidate(mid, "unavailable"))
            elif (gap := capability_gap(m, ctx)) is not None:
                skipped.append(SkippedCandidate(mid, gap))
            else:
                keep.append(m)
        return keep, skipped

    async def decide(self, ctx: RoutingContext, policy: Policy) -> RoutingDecision:
        assert self.engine is not None
        t0 = time.perf_counter()
        cands, skipped = self.candidates(ctx, policy)
        if not cands:
            raise InvalidRequestError(f"No routable model for policy '{policy.alias}' can serve this request "
                                      f"({'; '.join(f'{s.model_id}: {s.reason}' for s in skipped) or 'no candidates'}).",
                                      param="model", code="no_routable_candidate")
        now = datetime.now(UTC)
        prices: dict[str, tuple[float, float]] = {}
        price_source: dict[str, str] = {}
        for m in self.engine.artifact.models:
            pv = self.registry.price_at(m, now) if m in self.registry else None
            if pv is not None and pv.input_per_1m_tokens is not None and pv.output_per_1m_tokens is not None:
                prices[m] = (pv.input_per_1m_tokens, pv.output_per_1m_tokens)
                price_source[m] = "registry"
            elif m in self.engine.artifact.training_prices:
                prices[m] = self.engine.artifact.training_prices[m]
                price_source[m] = "router_training_snapshot"
        text, full = query_texts(ctx.request)
        fits = await self.latency_lookup(ctx.org_id, self.engine.version) if self.latency_lookup else None
        out = await asyncio.to_thread(self.engine.predict, text, full, prices, fits)
        col = {m: i for i, m in enumerate(out.models)}
        idx = [int(col[m.id]) for m in cands]
        ids = [m.id for m in cands]
        p, lat, cost, length = (out.p_correct[idx], out.latency_s[idx], out.cost_usd[idx], out.length[idx])

        # Hard constraints (policy): drop candidates predicted to exceed them.
        hard = np.ones(len(ids), dtype=bool)
        if policy.max_cost_usd is not None:
            hard &= cost <= policy.max_cost_usd
        if policy.max_latency_ms is not None:
            hard &= lat * 1000 <= policy.max_latency_ms
        if not hard.any():
            raise InvalidRequestError(f"No candidate is predicted to satisfy policy '{policy.alias}' limits "
                                      "(max_cost_usd / max_latency_ms).", param="model", code="no_routable_candidate")
        for jj in np.where(~hard)[0].tolist():
            skipped.append(SkippedCandidate(ids[jj], "predicted to exceed policy cost/latency limit"))
        keep = np.where(hard)[0]
        ids_k = [ids[j] for j in keep]
        params = RoutingParams(**{**self.engine.artifact.params.__dict__})
        if policy.accuracy_threshold is not None:
            params.tau = policy.accuracy_threshold
        params.fallback = policy.fallback
        params.escalation_model = policy.escalation_model
        d = select(policy.mode, p[keep], lat[keep], cost[keep], self.engine.artifact.normalizer, params, ids_k)
        primary = self.registry.get(ids_k[d.index])
        reason = f"learned/{policy.mode}: predicted best trade-off among {len(ids_k)} candidates"
        fallback_reason = d.fallback_reason
        if d.fallback_used and policy.fallback == "escalate" and policy.escalation_model \
                and policy.escalation_model not in ids_k:
            esc = self.registry.find(policy.escalation_model)
            if esc is not None and self.registry.is_available(esc.id, ctx.provider_usable) \
                    and capability_gap(esc, ctx) is None:
                primary = esc
                fallback_reason = (f"no candidate with p>={params.tau}; escalated to {esc.id} "
                                   "(escalation model, not scored by the router)")
        if fallback_reason:
            reason += f"; {fallback_reason}"

        # Fallbacks: remaining eligible candidates by score, then the rest by predicted accuracy.
        scores = np.asarray(d.scores) if d.scores else -p[keep]
        eligible = [j for j in sorted(d.eligible, key=lambda j: scores[j]) if ids_k[j] != primary.id]
        rest = [j for j in sorted(range(len(ids_k)), key=lambda j: -p[keep][j])
                if j not in eligible and ids_k[j] != primary.id]
        fpol = self.registry.fallback_policy
        opts = ctx.options
        fallback_enabled = fpol.enabled and not (opts is not None and opts.fallback is False)
        fallbacks = [self.registry.get(ids_k[j]) for j in (eligible + rest)][:fpol.max_fallbacks]

        pareto_ids = {ids_k[j] for j in d.pareto}
        estimates = []
        for j, mid in enumerate(ids):
            estimates.append(CandidateEstimate(
                model_id=mid, p_correct=round(float(p[j]), 6), expected_output_tokens=round(float(length[j]), 1),
                estimated_cost_usd=float(cost[j]), expected_latency_ms=round(float(lat[j]) * 1000, 1),
                source=f"router-{self.engine.version} (price: {price_source.get(mid, 'unknown')})"))
        routing_ms = round((time.perf_counter() - t0) * 1000, 2)
        if self.metrics is not None:
            self.metrics.routing_seconds.labels(policy.mode).observe(routing_ms / 1000)
            if fallback_reason:
                self.metrics.routing_low_confidence.labels(policy.mode).inc()
        decision = RoutingDecision(primary=primary, fallbacks=fallbacks if fallback_enabled else [],
                                   strategy=f"learned:{policy.mode}", reason=reason, alias=policy.alias,
                                   estimates=estimates, skipped=skipped, router_version=self.engine.version,
                                   fallback_enabled=fallback_enabled)
        decision.extra = {"policy": policy.mode, "pareto": sorted(pareto_ids), "routing_ms": routing_ms,
                          "fallback_reason": fallback_reason}
        return decision

    async def shadow(self, ctx: RoutingContext, policy_mode: str = "balance") -> RoutingDecision | None:
        """Prediction for a pinned request (shadow mode). Never raises; never executes anything."""
        if self.engine is None:
            return None
        try:
            return await self.decide(ctx, Policy(mode=policy_mode, alias=f"routy/{policy_mode}"))
        except Exception:
            log.debug("shadow prediction skipped", exc_info=True)
            return None
