"""Routing abstraction between request validation and provider execution.

Phase 1 ships only ``StaticRouter``. Phase 2 (Fused MF + FLARE) implements ``BaseRouter`` too and
fills ``RoutingDecision.estimates`` with real predictions; the executor and telemetry already
consume the decision's ranked candidate list, so no gateway code changes are needed to switch.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ..core.request_validator import AnyRequest, RequestFeatures, RoutyOptions
from ..registry.schemas import ModelConfig


@dataclass(frozen=True)
class RoutingContext:
    request_id: str
    requested_model: str
    request: AnyRequest
    features: RequestFeatures
    api_key_id: str | None = None
    options: RoutyOptions | None = None
    org_id: str | None = None
    project_id: str | None = None
    # Tenant view of provider availability (BYOK / allow_platform_keys); None = global view.
    provider_usable: Callable[[str], bool] | None = None

    @property
    def operation(self) -> str:
        return self.features.endpoint


@dataclass
class CandidateEstimate:
    """Per-candidate predictions. All None in Phase 1 (static routing makes no predictions);
    Phase 2 populates them from the Fused MF + FLARE predictor."""

    model_id: str
    p_correct: float | None = None
    expected_output_tokens: float | None = None
    estimated_cost_usd: float | None = None
    expected_latency_ms: float | None = None
    source: str | None = None


@dataclass
class SkippedCandidate:
    model_id: str
    reason: str


@dataclass
class RoutingDecision:
    primary: ModelConfig
    fallbacks: list[ModelConfig]
    strategy: str
    reason: str
    alias: str | None = None
    estimates: list[CandidateEstimate] = field(default_factory=list)
    skipped: list[SkippedCandidate] = field(default_factory=list)
    router_version: str | None = None
    fallback_enabled: bool = True
    extra: dict[str, Any] = field(default_factory=dict)   # learned routing: policy, pareto, routing_ms

    @property
    def candidates(self) -> list[ModelConfig]:
        return [self.primary, *self.fallbacks] if self.fallback_enabled else [self.primary]

    def to_dict(self) -> dict[str, Any]:
        return {"strategy": self.strategy, "reason": self.reason, "alias": self.alias,
                "primary": self.primary.id, "fallbacks": [m.id for m in self.fallbacks],
                "fallback_enabled": self.fallback_enabled,
                "skipped": [s.__dict__ for s in self.skipped], "router_version": self.router_version,
                "estimates": [e.__dict__ for e in self.estimates], **self.extra}


class BaseRouter(ABC):
    name: str = "base"

    @abstractmethod
    async def select_model(self, ctx: RoutingContext) -> RoutingDecision:
        """Return the ranked candidates (primary first) and the reason for the selection."""
