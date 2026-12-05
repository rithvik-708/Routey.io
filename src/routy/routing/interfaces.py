"""Phase 2 integration contracts for intelligent routing (Fused MF + FLARE).

These are *interfaces only*. Phase 1 contains no implementation of them and the static router
does not pretend to use them. They pin down the shapes the research components (ported from
Orco-ai ``features/``, ``models/fused_router.py``, ``resource/``, ``routing/``) must satisfy so the
gateway does not need rewriting when they land:

    RoutingContext --QueryEncoder--> QueryRepresentation
    registry      --ModelRepresentationStore--> [ModelRepresentation]
    (query, models) --OutcomePredictor--> [CandidateEstimate]   # p̂(correct), L̂ tokens, Ĉ, T̂
    estimates + RoutingConstraints --RoutingPolicy--> ranked model ids -> RoutingDecision

Telemetry rows (``inference_requests``) record actual tokens, latency, TTFT, cost and the
content-free request features, i.e. the labels Phase 2 needs to train and calibrate predictors.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from .base import CandidateEstimate, RoutingContext


@dataclass(frozen=True)
class QueryRepresentation:
    embedding: Sequence[float] | None = None          # e.g. MiniLM-L6 384-d (Phase 2)
    features: Mapping[str, float] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelRepresentation:
    model_id: str
    provider: str
    embedding: Sequence[float] | None = None           # learned model row v'(m)
    capabilities: Mapping[str, bool] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    historical: Mapping[str, float] = field(default_factory=dict)  # e.g. observed p50 latency


@dataclass(frozen=True)
class RoutingConstraints:
    accuracy_threshold: float | None = None
    max_cost_usd: float | None = None
    max_latency_ms: float | None = None
    budget_remaining_usd: float | None = None
    policy: str | None = None                           # e.g. "acc" | "efficient" | "balance"
    customer_policy: Mapping[str, Any] = field(default_factory=dict)


@runtime_checkable
class QueryEncoder(Protocol):
    def encode(self, ctx: RoutingContext) -> QueryRepresentation: ...


@runtime_checkable
class ModelRepresentationStore(Protocol):
    def representations(self, model_ids: Sequence[str]) -> list[ModelRepresentation]: ...


@runtime_checkable
class OutcomePredictor(Protocol):
    """Predicts correctness probability and output length (and derived cost/latency)."""

    version: str

    def predict(self, query: QueryRepresentation,
                models: Sequence[ModelRepresentation]) -> list[CandidateEstimate]: ...


@runtime_checkable
class RoutingPolicy(Protocol):
    """Quality-constrained, cost/latency/budget-aware selection over predictions."""

    def rank(self, estimates: Sequence[CandidateEstimate], constraints: RoutingConstraints) -> list[str]: ...
