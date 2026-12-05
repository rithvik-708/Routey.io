"""Telemetry record schema: one structured execution record per inference request."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from typing import Any


@dataclass
class TelemetryRecord:
    request_id: str
    created_at: datetime
    endpoint: str
    requested_model: str
    status: str                      # success | error | client_disconnected | stream_error
    streaming: bool
    api_key_id: str | None = None
    organization_id: str | None = None
    project_id: str | None = None
    routed_model: str | None = None
    selected_model: str | None = None
    provider_id: str | None = None
    provider_model_id: str | None = None
    http_status: int | None = None
    error_type: str | None = None
    finish_reason: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    reasoning_tokens: int | None = None
    cached_input_tokens: int | None = None
    usage_source: str = "unavailable"   # provider | unavailable  (never estimated)
    estimated_cost_usd: float | None = None
    price_input_per_1m: float | None = None
    price_output_per_1m: float | None = None
    price_effective_from: date | None = None
    price_source: str | None = None
    price_notional: bool | None = None
    latency_ms: float | None = None
    ttft_ms: float | None = None
    upstream_latency_ms: float | None = None
    retry_count: int = 0
    fallback_used: bool = False
    features: dict[str, Any] = field(default_factory=dict)
    tags: dict[str, str] = field(default_factory=dict)
    ignored_params: list[str] = field(default_factory=list)
    # routing execution
    routing_strategy: str | None = None
    router_version: str | None = None
    selection_reason: str | None = None
    alias: str | None = None
    attempts: list[dict[str, Any]] = field(default_factory=list)
    skipped_candidates: list[dict[str, Any]] = field(default_factory=list)
    # learned routing (Phase 2C)
    policy: str | None = None
    candidates: list[dict[str, Any]] = field(default_factory=list)
    pareto_set: list[str] = field(default_factory=list)
    routing_ms: float | None = None
    fallback_reason: str | None = None
    predicted_p_correct: float | None = None
    predicted_output_tokens: float | None = None
    predicted_latency_ms: float | None = None
    predicted_cost_usd: float | None = None
    # opt-in only (ROUTY_LOG_PROMPTS)
    request_body: dict[str, Any] | None = None
    response_body: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
