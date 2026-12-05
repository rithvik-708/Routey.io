"""Prometheus metrics. A dedicated registry per app instance (no global state between tests)."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest

from .usage import TelemetryRecord

_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 15, 30, 60, 120)


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry(auto_describe=True)
        r = self.registry
        self.requests = Counter("routy_requests_total", "Inference requests", ["model", "provider", "status"], registry=r)
        self.failed = Counter("routy_requests_failed_total", "Failed inference requests", ["model", "error_type"], registry=r)
        self.duration = Histogram("routy_request_duration_seconds", "End-to-end request duration",
                                  ["model", "provider", "streaming"], buckets=_BUCKETS, registry=r)
        self.ttft = Histogram("routy_time_to_first_token_seconds", "Time to first streamed event",
                              ["model", "provider"], buckets=_BUCKETS, registry=r)
        self.provider_errors = Counter("routy_provider_errors_total", "Failed upstream attempts",
                                       ["provider", "error_kind"], registry=r)
        self.tokens = Counter("routy_tokens_total", "Provider-reported tokens", ["model", "direction"], registry=r)
        self.cost = Counter("routy_estimated_cost_usd_total", "Estimated cost from configured pricing", ["model"], registry=r)
        self.fallbacks = Counter("routy_fallback_total", "Fallback attempts", ["to_model", "reason"], registry=r)
        self.retries = Counter("routy_retry_total", "Retries on the same model", ["model", "reason"], registry=r)
        self.telemetry_dropped = Counter("routy_telemetry_dropped_total", "Telemetry records dropped", registry=r)
        self.telemetry_failures = Counter("routy_telemetry_persist_failures_total", "Telemetry batch write failures", registry=r)
        # finance (Phase 2B); organization ids are deliberately not labels (cardinality)
        self.cost_usd = Counter("routy_cost_usd_total", "Ledger cost (actual; usage_source says if usage was estimated)",
                                ["model", "usage_source"], registry=r)
        self.savings_usd = Counter("routy_savings_usd_total",
                                   "Realised savings vs project baseline (provider-reported usage only)", registry=r)
        self.budget_rejections = Counter("routy_budget_rejections_total", "Requests rejected by a hard budget (402)",
                                         ["scope"], registry=r)
        self.budget_downgrades = Counter("routy_budget_downgrades_total", "Requests downgraded by a hard budget",
                                         ["scope"], registry=r)
        self.budget_soft_limits = Counter("routy_budget_soft_limit_total", "Budgets crossing 80% of their limit",
                                          ["scope"], registry=r)
        self.routing_seconds = Histogram("routy_routing_duration_seconds", "Learned routing decision time",
                                         ["policy"], registry=r,
                                         buckets=(0.002, 0.005, 0.01, 0.015, 0.025, 0.05, 0.1, 0.25, 1.0))
        self.routing_low_confidence = Counter("routy_routing_low_confidence_total",
                                              "Learned decisions where no candidate reached the accuracy threshold",
                                              ["policy"], registry=r)
        self.shadow_predictions = Counter("routy_shadow_predictions_total", "Shadow-mode predictions recorded",
                                          registry=r)
        self.ledger_failures = Counter("routy_ledger_failures_total", "Ledger settlement failures", registry=r)

    def provider_error(self, provider: str, kind: str) -> None:
        self.provider_errors.labels(provider, kind).inc()

    def fallback(self, to_model: str, reason: str) -> None:
        self.fallbacks.labels(to_model, reason).inc()

    def retry(self, model: str, reason: str) -> None:
        self.retries.labels(model, reason).inc()

    def observe(self, rec: TelemetryRecord) -> None:
        model = rec.selected_model or rec.requested_model
        provider = rec.provider_id or "none"
        self.requests.labels(model, provider, rec.status).inc()
        if rec.status != "success":
            self.failed.labels(model, rec.error_type or rec.status).inc()
        if rec.latency_ms is not None:
            self.duration.labels(model, provider, str(rec.streaming).lower()).observe(rec.latency_ms / 1000)
        if rec.ttft_ms is not None:
            self.ttft.labels(model, provider).observe(rec.ttft_ms / 1000)
        if rec.input_tokens:
            self.tokens.labels(model, "input").inc(rec.input_tokens)
        if rec.output_tokens:
            self.tokens.labels(model, "output").inc(rec.output_tokens)
        if rec.estimated_cost_usd:
            self.cost.labels(model).inc(rec.estimated_cost_usd)

    def render(self) -> bytes:
        return generate_latest(self.registry)
