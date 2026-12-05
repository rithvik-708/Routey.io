"""ORM schema. Changes require an Alembic migration (tests assert ORM == migrations)."""

from __future__ import annotations

from datetime import date, datetime

from sqlalchemy import (
    JSON,
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class ProviderRow(Base):
    __tablename__ = "providers"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    provider_type: Mapped[str] = mapped_column(String(32))
    base_url: Mapped[str | None] = mapped_column(String(2048))
    api_key_env: Mapped[str | None] = mapped_column(String(128))   # env var NAME, never the key
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    config: Mapped[dict] = mapped_column(JSON, default=dict)        # full ProviderConfig (no secrets)
    source: Mapped[str] = mapped_column(String(16), default="config")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class ModelRow(Base):
    __tablename__ = "models"

    id: Mapped[str] = mapped_column(String(200), primary_key=True)    # public Routy model id
    provider_id: Mapped[str] = mapped_column(ForeignKey("providers.id"), index=True)
    provider_model_id: Mapped[str] = mapped_column(String(256))
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    admin_enabled: Mapped[bool | None] = mapped_column(Boolean, nullable=True)  # admin override
    capabilities: Mapped[dict] = mapped_column(JSON, default=dict)
    model_metadata: Mapped[dict] = mapped_column("metadata", JSON, default=dict)
    fallbacks: Mapped[list] = mapped_column(JSON, default=list)
    source: Mapped[str] = mapped_column(String(16), default="config")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class ModelPriceRow(Base):
    """Versioned pricing (USD per 1M tokens). Telemetry rows also snapshot the version used."""

    __tablename__ = "model_prices"
    __table_args__ = (UniqueConstraint("model_id", "effective_from", name="uq_model_price_effective"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_id: Mapped[str] = mapped_column(ForeignKey("models.id"), index=True)
    input_per_1m: Mapped[float | None] = mapped_column(Float)
    output_per_1m: Mapped[float | None] = mapped_column(Float)
    currency: Mapped[str] = mapped_column(String(8), default="USD")
    effective_from: Mapped[date] = mapped_column(Date)
    source: Mapped[str | None] = mapped_column(String(512))
    notional: Mapped[bool] = mapped_column(Boolean, default=False)
    origin: Mapped[str] = mapped_column(String(16), default="config")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class InferenceRequestRow(Base):
    """One row per inference request: the structured execution record."""

    __tablename__ = "inference_requests"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    request_id: Mapped[str] = mapped_column(String(64), unique=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    endpoint: Mapped[str] = mapped_column(String(32))
    api_key_id: Mapped[str | None] = mapped_column(String(64), index=True)
    organization_id: Mapped[str | None] = mapped_column(String(32), index=True)
    project_id: Mapped[str | None] = mapped_column(String(32), index=True)
    requested_model: Mapped[str] = mapped_column(String(200), index=True)
    routed_model: Mapped[str | None] = mapped_column(String(200))     # router's primary choice
    selected_model: Mapped[str | None] = mapped_column(String(200), index=True)  # model that handled it
    provider_id: Mapped[str | None] = mapped_column(String(64), index=True)
    provider_model_id: Mapped[str | None] = mapped_column(String(256))
    streaming: Mapped[bool] = mapped_column(Boolean, default=False)
    status: Mapped[str] = mapped_column(String(32), index=True)
    http_status: Mapped[int | None] = mapped_column(Integer)
    error_type: Mapped[str | None] = mapped_column(String(64))
    finish_reason: Mapped[str | None] = mapped_column(String(32))
    input_tokens: Mapped[int | None] = mapped_column(Integer)
    output_tokens: Mapped[int | None] = mapped_column(Integer)
    total_tokens: Mapped[int | None] = mapped_column(Integer)
    reasoning_tokens: Mapped[int | None] = mapped_column(Integer)
    cached_input_tokens: Mapped[int | None] = mapped_column(Integer)
    usage_source: Mapped[str] = mapped_column(String(16), default="unavailable")
    estimated_cost_usd: Mapped[float | None] = mapped_column(Float)
    price_input_per_1m: Mapped[float | None] = mapped_column(Float)
    price_output_per_1m: Mapped[float | None] = mapped_column(Float)
    price_effective_from: Mapped[date | None] = mapped_column(Date)
    price_source: Mapped[str | None] = mapped_column(String(512))
    price_notional: Mapped[bool | None] = mapped_column(Boolean)
    latency_ms: Mapped[float | None] = mapped_column(Float)
    ttft_ms: Mapped[float | None] = mapped_column(Float)
    upstream_latency_ms: Mapped[float | None] = mapped_column(Float)
    retry_count: Mapped[int] = mapped_column(Integer, default=0)
    fallback_used: Mapped[bool] = mapped_column(Boolean, default=False)
    # Content-free request features (future router training inputs).
    n_messages: Mapped[int | None] = mapped_column(Integer)
    input_chars: Mapped[int | None] = mapped_column(Integer)
    has_tools: Mapped[bool | None] = mapped_column(Boolean)
    has_images: Mapped[bool | None] = mapped_column(Boolean)
    json_mode: Mapped[bool | None] = mapped_column(Boolean)
    max_output_tokens: Mapped[int | None] = mapped_column(Integer)
    temperature: Mapped[float | None] = mapped_column(Float)
    tags: Mapped[dict] = mapped_column(JSON, default=dict)
    ignored_params: Mapped[list] = mapped_column(JSON, default=list)
    # learned routing (Phase 2C): the router's predictions for the model that was selected
    policy: Mapped[str | None] = mapped_column(String(32))
    predicted_p_correct: Mapped[float | None] = mapped_column(Float)
    predicted_output_tokens: Mapped[float | None] = mapped_column(Float)
    predicted_latency_ms: Mapped[float | None] = mapped_column(Float)
    predicted_cost_usd: Mapped[float | None] = mapped_column(Float)


class RoutingExecutionRow(Base):
    __tablename__ = "routing_executions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    request_id: Mapped[str] = mapped_column(ForeignKey("inference_requests.request_id"), unique=True)
    routing_strategy: Mapped[str | None] = mapped_column(String(64))
    router_version: Mapped[str | None] = mapped_column(String(64))
    selection_reason: Mapped[str | None] = mapped_column(Text)
    alias: Mapped[str | None] = mapped_column(String(200))
    primary_model: Mapped[str | None] = mapped_column(String(200))
    attempted_models: Mapped[list] = mapped_column(JSON, default=list)
    attempts: Mapped[list] = mapped_column(JSON, default=list)
    skipped_candidates: Mapped[list] = mapped_column(JSON, default=list)
    selected_model: Mapped[str | None] = mapped_column(String(200))
    execution_status: Mapped[str] = mapped_column(String(32))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    candidates: Mapped[list] = mapped_column(JSON, default=list)       # per-candidate predictions
    pareto_set: Mapped[list] = mapped_column(JSON, default=list)
    routing_ms: Mapped[float | None] = mapped_column(Float)
    fallback_reason: Mapped[str | None] = mapped_column(Text)


class RequestBodyRow(Base):
    """Prompt/response bodies. Written ONLY when ROUTY_LOG_PROMPTS=true (opt-in)."""

    __tablename__ = "request_bodies"

    request_id: Mapped[str] = mapped_column(ForeignKey("inference_requests.request_id"), primary_key=True)
    request: Mapped[dict] = mapped_column(JSON)
    response: Mapped[dict | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


# ============================================================================ tenancy (Phase 2)
DEFAULT_ORG_ID = "org_default"
DEFAULT_PROJECT_ID = "prj_default"


class OrganizationRow(Base):
    __tablename__ = "organizations"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    slug: Mapped[str] = mapped_column(String(64), unique=True)
    name: Mapped[str] = mapped_column(String(200))
    status: Mapped[str] = mapped_column(String(16), default="active")          # active | suspended
    allow_platform_keys: Mapped[bool] = mapped_column(Boolean, default=False)  # may use env provider keys
    monthly_budget_usd: Mapped[float | None] = mapped_column(Float)
    budget_action: Mapped[str | None] = mapped_column(String(16))              # reject | downgrade
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class ProjectRow(Base):
    __tablename__ = "projects"
    __table_args__ = (UniqueConstraint("organization_id", "slug", name="uq_project_org_slug"),)

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    organization_id: Mapped[str] = mapped_column(ForeignKey("organizations.id", ondelete="CASCADE"), index=True)
    slug: Mapped[str] = mapped_column(String(64))
    name: Mapped[str] = mapped_column(String(200))
    status: Mapped[str] = mapped_column(String(16), default="active")          # active | archived
    default_policy: Mapped[str | None] = mapped_column(String(32))
    escalation_model: Mapped[str | None] = mapped_column(String(200))
    baseline_model: Mapped[str | None] = mapped_column(String(200))
    log_bodies: Mapped[bool | None] = mapped_column(Boolean)                   # None = gateway default
    shadow_mode: Mapped[bool] = mapped_column(Boolean, default=False)
    cache_enabled: Mapped[bool] = mapped_column(Boolean, default=False)
    cache_ttl_s: Mapped[int | None] = mapped_column(Integer)
    monthly_budget_usd: Mapped[float | None] = mapped_column(Float)
    budget_action: Mapped[str | None] = mapped_column(String(16))              # reject | downgrade
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class ApiKeyRow(Base):
    """Gateway API key. Only an HMAC-SHA256 digest (peppered) and a lookup prefix are stored."""

    __tablename__ = "api_keys"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    organization_id: Mapped[str] = mapped_column(ForeignKey("organizations.id", ondelete="CASCADE"), index=True)
    project_id: Mapped[str | None] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(200))
    prefix: Mapped[str] = mapped_column(String(32), unique=True)
    hashed_key: Mapped[str] = mapped_column(String(64))
    environment: Mapped[str] = mapped_column(String(8), default="live")        # live | test
    scopes: Mapped[list] = mapped_column(JSON, default=list)
    rpm: Mapped[int | None] = mapped_column(Integer)
    tpm: Mapped[int | None] = mapped_column(Integer)
    monthly_budget_usd: Mapped[float | None] = mapped_column(Float)
    budget_action: Mapped[str | None] = mapped_column(String(16))              # reject | downgrade
    cache_enabled: Mapped[bool | None] = mapped_column(Boolean)
    shadow_mode: Mapped[bool | None] = mapped_column(Boolean)
    created_by: Mapped[str | None] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class ProviderCredentialRow(Base):
    """BYOK provider credential. The secret is AES-256-GCM encrypted (see core/crypto.py)."""

    __tablename__ = "provider_credentials"
    __table_args__ = (UniqueConstraint("organization_id", "provider_id", name="uq_credential_org_provider"),)

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    organization_id: Mapped[str] = mapped_column(ForeignKey("organizations.id", ondelete="CASCADE"), index=True)
    provider_id: Mapped[str] = mapped_column(String(64))
    encrypted_secret: Mapped[bytes] = mapped_column(LargeBinary)
    key_version: Mapped[str] = mapped_column(String(16))
    secret_hint: Mapped[str | None] = mapped_column(String(16))     # last 4 characters only
    base_url: Mapped[str | None] = mapped_column(String(2048))
    status: Mapped[str] = mapped_column(String(16), default="unverified")     # unverified | ok | failed
    last_checked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_error: Mapped[str | None] = mapped_column(String(512))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class AuditLogRow(Base):
    """Append-only record of administrative actions. Never contains secrets."""

    __tablename__ = "audit_log"
    __table_args__ = (Index("ix_audit_org_created", "organization_id", "created_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    organization_id: Mapped[str | None] = mapped_column(String(32))
    actor: Mapped[str] = mapped_column(String(64))
    action: Mapped[str] = mapped_column(String(64))
    target_type: Mapped[str] = mapped_column(String(32))
    target_id: Mapped[str | None] = mapped_column(String(200))
    details: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


# ============================================================================ finance (Phase 2B)
class UsageLedgerRow(Base):
    """Append-only financial record: one row per completed request (never updated or deleted).

    ``cost_usd`` is the actual cost: usage x the price effective at request time. ``usage_source``
    says whether the usage was provider-reported or estimated (flagged everywhere it is shown).
    Savings are only computed from provider-reported usage and a priced baseline."""

    __tablename__ = "usage_ledger"
    __table_args__ = (Index("ix_ledger_org_created", "organization_id", "created_at"),
                      Index("ix_ledger_project_created", "project_id", "created_at"))

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    request_id: Mapped[str] = mapped_column(String(64), unique=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    organization_id: Mapped[str] = mapped_column(String(32))
    project_id: Mapped[str | None] = mapped_column(String(32))
    api_key_id: Mapped[str | None] = mapped_column(String(64), index=True)
    model_id: Mapped[str | None] = mapped_column(String(200))
    provider_id: Mapped[str | None] = mapped_column(String(64))
    key_source: Mapped[str | None] = mapped_column(String(16))          # platform | byok
    status: Mapped[str] = mapped_column(String(32))
    input_tokens: Mapped[int | None] = mapped_column(Integer)
    output_tokens: Mapped[int | None] = mapped_column(Integer)
    usage_source: Mapped[str] = mapped_column(String(16))               # provider | estimated | none
    cost_usd: Mapped[float | None] = mapped_column(Float)
    price_input_per_1m: Mapped[float | None] = mapped_column(Float)
    price_output_per_1m: Mapped[float | None] = mapped_column(Float)
    price_effective_from: Mapped[date | None] = mapped_column(Date)
    price_notional: Mapped[bool | None] = mapped_column(Boolean)
    baseline_model: Mapped[str | None] = mapped_column(String(200))
    baseline_cost_usd: Mapped[float | None] = mapped_column(Float)
    savings_usd: Mapped[float | None] = mapped_column(Float)
    reserved_usd: Mapped[float | None] = mapped_column(Float)
    cached: Mapped[bool] = mapped_column(Boolean, default=False)
    budget_downgraded: Mapped[bool] = mapped_column(Boolean, default=False)


class BudgetPeriodRow(Base):
    """Spend accounting for one scope (org | project | key) in one calendar month (UTC)."""

    __tablename__ = "budget_periods"
    __table_args__ = (UniqueConstraint("scope_type", "scope_id", "period", name="uq_budget_scope_period"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    organization_id: Mapped[str] = mapped_column(String(32), index=True)
    scope_type: Mapped[str] = mapped_column(String(16))
    scope_id: Mapped[str] = mapped_column(String(64))
    period: Mapped[str] = mapped_column(String(7))                       # YYYY-MM
    limit_usd: Mapped[float | None] = mapped_column(Float)
    spent_usd: Mapped[float] = mapped_column(Float, default=0.0)
    reserved_usd: Mapped[float] = mapped_column(Float, default=0.0)
    soft_notified: Mapped[bool] = mapped_column(Boolean, default=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class BudgetReservationRow(Base):
    __tablename__ = "budget_reservations"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    request_id: Mapped[str] = mapped_column(String(64), index=True)
    organization_id: Mapped[str] = mapped_column(String(32))
    amount_usd: Mapped[float] = mapped_column(Float)
    period_ids: Mapped[list] = mapped_column(JSON, default=list)
    status: Mapped[str] = mapped_column(String(16), index=True)          # held | settled | released | expired
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)


class UsageDailyRow(Base):
    """Daily rollup of the ledger (rebuilt idempotently by the aggregation job)."""

    __tablename__ = "usage_daily"
    __table_args__ = (UniqueConstraint("day", "organization_id", "project_id", "api_key_id", "model_id",
                                       "provider_id", name="uq_usage_daily_dims"),
                      Index("ix_usage_daily_org_day", "organization_id", "day"))

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    day: Mapped[date] = mapped_column(Date)
    organization_id: Mapped[str] = mapped_column(String(32))
    project_id: Mapped[str] = mapped_column(String(32), default="")
    api_key_id: Mapped[str] = mapped_column(String(64), default="")
    model_id: Mapped[str] = mapped_column(String(200), default="")
    provider_id: Mapped[str] = mapped_column(String(64), default="")
    requests: Mapped[int] = mapped_column(Integer, default=0)
    input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    estimated_usage_requests: Mapped[int] = mapped_column(Integer, default=0)
    baseline_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    savings_usd: Mapped[float] = mapped_column(Float, default=0.0)
    savings_requests: Mapped[int] = mapped_column(Integer, default=0)
    cached_requests: Mapped[int] = mapped_column(Integer, default=0)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


# ============================================================================ routing (Phase 2C)
class PolicyRow(Base):
    """A project's named routing policy, used as a model alias (``"model": "<alias>"``)."""

    __tablename__ = "policies"
    __table_args__ = (UniqueConstraint("project_id", "alias", name="uq_policy_project_alias"),)

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    organization_id: Mapped[str] = mapped_column(ForeignKey("organizations.id", ondelete="CASCADE"), index=True)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    alias: Mapped[str] = mapped_column(String(100))
    mode: Mapped[str] = mapped_column(String(16))                       # acc | efficient | balance
    accuracy_threshold: Mapped[float | None] = mapped_column(Float)
    candidates: Mapped[list | None] = mapped_column(JSON)               # None = every routable model
    excluded_models: Mapped[list] = mapped_column(JSON, default=list)
    max_cost_usd: Mapped[float | None] = mapped_column(Float)
    max_latency_ms: Mapped[float | None] = mapped_column(Float)
    fallback: Mapped[str] = mapped_column(String(16), default="relax")  # relax | escalate
    escalation_model: Mapped[str | None] = mapped_column(String(200))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class FeedbackRow(Base):
    __tablename__ = "feedback"
    __table_args__ = (UniqueConstraint("request_id", "api_key_id", name="uq_feedback_request_key"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    request_id: Mapped[str] = mapped_column(String(64), index=True)
    organization_id: Mapped[str] = mapped_column(String(32), index=True)
    project_id: Mapped[str | None] = mapped_column(String(32))
    api_key_id: Mapped[str | None] = mapped_column(String(64))
    score: Mapped[float | None] = mapped_column(Float)                  # 0..1
    thumbs: Mapped[str | None] = mapped_column(String(8))               # up | down
    label: Mapped[str | None] = mapped_column(String(64))
    source: Mapped[str] = mapped_column(String(16), default="user")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class ShadowResultRow(Base):
    """What the learned router would have chosen for a pinned request (predictions only; the
    shadow candidate is never called)."""

    __tablename__ = "shadow_results"
    __table_args__ = (Index("ix_shadow_org_created", "organization_id", "created_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    request_id: Mapped[str] = mapped_column(String(64), unique=True)
    organization_id: Mapped[str] = mapped_column(String(32))
    project_id: Mapped[str | None] = mapped_column(String(32))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    router_version: Mapped[str] = mapped_column(String(32))
    policy: Mapped[str] = mapped_column(String(16))
    actual_model: Mapped[str] = mapped_column(String(200))
    shadow_model: Mapped[str] = mapped_column(String(200))
    predicted_p_actual: Mapped[float | None] = mapped_column(Float)
    predicted_p_shadow: Mapped[float | None] = mapped_column(Float)
    predicted_cost_actual_usd: Mapped[float | None] = mapped_column(Float)
    predicted_cost_shadow_usd: Mapped[float | None] = mapped_column(Float)
    predicted_latency_actual_ms: Mapped[float | None] = mapped_column(Float)
    predicted_latency_shadow_ms: Mapped[float | None] = mapped_column(Float)
    actual_model_scored: Mapped[bool] = mapped_column(Boolean, default=True)


class JobRow(Base):
    """Background job (price sync, latency recalibration, cold-start, ...). ``organization_id`` NULL:
    a platform job."""

    __tablename__ = "jobs"
    __table_args__ = (Index("ix_jobs_org_created", "organization_id", "created_at"),)

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    organization_id: Mapped[str | None] = mapped_column(String(32))
    kind: Mapped[str] = mapped_column(String(32))
    status: Mapped[str] = mapped_column(String(16), default="queued")   # queued|running|succeeded|failed
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    params: Mapped[dict] = mapped_column(JSON, default=dict)
    result: Mapped[dict | None] = mapped_column(JSON)
    error: Mapped[str | None] = mapped_column(String(2000))
    created_by: Mapped[str | None] = mapped_column(String(100))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class LatencyCalibrationRow(Base):
    """A versioned latency fit T = max(floor, k*x + b) (x = log1p(L) or L) for one model, refit from
    production telemetry. ``organization_id`` NULL: platform-wide. At most one active per (org, model)."""

    __tablename__ = "latency_calibrations"
    __table_args__ = (UniqueConstraint("organization_id", "model_id", "version", name="uq_latcal_version"),
                      Index("ix_latcal_org_model", "organization_id", "model_id"))

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    organization_id: Mapped[str | None] = mapped_column(String(32))
    model_id: Mapped[str] = mapped_column(String(200))
    router_version: Mapped[str] = mapped_column(String(32))
    version: Mapped[int] = mapped_column(Integer)
    kind: Mapped[str] = mapped_column(String(8))                        # log | linear
    k: Mapped[float] = mapped_column(Float)
    b: Mapped[float] = mapped_column(Float)
    floor: Mapped[float] = mapped_column(Float)
    n_obs: Mapped[int] = mapped_column(Integer)
    mae_s_before: Mapped[float | None] = mapped_column(Float)          # artifact/previous fit on holdout
    mae_s_after: Mapped[float | None] = mapped_column(Float)           # this fit on holdout
    active: Mapped[bool] = mapped_column(Boolean, default=False)
    note: Mapped[str | None] = mapped_column(String(500))
    created_by: Mapped[str | None] = mapped_column(String(100))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
