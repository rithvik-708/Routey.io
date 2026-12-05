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
    Integer,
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
    api_key_id: Mapped[str | None] = mapped_column(String(32), index=True)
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


class RequestBodyRow(Base):
    """Prompt/response bodies. Written ONLY when ROUTY_LOG_PROMPTS=true (opt-in)."""

    __tablename__ = "request_bodies"

    request_id: Mapped[str] = mapped_column(ForeignKey("inference_requests.request_id"), primary_key=True)
    request: Mapped[dict] = mapped_column(JSON)
    response: Mapped[dict | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
