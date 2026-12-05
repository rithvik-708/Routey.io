"""Typed schemas for providers, models, pricing and the YAML gateway configuration."""

from __future__ import annotations

import re
from datetime import UTC, date, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,199}$")
PROVIDER_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


class ProviderType(StrEnum):
    OPENAI = "openai"
    NVIDIA_NIM = "nvidia_nim"
    GEMINI = "gemini"
    ANTHROPIC = "anthropic"
    GROQ = "groq"
    MISTRAL = "mistral"
    OPENROUTER = "openrouter"
    OPENAI_COMPATIBLE = "openai_compatible"


class ProviderConfig(BaseModel):
    """A configured upstream provider. Holds the *name* of the env var with the key, never the key."""

    model_config = ConfigDict(extra="forbid")

    id: str
    type: ProviderType
    base_url: str | None = None
    api_key_env: str | None = None
    enabled: bool = True
    timeout: float | None = Field(None, gt=0, description="Per-attempt timeout override (seconds)")
    # Only settable from the (trusted, admin-controlled) YAML file. Admin-API registered providers
    # can never set this. Cloud-metadata addresses stay blocked even when true.
    allow_private_network: bool = False
    # Ask OpenAI-compatible upstreams for usage in the final stream chunk (stream_options).
    stream_usage: bool = True
    # What to do when a request uses a parameter this provider cannot honour.
    unsupported_params: Literal["reject", "drop"] = "reject"
    options: dict[str, Any] = Field(default_factory=dict)
    source: Literal["config", "admin", "tenant"] = "config"

    @field_validator("id")
    @classmethod
    def _id_ok(cls, v: str) -> str:
        if not PROVIDER_ID_RE.match(v):
            raise ValueError("provider id must match [a-z0-9][a-z0-9_-]{0,63}")
        return v

    @model_validator(mode="after")
    def _custom_needs_url(self) -> ProviderConfig:
        if self.type == ProviderType.OPENAI_COMPATIBLE and not self.base_url:
            raise ValueError(f"provider {self.id!r}: openai_compatible providers require base_url")
        return self


class Capabilities(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chat: bool = True
    completions: bool = False   # legacy /v1/completions
    streaming: bool = True
    tools: bool = False
    vision: bool = False


class PriceVersion(BaseModel):
    """USD per 1M tokens, valid from ``effective_from`` (inclusive) until superseded.

    Prices are never hard-coded in application logic; they come from configuration (or the admin
    API) and every telemetry row snapshots the version it used."""

    model_config = ConfigDict(extra="forbid")

    input_per_1m_tokens: float | None = Field(None, ge=0)
    output_per_1m_tokens: float | None = Field(None, ge=0)
    currency: Literal["USD"] = "USD"
    effective_from: date = Field(default_factory=lambda: date(1970, 1, 1))
    source: str | None = None
    notional: bool = Field(False, description="Reference list price, not necessarily what you pay")

    @property
    def complete(self) -> bool:
        return self.input_per_1m_tokens is not None and self.output_per_1m_tokens is not None


class ModelMetadata(BaseModel):
    model_config = ConfigDict(extra="allow")

    context_window: int | None = Field(None, gt=0)
    max_output_tokens: int | None = Field(None, gt=0)
    notes: str | None = None


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    id: str
    provider: str
    provider_model_id: str
    enabled: bool = True
    capabilities: Capabilities = Field(default_factory=Capabilities)
    pricing: list[PriceVersion] = Field(default_factory=list)
    fallbacks: list[str] = Field(default_factory=list)
    metadata: ModelMetadata = Field(default_factory=ModelMetadata)
    source: Literal["config", "admin"] = "config"

    @field_validator("id")
    @classmethod
    def _id_ok(cls, v: str) -> str:
        if not MODEL_ID_RE.match(v):
            raise ValueError("model id must be 1-200 chars of [A-Za-z0-9._:/@+-] and start alphanumeric")
        return v

    @field_validator("provider_model_id")
    @classmethod
    def _pmid_ok(cls, v: str) -> str:
        if not v or len(v) > 256 or any(c.isspace() for c in v):
            raise ValueError("provider_model_id must be non-empty, <=256 chars, no whitespace")
        return v

    @field_validator("pricing", mode="before")
    @classmethod
    def _pricing_list(cls, v: Any) -> Any:
        if v is None:
            return []
        if isinstance(v, dict):
            return [v]
        return v

    @model_validator(mode="after")
    def _no_self_fallback(self) -> ModelConfig:
        if self.id in self.fallbacks:
            raise ValueError(f"model {self.id!r} lists itself as a fallback")
        if len({p.effective_from for p in self.pricing}) != len(self.pricing):
            raise ValueError(f"model {self.id!r}: duplicate pricing effective_from dates")
        return self

    def price_at(self, when: datetime | None = None) -> PriceVersion | None:
        """The price version in effect at ``when`` (UTC). None if no pricing is configured."""
        d = (when or datetime.now(UTC)).date()
        valid = [p for p in self.pricing if p.effective_from <= d]
        return max(valid, key=lambda p: p.effective_from) if valid else None


class AliasConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str
    fallbacks: list[str] | None = None


class FallbackPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    max_fallbacks: int = Field(3, ge=0, le=10)
    allow_request_override: bool = Field(True, description="Allow extra_body.routy.fallback_models")


class RoutyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    providers: list[ProviderConfig] = Field(default_factory=list)
    models: list[ModelConfig] = Field(default_factory=list)
    aliases: dict[str, AliasConfig] = Field(default_factory=dict)
    fallback: FallbackPolicy = Field(default_factory=FallbackPolicy)

    @field_validator("aliases", mode="before")
    @classmethod
    def _alias_strings(cls, v: Any) -> Any:
        if isinstance(v, dict):
            return {k: ({"model": t} if isinstance(t, str) else t) for k, t in v.items()}
        return v

    @model_validator(mode="after")
    def _cross_refs(self) -> RoutyConfig:
        pids = [p.id for p in self.providers]
        if len(set(pids)) != len(pids):
            raise ValueError("duplicate provider ids")
        mids = [m.id for m in self.models]
        if len(set(mids)) != len(mids):
            raise ValueError("duplicate model ids")
        known_p, known_m = set(pids), set(mids)
        for m in self.models:
            if m.provider not in known_p:
                raise ValueError(f"model {m.id!r} references unknown provider {m.provider!r}")
            for f in m.fallbacks:
                if f not in known_m:
                    raise ValueError(f"model {m.id!r} fallback {f!r} is not a registered model")
        for name, a in self.aliases.items():
            if name in known_m:
                raise ValueError(f"alias {name!r} collides with a model id")
            if a.model not in known_m:
                raise ValueError(f"alias {name!r} points at unknown model {a.model!r}")
            for f in a.fallbacks or []:
                if f not in known_m:
                    raise ValueError(f"alias {name!r} fallback {f!r} is not a registered model")
        return self
