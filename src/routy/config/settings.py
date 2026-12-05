"""Process-level settings (environment variables).

Secrets (gateway keys, provider keys) come only from the environment. Provider keys are looked
up by *name* (``api_key_env`` in the YAML config), so the config file never contains secrets.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Canonical provider secret name -> accepted env var names (first non-empty wins).
# The aliases keep an existing Orco-ai style .env working.
ENV_ALIASES: dict[str, tuple[str, ...]] = {
    "NVIDIA_NIM_API_KEY": ("NVIDIA_NIM_API_KEY", "NVIDIA_API_KEY", "NIM_API", "NIM_API_KEY"),
    "GEMINI_API_KEY": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "GROQ_API_KEY": ("GROQ_API_KEY", "GROQ_API"),
    "OPENAI_API_KEY": ("OPENAI_API_KEY",),
    "ANTHROPIC_API_KEY": ("ANTHROPIC_API_KEY",),
    "MISTRAL_API_KEY": ("MISTRAL_API_KEY",),
    "OPENROUTER_API_KEY": ("OPENROUTER_API_KEY", "OPEN_ROUTER"),
}

MIN_KEY_LENGTH = 16


def load_dotenv(path: str | Path = ".env", override: bool = False) -> None:
    """Minimal .env loader (ported from Orco-ai core.config). Never logs values.

    Needed because provider keys are resolved dynamically by name, so they must be present in
    ``os.environ`` (pydantic-settings only reads its own declared fields from .env)."""
    p = Path(path)
    if not p.exists():
        return
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key, val = key.strip(), val.strip().strip("'\"")
        if override or not os.environ.get(key):
            os.environ[key] = val


def get_secret(name: str | None) -> str | None:
    if not name:
        return None
    for alias in ENV_ALIASES.get(name, (name,)):
        val = os.environ.get(alias)
        if val:
            return val
    return None


def _split(v: str | None) -> list[str]:
    return [p.strip() for p in (v or "").split(",") if p.strip()]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", populate_by_name=True,
                                      hide_input_in_errors=True)  # never echo secrets in errors

    env: Literal["development", "production", "test"] = Field("development", validation_alias="ROUTY_ENV")

    # --- gateway authentication -----------------------------------------------------------
    api_key: str | None = Field(None, validation_alias="ROUTY_API_KEY")
    api_keys_csv: str | None = Field(None, validation_alias="ROUTY_API_KEYS")
    admin_api_key: str | None = Field(None, validation_alias="ROUTY_ADMIN_API_KEY")
    # Pepper for HMAC-hashing database API keys. Unset: derived from ROUTY_ADMIN_API_KEY (warned).
    key_pepper: str | None = Field(None, validation_alias="ROUTY_KEY_PEPPER")
    auth_cache_ttl: float = Field(30.0, ge=0, le=3600, validation_alias="ROUTY_AUTH_CACHE_TTL")
    # BYOK master keys: "v2:<base64 32 bytes>,v1:<...>" (first = active). Unset: BYOK disabled.
    master_keys: str | None = Field(None, validation_alias="ROUTY_MASTER_KEYS")

    # --- config & persistence ----------------------------------------------------------------
    config_path: str = Field("configs/routy.yaml", validation_alias="ROUTY_CONFIG")
    database_url: str = Field("sqlite:///./data/routy.db", validation_alias="DATABASE_URL")
    auto_migrate: bool = Field(True, validation_alias="ROUTY_AUTO_MIGRATE")

    # --- execution -------------------------------------------------------------------------
    default_timeout: float = Field(30.0, gt=0, validation_alias="ROUTY_DEFAULT_TIMEOUT")
    request_deadline: float = Field(120.0, gt=0, validation_alias="ROUTY_REQUEST_DEADLINE")
    max_retries: int = Field(2, ge=0, le=10, validation_alias="ROUTY_MAX_RETRIES")
    max_total_attempts: int = Field(6, ge=1, le=20, validation_alias="ROUTY_MAX_TOTAL_ATTEMPTS")
    retry_base_delay: float = Field(0.25, ge=0, validation_alias="ROUTY_RETRY_BASE_DELAY")
    retry_max_delay: float = Field(4.0, ge=0, validation_alias="ROUTY_RETRY_MAX_DELAY")
    max_retry_after: float = Field(10.0, ge=0, validation_alias="ROUTY_MAX_RETRY_AFTER")
    retry_budget_ratio: float = Field(0.2, ge=0, le=1, validation_alias="ROUTY_RETRY_BUDGET_RATIO")
    retry_budget_min: int = Field(10, ge=0, validation_alias="ROUTY_RETRY_BUDGET_MIN")

    # --- learned routing (Phase 2C) -----------------------------------------------------------
    learned_routing: bool = Field(True, validation_alias="ROUTY_LEARNED_ROUTING")
    router_artifact: str = Field("artifacts/router-v0.1", validation_alias="ROUTY_ROUTER_ARTIFACT")
    router_threads: int = Field(2, ge=1, le=32, validation_alias="ROUTY_ROUTER_THREADS")

    # --- budgets (Phase 2B) ----------------------------------------------------------------
    budget_default_output_cap: int = Field(4096, ge=1, validation_alias="ROUTY_BUDGET_DEFAULT_OUTPUT_CAP")
    budget_reservation_ttl: float = Field(900.0, ge=30, validation_alias="ROUTY_BUDGET_RESERVATION_TTL")

    # --- telemetry -------------------------------------------------------------------------
    enable_telemetry: bool = Field(True, validation_alias="ROUTY_ENABLE_TELEMETRY")
    log_prompts: bool = Field(False, validation_alias="ROUTY_LOG_PROMPTS")
    telemetry_queue_size: int = Field(10_000, ge=10, validation_alias="ROUTY_TELEMETRY_QUEUE_SIZE")
    percentile_sample_limit: int = Field(5000, ge=10, validation_alias="ROUTY_PERCENTILE_SAMPLE_LIMIT")

    # --- security / limits -----------------------------------------------------------------
    rate_limit_rpm: int = Field(600, ge=0, validation_alias="ROUTY_RATE_LIMIT_RPM")
    max_request_bytes: int = Field(4 * 1024 * 1024, ge=1024, validation_alias="ROUTY_MAX_REQUEST_BYTES")
    allow_private_endpoints: bool = Field(False, validation_alias="ROUTY_ALLOW_PRIVATE_ENDPOINTS")
    metrics_public: bool = Field(False, validation_alias="ROUTY_METRICS_PUBLIC")
    cors_origins_csv: str = Field("", validation_alias="ROUTY_CORS_ORIGINS")

    # --- logging ---------------------------------------------------------------------------
    log_level: str = Field("INFO", validation_alias="ROUTY_LOG_LEVEL")
    log_format: Literal["auto", "json", "text"] = Field("auto", validation_alias="ROUTY_LOG_FORMAT")

    @field_validator("log_level")
    @classmethod
    def _lvl(cls, v: str) -> str:
        return v.upper()

    @property
    def inference_keys(self) -> list[str]:
        keys = _split(self.api_keys_csv)
        if self.api_key:
            keys.append(self.api_key.strip())
        return list(dict.fromkeys(k for k in keys if k))

    @property
    def cors_origins(self) -> list[str]:
        return _split(self.cors_origins_csv)

    @property
    def json_logs(self) -> bool:
        if self.log_format == "auto":
            return self.env == "production"
        return self.log_format == "json"

    @model_validator(mode="after")
    def _validate_security(self) -> Settings:
        """Fail fast at startup on insecure or incomplete auth configuration."""
        keys = self.inference_keys
        if not keys:
            raise ValueError("No gateway API key configured: set ROUTY_API_KEY (or ROUTY_API_KEYS). "
                             "See .env.example.")
        if not self.admin_api_key:
            raise ValueError("ROUTY_ADMIN_API_KEY is required (protects /admin/*). See .env.example.")
        if self.admin_api_key in keys:
            raise ValueError("ROUTY_ADMIN_API_KEY must differ from the inference API keys")
        if self.env == "production":
            short = [k for k in [*keys, self.admin_api_key] if len(k) < MIN_KEY_LENGTH]
            if short:
                raise ValueError(f"In production every gateway key must be at least {MIN_KEY_LENGTH} characters")
            if self.allow_private_endpoints:
                raise ValueError("ROUTY_ALLOW_PRIVATE_ENDPOINTS must not be enabled in production")
        if self.master_keys:
            from ..core.crypto import EnvKeyProvider
            EnvKeyProvider.parse(self.master_keys)  # fail fast on malformed BYOK master keys
        if self.key_pepper is not None and len(self.key_pepper) < 16:
            raise ValueError("ROUTY_KEY_PEPPER must be at least 16 characters")
        if self.retry_max_delay < self.retry_base_delay:
            raise ValueError("ROUTY_RETRY_MAX_DELAY must be >= ROUTY_RETRY_BASE_DELAY")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    load_dotenv()
    return Settings()  # type: ignore[call-arg]
