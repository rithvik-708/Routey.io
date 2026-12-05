"""Centralised, dynamically mutable model registry.

Routy model ids (``nvidia/llama-3.3-70b``) are public and stable; ``provider_model_id`` is what is
sent upstream. A model is *available* when it is enabled, its provider is enabled, and its
provider has credentials. Availability is evaluated against the provider registry at call time,
so adding a key and restarting is enough to light up a provider's models.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Iterable
from datetime import UTC, datetime

from .schemas import AliasConfig, FallbackPolicy, ModelConfig, PriceVersion

log = logging.getLogger(__name__)

AvailabilityFn = Callable[[str], bool]  # provider id -> usable (enabled + credentialed)


class ModelRegistry:
    def __init__(self, models: Iterable[ModelConfig] = (), aliases: dict[str, AliasConfig] | None = None,
                 fallback_policy: FallbackPolicy | None = None,
                 provider_available: AvailabilityFn | None = None,
                 known_providers: Callable[[], set[str]] | None = None):
        self._lock = threading.RLock()
        self._models: dict[str, ModelConfig] = {}
        self._aliases: dict[str, AliasConfig] = dict(aliases or {})
        self.fallback_policy = fallback_policy or FallbackPolicy()
        self._provider_available = provider_available or (lambda _pid: True)
        self._known_providers = known_providers
        for m in models:
            self._models[m.id] = m

    # ------------------------------------------------------------------ mutation
    def register(self, model: ModelConfig, *, overwrite: bool = False) -> ModelConfig:
        with self._lock:
            if model.id in self._models and not overwrite:
                raise ValueError(f"model {model.id!r} is already registered")
            if model.id in self._aliases:
                raise ValueError(f"model id {model.id!r} collides with an alias")
            if self._known_providers is not None and model.provider not in self._known_providers():
                raise ValueError(f"model {model.id!r} references unknown provider {model.provider!r}")
            for f in model.fallbacks:
                if f not in self._models:
                    raise ValueError(f"fallback {f!r} is not a registered model")
            self._models[model.id] = model
        log.info("model registered", extra={"model": model.id, "provider": model.provider})
        return model

    def set_enabled(self, model_id: str, enabled: bool) -> ModelConfig:
        with self._lock:
            m = self.get(model_id)
            updated = m.model_copy(update={"enabled": enabled})
            self._models[model_id] = updated
            return updated

    def add_price(self, model_id: str, price: PriceVersion) -> ModelConfig:
        with self._lock:
            m = self.get(model_id)
            if any(p.effective_from == price.effective_from for p in m.pricing):
                raise ValueError(f"a price version effective {price.effective_from} already exists")
            updated = m.model_copy(update={"pricing": [*m.pricing, price]})
            self._models[model_id] = updated
            return updated

    def put_price(self, model_id: str, price: PriceVersion) -> ModelConfig:
        """Add a price version, replacing one with the same ``effective_from`` (price sync)."""
        with self._lock:
            m = self.get(model_id)
            others = [p for p in m.pricing if p.effective_from != price.effective_from]
            updated = m.model_copy(update={"pricing": [*others, price]})
            self._models[model_id] = updated
            return updated

    # -------------------------------------------------------------------- access
    def get(self, model_id: str) -> ModelConfig:
        try:
            return self._models[model_id]
        except KeyError:
            raise KeyError(model_id) from None

    def find(self, model_id: str) -> ModelConfig | None:
        return self._models.get(model_id)

    def __contains__(self, model_id: object) -> bool:
        return model_id in self._models

    def __len__(self) -> int:
        return len(self._models)

    def all(self) -> list[ModelConfig]:
        return list(self._models.values())

    def alias(self, name: str) -> AliasConfig | None:
        return self._aliases.get(name)

    @property
    def aliases(self) -> dict[str, AliasConfig]:
        return dict(self._aliases)

    def is_available(self, model_id: str, provider_usable: AvailabilityFn | None = None) -> bool:
        """Enabled and its provider usable. ``provider_usable`` overrides the global check with a
        tenant's view (its BYOK credentials and whether it may use the platform's keys)."""
        m = self._models.get(model_id)
        check = provider_usable or self._provider_available
        return bool(m and m.enabled and check(m.provider))

    def available(self, provider_usable: AvailabilityFn | None = None) -> list[ModelConfig]:
        return [m for m in self._models.values() if self.is_available(m.id, provider_usable)]

    def by_provider(self, provider_id: str) -> list[ModelConfig]:
        return [m for m in self._models.values() if m.provider == provider_id]

    def price_at(self, model_id: str, when: datetime | None = None) -> PriceVersion | None:
        m = self._models.get(model_id)
        return m.price_at(when or datetime.now(UTC)) if m else None
