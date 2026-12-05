"""Per-organization provider resolution (BYOK).

``TenantProviderResolver.for_org`` returns ``None`` when the organization sees exactly the platform's
providers (it may use the platform keys and has no credentials of its own: the default org). Otherwise
it returns a ``TenantProviders`` view in which each of the organization's credentials replaces the
platform instance of that provider.

Decrypted secrets exist only inside the provider instances held in this in-memory cache. Entries
expire after ``ttl`` seconds; any credential change made through this process evicts the
organization's entry immediately.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass

from ..core.crypto import CryptoError, SecretBox, credential_aad
from ..db.tenancy import TenancyRepository, TenantScope
from ..providers.base import BaseLLMProvider
from ..providers.registry import ProviderRegistry, TenantProviders
from ..registry.schemas import ProviderConfig, ProviderType

log = logging.getLogger(__name__)

# Provider types whose base URL a tenant may override (custom OpenAI-compatible endpoints).
BASE_URL_OVERRIDABLE = {ProviderType.OPENAI_COMPATIBLE}


def tenant_provider_config(base: ProviderConfig, base_url: str | None) -> ProviderConfig:
    update: dict = {"source": "tenant", "allow_private_network": False, "api_key_env": None}
    if base_url:
        update["base_url"] = base_url
    return base.model_copy(update=update)


@dataclass
class _Entry:
    view: TenantProviders | None
    expires: float


class TenantProviderResolver:
    def __init__(self, providers: ProviderRegistry, tenancy: TenancyRepository, box: SecretBox | None, *,
                 ttl: float = 30.0, clock: Callable[[], float] = time.monotonic):
        self.providers = providers
        self.tenancy = tenancy
        self.box = box
        self.ttl = ttl
        self._clock = clock
        self._cache: dict[str, _Entry] = {}

    def invalidate(self, org_id: str | None = None) -> None:
        if org_id is None:
            self._cache.clear()
        else:
            self._cache.pop(org_id, None)

    async def for_org(self, org_id: str | None) -> TenantProviders | None:
        if org_id is None:
            return None
        now = self._clock()
        hit = self._cache.get(org_id)
        if hit is not None and hit.expires > now:
            return hit.view
        view = await self._build(org_id)
        self._cache[org_id] = _Entry(view, now + self.ttl)
        return view

    async def _build(self, org_id: str) -> TenantProviders | None:
        org = await self.tenancy.get_org(org_id)
        if org is None:
            return TenantProviders(self.providers, {}, allow_platform_keys=False)
        creds = await self.tenancy.list_credentials(TenantScope(org_id))
        if not creds and org.allow_platform_keys:
            return None
        overrides: dict[str, BaseLLMProvider] = {}
        blocked: set[str] = set()
        for c in creds:
            base = self.providers.find(c.provider_id)
            if base is None:
                continue  # the platform removed this provider; the credential is inert
            if self.box is None:
                log.error("BYOK credential present but ROUTY_MASTER_KEYS is not set; provider disabled for org",
                          extra={"org_id": org_id, "provider": c.provider_id})
                blocked.add(c.provider_id)
                continue
            try:
                secret = self.box.decrypt(c.encrypted_secret, credential_aad(org_id, c.id, c.provider_id))
                overrides[c.provider_id] = self.providers.build(tenant_provider_config(base.config, c.base_url),
                                                                api_key=secret)
            except (CryptoError, ValueError) as e:
                log.error("BYOK credential unusable; provider disabled for org",
                          extra={"org_id": org_id, "provider": c.provider_id, "detail": type(e).__name__})
                blocked.add(c.provider_id)
        return TenantProviders(self.providers, overrides, org.allow_platform_keys, blocked=blocked)
