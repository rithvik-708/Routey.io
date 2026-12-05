"""Provider registry: builds provider instances from configuration and resolves credentials.

Adding a provider type = implement ``BaseLLMProvider`` and call ``register_provider_type``.
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

from ..config.settings import get_secret
from ..core.security import EndpointNotAllowed, validate_endpoint_url
from ..registry.schemas import ProviderConfig, ProviderType
from .anthropic import AnthropicProvider
from .base import BaseLLMProvider
from .gemini import GeminiProvider
from .groq import GroqProvider
from .nvidia_nim import NvidiaNIMProvider
from .openai import OpenAIProvider
from .openai_compatible import OpenAICompatibleProvider

log = logging.getLogger(__name__)

PROVIDER_TYPES: dict[str, type[BaseLLMProvider]] = {
    ProviderType.OPENAI: OpenAIProvider,
    ProviderType.NVIDIA_NIM: NvidiaNIMProvider,
    ProviderType.GEMINI: GeminiProvider,
    ProviderType.ANTHROPIC: AnthropicProvider,
    ProviderType.GROQ: GroqProvider,
    ProviderType.OPENAI_COMPATIBLE: OpenAICompatibleProvider,
}

DEFAULT_KEY_ENV = {
    ProviderType.OPENAI: "OPENAI_API_KEY",
    ProviderType.NVIDIA_NIM: "NVIDIA_NIM_API_KEY",
    ProviderType.GEMINI: "GEMINI_API_KEY",
    ProviderType.ANTHROPIC: "ANTHROPIC_API_KEY",
    ProviderType.GROQ: "GROQ_API_KEY",
}


def register_provider_type(type_name: str, cls: type[BaseLLMProvider]) -> None:
    PROVIDER_TYPES[type_name] = cls


class ProviderRegistry:
    def __init__(self, client: httpx.AsyncClient, *, allow_private_endpoints: bool = False):
        self.client = client
        self.allow_private_endpoints = allow_private_endpoints
        self._providers: dict[str, BaseLLMProvider] = {}

    def build(self, config: ProviderConfig) -> BaseLLMProvider:
        cls = PROVIDER_TYPES.get(config.type)
        if cls is None:
            raise ValueError(f"unknown provider type {config.type!r}")
        if config.api_key_env is None and config.type in DEFAULT_KEY_ENV:
            config = config.model_copy(update={"api_key_env": DEFAULT_KEY_ENV[config.type]})
        provider = cls(config, get_secret(config.api_key_env), self.client)
        if not provider.uses_default_endpoint:
            # Any non-default endpoint is validated (statically here, with DNS before each request).
            try:
                validate_endpoint_url(provider.base_url, allow_private=self.private_allowed(config))
            except EndpointNotAllowed as e:
                raise ValueError(f"provider {config.id!r}: base_url not allowed: {e}") from None
        return provider

    def private_allowed(self, config: ProviderConfig) -> bool:
        return self.allow_private_endpoints or (config.allow_private_network and config.source == "config")

    def add(self, config: ProviderConfig, *, replace: bool = False) -> BaseLLMProvider:
        if config.id in self._providers and not replace:
            raise ValueError(f"provider {config.id!r} already exists")
        provider = self.build(config)
        self._providers[config.id] = provider
        log.info("provider loaded", extra={"provider": config.id, "provider_type": config.type,
                                           "configured": provider.is_configured, "enabled": config.enabled})
        return provider

    def get(self, provider_id: str) -> BaseLLMProvider:
        return self._providers[provider_id]

    def find(self, provider_id: str) -> BaseLLMProvider | None:
        return self._providers.get(provider_id)

    def ids(self) -> set[str]:
        return set(self._providers)

    def all(self) -> list[BaseLLMProvider]:
        return list(self._providers.values())

    def is_usable(self, provider_id: str) -> bool:
        p = self._providers.get(provider_id)
        return bool(p and p.config.enabled and p.is_configured)

    def needs_ssrf_check(self, provider_id: str) -> bool:
        p = self._providers[provider_id]
        return not p.uses_default_endpoint

    def describe(self, provider: BaseLLMProvider) -> dict[str, Any]:
        """Public metadata. Never includes secrets: only whether the key env var is set."""
        c = provider.config
        return {
            "id": c.id, "type": str(c.type), "base_url": provider.base_url, "enabled": c.enabled,
            "api_key_env": c.api_key_env, "api_key_configured": bool(provider.api_key),
            "configured": provider.is_configured, "usable": self.is_usable(c.id),
            "supports_completions": provider.supports_completions, "timeout": c.timeout,
            "stream_usage": c.stream_usage, "unsupported_params": c.unsupported_params,
            "allow_private_network": self.private_allowed(c), "source": c.source,
        }
