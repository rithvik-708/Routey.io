"""OpenAI provider (api.openai.com). Speaks the OpenAI API natively, so it is a thin subclass."""

from __future__ import annotations

from .openai_compatible import OpenAICompatibleProvider


class OpenAIProvider(OpenAICompatibleProvider):
    provider_type = "openai"
    default_base_url = "https://api.openai.com/v1"
    supports_completions = True

    @property
    def requires_api_key(self) -> bool:
        return True
