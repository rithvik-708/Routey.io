"""Mistral AI (OpenAI-compatible chat completions at api.mistral.ai/v1).

Mistral returns usage in non-streaming responses and in the final streamed chunk. Legacy
``/completions`` is not offered (FIM uses a different endpoint), so it is disabled here.
"""

from __future__ import annotations

from .openai_compatible import OpenAICompatibleProvider


class MistralProvider(OpenAICompatibleProvider):
    provider_type = "mistral"
    default_base_url = "https://api.mistral.ai/v1"
    supports_completions = False

    @property
    def requires_api_key(self) -> bool:
        return True
