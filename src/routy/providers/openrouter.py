"""OpenRouter (OpenAI-compatible aggregator at openrouter.ai/api/v1).

Model ids are namespaced upstream (``openai/gpt-oss-20b``, ``meta-llama/...``), so Routy model ids
look like ``openrouter/openai/gpt-oss-20b``. Usage is returned in responses and, with
``stream_options.include_usage``, in the final streamed chunk.
"""

from __future__ import annotations

from .openai_compatible import OpenAICompatibleProvider


class OpenRouterProvider(OpenAICompatibleProvider):
    provider_type = "openrouter"
    default_base_url = "https://openrouter.ai/api/v1"
    supports_completions = False

    @property
    def requires_api_key(self) -> bool:
        return True
