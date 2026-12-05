"""Groq provider (OpenAI-compatible API at api.groq.com/openai/v1).

Ported from Orco-ai ``inference/groq.py``. Verified there on 2026-11-25: streaming with
``stream_options.include_usage`` returns provider usage in the final chunk; ``completion_tokens``
already includes reasoning tokens. Parameters Groq does not accept are rejected by Groq itself and
surface as a normalised 400 ``invalid_request_error``.
"""

from __future__ import annotations

from .openai_compatible import OpenAICompatibleProvider


class GroqProvider(OpenAICompatibleProvider):
    provider_type = "groq"
    default_base_url = "https://api.groq.com/openai/v1"
    supports_completions = False

    @property
    def requires_api_key(self) -> bool:
        return True
