"""NVIDIA NIM provider (OpenAI-compatible API at integrate.api.nvidia.com).

Ported from Orco-ai ``inference/nim.py``; usage in the final stream chunk via
``stream_options.include_usage`` was exercised there during profiling.
"""

from __future__ import annotations

from .openai_compatible import OpenAICompatibleProvider


class NvidiaNIMProvider(OpenAICompatibleProvider):
    provider_type = "nvidia_nim"
    default_base_url = "https://integrate.api.nvidia.com/v1"
    supports_completions = False

    @property
    def requires_api_key(self) -> bool:
        return True
