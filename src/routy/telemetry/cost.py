"""Cost estimation from configured, versioned pricing.

    cost_usd = (input_per_1m * prompt_tokens + output_per_1m * completion_tokens) / 1e6

(Same formula as Orco-ai ``resource/cost_estimator.token_cost``.) A cost is produced only when
both the provider-reported token counts and both prices are known; otherwise it is ``None``,
never a guess. The price version used is returned so telemetry can snapshot it.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..providers.base import Usage
from ..registry.schemas import PriceVersion

PER_MILLION = 1_000_000.0


@dataclass(frozen=True)
class CostEstimate:
    usd: float | None
    price: PriceVersion | None
    reason: str | None = None   # why usd is None


def estimate_cost(usage: Usage | None, price: PriceVersion | None) -> CostEstimate:
    if price is None:
        return CostEstimate(None, None, "no pricing configured")
    if not price.complete:
        return CostEstimate(None, price, "pricing incomplete")
    if usage is None or usage.source != "provider" or usage.prompt_tokens is None or usage.completion_tokens is None:
        return CostEstimate(None, price, "token usage unavailable")
    assert price.input_per_1m_tokens is not None and price.output_per_1m_tokens is not None
    usd = (price.input_per_1m_tokens * usage.prompt_tokens + price.output_per_1m_tokens * usage.completion_tokens) / PER_MILLION
    return CostEstimate(round(usd, 10), price)
