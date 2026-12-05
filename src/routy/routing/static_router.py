"""Static router: honours the explicitly requested model (or alias) and its configured fallbacks.

It makes no predictions and does not reorder candidates; ``RoutingDecision.estimates`` is empty.
"""

from __future__ import annotations

from ..core.exceptions import GatewayError, InvalidRequestError, ModelNotFoundError
from ..core.request_validator import ChatCompletionRequest
from ..registry.models import ModelRegistry
from ..registry.schemas import ModelConfig
from .base import BaseRouter, RoutingContext, RoutingDecision, SkippedCandidate


def capability_gap(model: ModelConfig, ctx: RoutingContext) -> str | None:
    """Why ``model`` cannot serve this request, or None if it can."""
    caps = model.capabilities
    f = ctx.features
    if f.endpoint == "completions" and not caps.completions:
        return "does not support legacy completions"
    if f.endpoint == "chat.completions" and not caps.chat:
        return "does not support chat completions"
    if f.stream and not caps.streaming:
        return "does not support streaming"
    req = ctx.request
    if isinstance(req, ChatCompletionRequest):
        uses_tools = bool(req.tools) or any(m.role == "tool" or m.tool_calls for m in req.messages)
        if uses_tools and not caps.tools:
            return "does not support tools"
    if f.has_images and not caps.vision:
        return "does not support image inputs"
    return None


class StaticRouter(BaseRouter):
    name = "static"

    def __init__(self, registry: ModelRegistry):
        self.registry = registry

    async def select_model(self, ctx: RoutingContext) -> RoutingDecision:
        requested = ctx.requested_model
        alias = self.registry.alias(requested)
        model_id = alias.model if alias else requested
        model = self.registry.find(model_id)
        if model is None:
            raise ModelNotFoundError(requested)
        if not self.registry.is_available(model.id, ctx.provider_usable):
            raise ModelNotFoundError(requested, "is not currently available (disabled or its provider "
                                                "is not configured)")
        gap = capability_gap(model, ctx)
        if gap:
            code = "unsupported_operation"
            raise GatewayError(400, f"The model '{model.id}' {gap}.", code=code, param="model")

        policy = self.registry.fallback_policy
        opts = ctx.options
        fallback_enabled = policy.enabled and not (opts is not None and opts.fallback is False)
        if opts is not None and opts.fallback_models is not None:
            if not policy.allow_request_override:
                raise InvalidRequestError("Per-request fallback_models are disabled on this gateway.",
                                          param="routy.fallback_models")
            source = opts.fallback_models
        elif alias is not None and alias.fallbacks is not None:
            source = alias.fallbacks
        else:
            source = model.fallbacks

        fallbacks: list[ModelConfig] = []
        skipped: list[SkippedCandidate] = []
        seen = {model.id}
        for fid in source:
            if fid in seen:
                continue  # dedupe; also prevents primary->fallback->primary loops
            seen.add(fid)
            fm = self.registry.find(fid)
            if fm is None:
                skipped.append(SkippedCandidate(fid, "unknown model"))
            elif not self.registry.is_available(fid, ctx.provider_usable):
                skipped.append(SkippedCandidate(fid, "unavailable"))
            elif (g := capability_gap(fm, ctx)) is not None:
                skipped.append(SkippedCandidate(fid, g))
            elif len(fallbacks) >= policy.max_fallbacks:
                skipped.append(SkippedCandidate(fid, "max_fallbacks reached"))
            else:
                fallbacks.append(fm)

        reason = (f"alias '{requested}' resolves to '{model.id}'" if alias else "explicitly requested model")
        if fallbacks and fallback_enabled:
            reason += f"; fallbacks: {', '.join(m.id for m in fallbacks)}"
        elif not fallback_enabled:
            reason += "; fallback disabled"
        return RoutingDecision(primary=model, fallbacks=fallbacks if fallback_enabled else [],
                               strategy=self.name, reason=reason, alias=requested if alias else None,
                               skipped=skipped, fallback_enabled=fallback_enabled)
