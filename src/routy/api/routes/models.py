"""GET /v1/models and GET /v1/models/{id}: only models that are enabled and whose provider is
usable *by the caller's organization* (its BYOK keys, or the platform keys if it may use them) are
listed, plus aliases that resolve to such models."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request

from ...core.exceptions import ModelNotFoundError
from ...core.request_context import RequestContext
from ...registry.schemas import ModelConfig
from ..deps import get_gateway, require_inference_key

router = APIRouter(prefix="/v1", tags=["models"])


def _model_obj(m: ModelConfig, owner: str) -> dict[str, Any]:
    return {"id": m.id, "object": "model", "created": 0, "owned_by": owner,
            "routy": {"provider": m.provider, "capabilities": m.capabilities.model_dump(),
                      "context_window": m.metadata.context_window,
                      "max_output_tokens": m.metadata.max_output_tokens}}


async def _listing(request: Request, ctx: RequestContext) -> list[dict[str, Any]]:
    gw = get_gateway(request)
    tenant = await gw.tenant_providers.for_org(ctx.org_id)
    usable = tenant.is_usable if tenant else None
    out = []
    for m in gw.registry.available(usable):
        out.append(_model_obj(m, gw.providers.get(m.provider).provider_type))
    for name, alias in gw.registry.aliases.items():
        if gw.registry.is_available(alias.model, usable):
            out.append({"id": name, "object": "model", "created": 0, "owned_by": "routy",
                        "routy": {"alias_for": alias.model}})
    learned = gw.learned
    if learned is not None and learned.engine is not None:
        cands = [m for m in learned.engine.artifact.models if gw.registry.is_available(m, usable)]
        if cands:
            from ...routing.learned_router import AUTO_MODEL, VIRTUAL_MODELS
            for name, mode in [*VIRTUAL_MODELS.items(), (AUTO_MODEL, "project default")]:
                out.append({"id": name, "object": "model", "created": 0, "owned_by": "routy",
                            "routy": {"learned_policy": mode, "router_version": learned.engine.version,
                                      "candidates": cands}})
    return out


@router.get("/models")
async def list_models(request: Request, ctx: RequestContext = Depends(require_inference_key)):
    return {"object": "list", "data": await _listing(request, ctx)}


@router.get("/models/{model_id:path}")
async def get_model(model_id: str, request: Request, ctx: RequestContext = Depends(require_inference_key)):
    for m in await _listing(request, ctx):
        if m["id"] == model_id:
            return m
    raise ModelNotFoundError(model_id)
