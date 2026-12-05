"""GET /v1/models and GET /v1/models/{id}: only models that are enabled and whose provider is
configured are listed (plus aliases that resolve to such models)."""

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


def _listing(request: Request) -> list[dict[str, Any]]:
    gw = get_gateway(request)
    out = []
    for m in gw.registry.available():
        out.append(_model_obj(m, gw.providers.get(m.provider).provider_type))
    for name, alias in gw.registry.aliases.items():
        if gw.registry.is_available(alias.model):
            out.append({"id": name, "object": "model", "created": 0, "owned_by": "routy",
                        "routy": {"alias_for": alias.model}})
    return out


@router.get("/models")
async def list_models(request: Request, _ctx: RequestContext = Depends(require_inference_key)):
    return {"object": "list", "data": _listing(request)}


@router.get("/models/{model_id:path}")
async def get_model(model_id: str, request: Request, _ctx: RequestContext = Depends(require_inference_key)):
    for m in _listing(request):
        if m["id"] == model_id:
            return m
    raise ModelNotFoundError(model_id)
