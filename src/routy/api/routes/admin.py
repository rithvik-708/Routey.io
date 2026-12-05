"""Administrative API (requires ROUTY_ADMIN_API_KEY). Never returns secrets."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, ConfigDict

from ...registry.schemas import (
    Capabilities,
    ModelConfig,
    ModelMetadata,
    PriceVersion,
    ProviderConfig,
    ProviderType,
)
from ..deps import get_gateway, require_admin_key

router = APIRouter(prefix="/admin", tags=["admin"], dependencies=[Depends(require_admin_key)])


class ProviderCreate(BaseModel):
    """Register an OpenAI-compatible custom endpoint. The key is referenced by env var name;
    secrets are never accepted over the API (Phase 2 adds encrypted BYOK storage)."""

    model_config = ConfigDict(extra="forbid")

    id: str
    base_url: str
    api_key_env: str | None = None
    timeout: float | None = None
    stream_usage: bool = True
    unsupported_params: str = "reject"


class ModelCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    provider: str
    provider_model_id: str
    enabled: bool = True
    capabilities: Capabilities = Capabilities()
    pricing: list[PriceVersion] = []
    fallbacks: list[str] = []
    metadata: ModelMetadata = ModelMetadata()


class ModelPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool


def _model_view(gw, m: ModelConfig) -> dict[str, Any]:
    price = m.price_at()
    return {**m.model_dump(mode="json"), "available": gw.registry.is_available(m.id),
            "current_price": price.model_dump(mode="json") if price else None}


@router.get("/providers")
async def list_providers(request: Request, check: bool = Query(False, description="probe each provider (GET /models)")):
    gw = get_gateway(request)
    health = await gw.provider_health() if check else {}
    out = []
    for p in gw.providers.all():
        d = gw.providers.describe(p)
        d["models"] = [m.id for m in gw.registry.by_provider(p.config.id)]
        if check:
            d["health"] = health.get(p.config.id)
        out.append(d)
    return {"object": "list", "data": out}


@router.post("/providers", status_code=201)
async def create_provider(body: ProviderCreate, request: Request):
    gw = get_gateway(request)
    cfg = ProviderConfig(id=body.id, type=ProviderType.OPENAI_COMPATIBLE, base_url=body.base_url,
                         api_key_env=body.api_key_env, timeout=body.timeout, stream_usage=body.stream_usage,
                         unsupported_params=body.unsupported_params, source="admin")  # type: ignore[arg-type]
    return await gw.register_provider(cfg)


@router.get("/models")
async def list_models(request: Request):
    gw = get_gateway(request)
    return {"object": "list", "data": [_model_view(gw, m) for m in gw.registry.all()],
            "aliases": {k: v.model_dump() for k, v in gw.registry.aliases.items()}}


@router.post("/models", status_code=201)
async def create_model(body: ModelCreate, request: Request):
    gw = get_gateway(request)
    m = await gw.register_model(ModelConfig(**body.model_dump(), source="admin"))
    return _model_view(gw, m)


@router.patch("/models/{model_id:path}")
async def patch_model(model_id: str, body: ModelPatch, request: Request):
    gw = get_gateway(request)
    return _model_view(gw, await gw.set_model_enabled(model_id, body.enabled))


@router.post("/pricing/{model_id:path}", status_code=201)
async def add_price(model_id: str, body: PriceVersion, request: Request):
    """Add a new price version (never edits history)."""
    gw = get_gateway(request)
    return _model_view(gw, await gw.add_price(model_id, body))


@router.get("/telemetry/summary")
async def telemetry_summary(request: Request, window_hours: float = Query(24.0, gt=0, le=24 * 90)):
    gw = get_gateway(request)
    await gw.collector.flush(timeout=2.0)
    return await asyncio.to_thread(gw.repo.summary, window_hours, gw.settings.percentile_sample_limit)


@router.get("/telemetry/requests")
async def telemetry_requests(request: Request, limit: int = Query(50, ge=1, le=500)):
    gw = get_gateway(request)
    await gw.collector.flush(timeout=2.0)
    return {"object": "list", "data": await asyncio.to_thread(gw.repo.recent, limit)}
