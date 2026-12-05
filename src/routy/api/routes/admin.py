"""Global registry administration (platform admin key, ROUTY_ADMIN_API_KEY). Never returns secrets.

Providers, models and prices here are process-global and shared by every organization, so only the
platform admin may change them. Organization-scoped administration lives in ``tenancy.py``."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Body, Depends, Query, Request
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ...registry.schemas import (
    Capabilities,
    ModelConfig,
    ModelMetadata,
    PriceVersion,
    ProviderConfig,
    ProviderType,
)
from ..deps import OrgActor, get_gateway, not_found, require_admin_key, require_org_admin

router = APIRouter(prefix="/admin", tags=["admin"])
PlatformAdmin = Depends(require_admin_key)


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


class CredentialCreate(BaseModel):
    """BYOK: the organization's own key for an existing provider. Write-only: never returned."""

    model_config = ConfigDict(extra="forbid")

    provider: str
    api_key: str = Field(min_length=8, max_length=4096, repr=False)
    base_url: str | None = None


class CredentialUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    api_key: str | None = Field(None, min_length=8, max_length=4096, repr=False)
    base_url: str | None = None


def _validate(model: type[BaseModel], data: Any) -> Any:
    try:
        return model.model_validate(data)
    except ValidationError as e:
        raise RequestValidationError(e.errors(include_input=False)) from None


def _global_view(a: OrgActor) -> bool:
    """A platform admin without X-Routy-Organization manages the global registry (Phase 1 API)."""
    return a.principal.is_platform_admin and a.org_id is None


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
async def list_providers(request: Request, a: OrgActor = Depends(require_org_admin),
                         check: bool = Query(False, description="probe each provider (GET /models)")):
    """Global registry (bare platform admin) or the organization's view: which providers it can use,
    with its BYOK credential metadata (never the secret)."""
    gw = get_gateway(request)
    if not _global_view(a):
        return {"object": "list", "data": await gw.org_providers(a.scope)}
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
async def create_provider(request: Request, a: OrgActor = Depends(require_org_admin),
                          body: dict[str, Any] = Body(...)):
    """Bare platform admin: register a global OpenAI-compatible endpoint (key by env var name).
    Organization: store a BYOK credential for an existing provider (encrypted at rest)."""
    gw = get_gateway(request)
    if _global_view(a):
        pc = _validate(ProviderCreate, body)
        cfg = ProviderConfig(id=pc.id, type=ProviderType.OPENAI_COMPATIBLE, base_url=pc.base_url,
                             api_key_env=pc.api_key_env, timeout=pc.timeout, stream_usage=pc.stream_usage,
                             unsupported_params=pc.unsupported_params, source="admin")  # type: ignore[arg-type]
        return await gw.register_provider(cfg)
    cc = _validate(CredentialCreate, body)
    view, _ = await gw.put_credential(a.scope, cc.provider, api_key=cc.api_key, base_url=cc.base_url,
                                      set_base_url=cc.base_url is not None, actor=a.actor)
    return view


@router.put("/providers/{provider_id}")
async def put_credential(provider_id: str, body: CredentialUpdate, request: Request,
                         a: OrgActor = Depends(require_org_admin)):
    """Create or update the organization's credential for a provider (rotate the key, change base_url)."""
    view, _ = await get_gateway(request).put_credential(
        a.scope, provider_id, api_key=body.api_key, base_url=body.base_url,
        set_base_url="base_url" in body.model_fields_set, actor=a.actor)
    return view


@router.delete("/providers/{provider_id}")
async def delete_credential(provider_id: str, request: Request, a: OrgActor = Depends(require_org_admin)):
    if not await get_gateway(request).delete_credential(a.scope, provider_id, a.actor):
        raise not_found("Credential")
    return {"deleted": True, "provider": provider_id}


@router.post("/providers/{provider_id}/test")
async def test_credential(provider_id: str, request: Request, a: OrgActor = Depends(require_org_admin)):
    """Connectivity test with the organization's own credential."""
    return await get_gateway(request).test_credential(a.scope, provider_id, a.actor)


@router.get("/models")
async def list_models(request: Request, _p=PlatformAdmin):
    gw = get_gateway(request)
    return {"object": "list", "data": [_model_view(gw, m) for m in gw.registry.all()],
            "aliases": {k: v.model_dump() for k, v in gw.registry.aliases.items()}}


@router.post("/models", status_code=201)
async def create_model(body: ModelCreate, request: Request, _p=PlatformAdmin):
    gw = get_gateway(request)
    m = await gw.register_model(ModelConfig(**body.model_dump(), source="admin"))
    return _model_view(gw, m)


@router.patch("/models/{model_id:path}")
async def patch_model(model_id: str, body: ModelPatch, request: Request, _p=PlatformAdmin):
    gw = get_gateway(request)
    return _model_view(gw, await gw.set_model_enabled(model_id, body.enabled))


@router.post("/pricing/{model_id:path}", status_code=201)
async def add_price(model_id: str, body: PriceVersion, request: Request, _p=PlatformAdmin):
    """Add a new price version (never edits history)."""
    gw = get_gateway(request)
    return _model_view(gw, await gw.add_price(model_id, body))
