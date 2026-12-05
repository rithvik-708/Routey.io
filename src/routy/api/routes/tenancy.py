"""Tenancy APIs.

* ``/platform/orgs``: organizations (platform admin only). Creating one returns its first
  organization-admin key, shown once.
* ``/admin/projects``, ``/admin/keys``, ``/admin/audit``: organization-scoped (organization admin
  key, or the platform admin acting through ``X-Routy-Organization``).
* ``/admin/telemetry/*``: organization-scoped reads (all organizations for a bare platform admin).
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ...core.apikeys import PROJECT_SCOPES, SCOPES, generate_key
from ...core.auth import Principal
from ...core.exceptions import GatewayError, InvalidRequestError
from ...db.tenancy import Conflict, audit_view, key_view, org_view, project_view, slugify, valid_slug
from ..deps import OrgActor, get_gateway, not_found, require_admin_key, require_org_admin

platform = APIRouter(prefix="/platform", tags=["platform"])
org_admin = APIRouter(prefix="/admin", tags=["organization admin"])

PolicyName = Literal["balance", "efficient", "acc"]


def _conflict(e: Conflict) -> GatewayError:
    return GatewayError(409, str(e), code="conflict")


def _slug(slug: str | None, name: str) -> str:
    s = slug or slugify(name)
    if not valid_slug(s):
        raise InvalidRequestError("slug must be lowercase letters, digits and '-' (max 63)", param="slug")
    return s


async def _issue_key(request: Request, actor: OrgActor | None, *, org_id: str, actor_name: str, name: str,
                     project_id: str | None, scopes: list[str], environment: str, fields: dict[str, Any],
                     expires_at: datetime | None) -> dict[str, Any]:
    from ...db.tenancy import TenantScope

    gw = get_gateway(request)
    for _ in range(3):
        gen = generate_key(environment)
        try:
            row = await gw.tenancy.create_key(TenantScope(org_id), project_id=project_id, name=name,
                                              prefix=gen.prefix, hashed_key=gw.hasher.hash(gen.plaintext),
                                              environment=environment, scopes=scopes, fields=fields,
                                              expires_at=expires_at, actor=actor_name)
        except Conflict:
            continue
        except LookupError:
            raise not_found("Project") from None
        return {**key_view(row), "key": gen.plaintext,
                "warning": "Store this key now. It is shown only once and cannot be recovered."}
    raise GatewayError(500, "Could not allocate a unique key prefix.", code="internal_error")


# ================================================================== platform: organizations
class OrgCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=200)
    slug: str | None = None
    allow_platform_keys: bool = False


class OrgPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(None, min_length=1, max_length=200)
    status: Literal["active", "suspended"] | None = None
    allow_platform_keys: bool | None = None


@platform.post("/orgs", status_code=201)
async def create_org(body: OrgCreate, request: Request, p: Principal = Depends(require_admin_key)):
    gw = get_gateway(request)
    actor = f"platform:{p.key_id}"
    try:
        org = await gw.tenancy.create_org(name=body.name, slug=_slug(body.slug, body.name),
                                          allow_platform_keys=body.allow_platform_keys, actor=actor)
    except Conflict as e:
        raise _conflict(e) from None
    key = await _issue_key(request, None, org_id=org.id, actor_name=actor, name="initial admin key",
                           project_id=None, scopes=["admin"], environment="live", fields={}, expires_at=None)
    return {**org_view(org), "admin_key": key}


@platform.get("/orgs")
async def list_orgs(request: Request, _p: Principal = Depends(require_admin_key)):
    gw = get_gateway(request)
    return {"object": "list", "data": [org_view(o) for o in await gw.tenancy.list_orgs()]}


@platform.get("/orgs/{org_id}")
async def get_org(org_id: str, request: Request, _p: Principal = Depends(require_admin_key)):
    org = await get_gateway(request).tenancy.get_org(org_id)
    if org is None:
        raise not_found("Organization")
    return org_view(org)


@platform.patch("/orgs/{org_id}")
async def patch_org(org_id: str, body: OrgPatch, request: Request, p: Principal = Depends(require_admin_key)):
    gw = get_gateway(request)
    changes = body.model_dump(exclude_none=True)
    org = await gw.tenancy.update_org(org_id, changes, actor=f"platform:{p.key_id}")
    if org is None:
        raise not_found("Organization")
    gw.auth.invalidate()  # suspension must take effect on cached keys
    return org_view(org)


@platform.post("/credentials/reencrypt")
async def reencrypt_credentials(request: Request, _p: Principal = Depends(require_admin_key)):
    """Re-encrypt every BYOK credential under the active master key (run after key rotation)."""
    return await get_gateway(request).reencrypt_credentials()


# ======================================================================= org: projects
class ProjectSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    default_policy: PolicyName | None = None
    escalation_model: str | None = None
    baseline_model: str | None = None
    log_bodies: bool | None = None
    shadow_mode: bool | None = None
    cache_enabled: bool | None = None
    cache_ttl_s: int | None = Field(None, ge=1, le=7 * 86400)


class ProjectCreate(ProjectSettings):
    name: str = Field(min_length=1, max_length=200)
    slug: str | None = None


class ProjectPatch(ProjectSettings):
    name: str | None = Field(None, min_length=1, max_length=200)
    status: Literal["active", "archived"] | None = None


def _check_models(request: Request, body: ProjectSettings) -> None:
    gw = get_gateway(request)
    for field in ("escalation_model", "baseline_model"):
        mid = getattr(body, field)
        if mid is not None and mid not in gw.registry:
            raise InvalidRequestError(f"unknown model {mid!r}", param=field)


@org_admin.get("/projects")
async def list_projects(request: Request, a: OrgActor = Depends(require_org_admin)):
    rows = await get_gateway(request).tenancy.list_projects(a.scope)
    return {"object": "list", "data": [project_view(r) for r in rows]}


@org_admin.post("/projects", status_code=201)
async def create_project(body: ProjectCreate, request: Request, a: OrgActor = Depends(require_org_admin)):
    _check_models(request, body)
    fields = body.model_dump(exclude_none=True, exclude={"name", "slug"})
    try:
        row = await get_gateway(request).tenancy.create_project(a.scope, slug=_slug(body.slug, body.name),
                                                                name=body.name, fields=fields, actor=a.actor)
    except Conflict as e:
        raise _conflict(e) from None
    return project_view(row)


@org_admin.get("/projects/{project_id}")
async def get_project(project_id: str, request: Request, a: OrgActor = Depends(require_org_admin)):
    row = await get_gateway(request).tenancy.get_project(a.scope, project_id)
    if row is None:
        raise not_found("Project")
    return project_view(row)


@org_admin.patch("/projects/{project_id}")
async def patch_project(project_id: str, body: ProjectPatch, request: Request,
                        a: OrgActor = Depends(require_org_admin)):
    _check_models(request, body)
    changes = body.model_dump(exclude_unset=True)
    row = await get_gateway(request).tenancy.update_project(a.scope, project_id, changes, actor=a.actor)
    if row is None:
        raise not_found("Project")
    return project_view(row)


# ======================================================================= org: API keys
class KeyLimits(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rpm: int | None = Field(None, ge=1, le=1_000_000)
    tpm: int | None = Field(None, ge=1, le=1_000_000_000)
    monthly_budget_usd: float | None = Field(None, ge=0)
    budget_action: Literal["reject", "downgrade"] | None = None
    cache_enabled: bool | None = None
    shadow_mode: bool | None = None


class KeyCreate(KeyLimits):
    name: str = Field(min_length=1, max_length=200)
    project_id: str | None = None
    scopes: list[str] = ["inference"]
    environment: Literal["live", "test"] = "live"
    expires_at: datetime | None = None

    @field_validator("scopes")
    @classmethod
    def _scopes(cls, v: list[str]) -> list[str]:
        bad = [s for s in v if s not in SCOPES]
        if bad or not v:
            raise ValueError(f"scopes must be a non-empty subset of {list(SCOPES)}")
        return sorted(set(v))


class KeyPatch(KeyLimits):
    name: str | None = Field(None, min_length=1, max_length=200)


@org_admin.get("/keys")
async def list_keys(request: Request, a: OrgActor = Depends(require_org_admin),
                    project_id: str | None = None, include_revoked: bool = False):
    rows = await get_gateway(request).tenancy.list_keys(a.scope, project_id, include_revoked)
    return {"object": "list", "data": [key_view(r) for r in rows]}


@org_admin.post("/keys", status_code=201)
async def create_key(body: KeyCreate, request: Request, a: OrgActor = Depends(require_org_admin)):
    needs_project = bool(PROJECT_SCOPES & set(body.scopes))
    if needs_project and body.project_id is None:
        raise InvalidRequestError("keys with 'inference' or 'route_only' scope need a project_id",
                                  param="project_id")
    if body.expires_at is not None:
        exp = body.expires_at if body.expires_at.tzinfo else body.expires_at.replace(tzinfo=UTC)
        if exp <= datetime.now(UTC):
            raise InvalidRequestError("expires_at must be in the future", param="expires_at")
    fields = body.model_dump(exclude_none=True, include=set(KeyLimits.model_fields))
    return await _issue_key(request, a, org_id=a.scope.org_id, actor_name=a.actor, name=body.name,
                            project_id=body.project_id, scopes=body.scopes, environment=body.environment,
                            fields=fields, expires_at=body.expires_at)


@org_admin.get("/keys/{key_id}")
async def get_key(key_id: str, request: Request, a: OrgActor = Depends(require_org_admin)):
    row = await get_gateway(request).tenancy.get_key(a.scope, key_id)
    if row is None:
        raise not_found("API key")
    return key_view(row)


@org_admin.patch("/keys/{key_id}")
async def patch_key(key_id: str, body: KeyPatch, request: Request, a: OrgActor = Depends(require_org_admin)):
    gw = get_gateway(request)
    row = await gw.tenancy.update_key(a.scope, key_id, body.model_dump(exclude_unset=True), actor=a.actor)
    if row is None:
        raise not_found("API key")
    gw.auth.invalidate()
    return key_view(row)


@org_admin.delete("/keys/{key_id}")
async def revoke_key(key_id: str, request: Request, a: OrgActor = Depends(require_org_admin)):
    gw = get_gateway(request)
    row = await gw.tenancy.revoke_key(a.scope, key_id, actor=a.actor)
    if row is None:
        raise not_found("API key")
    gw.auth.invalidate()
    return key_view(row)


@org_admin.post("/keys/{key_id}/rotate", status_code=201)
async def rotate_key(key_id: str, request: Request, a: OrgActor = Depends(require_org_admin)):
    """Issue a replacement key with the same settings and revoke the old one."""
    gw = get_gateway(request)
    old = await gw.tenancy.get_key(a.scope, key_id)
    if old is None or old.revoked_at is not None:
        raise not_found("API key")
    fields = {f: getattr(old, f) for f in KeyLimits.model_fields if getattr(old, f) is not None}
    new = await _issue_key(request, a, org_id=a.scope.org_id, actor_name=a.actor, name=old.name,
                           project_id=old.project_id, scopes=list(old.scopes), environment=old.environment,
                           fields=fields, expires_at=old.expires_at)
    await gw.tenancy.revoke_key(a.scope, key_id, actor=a.actor)
    gw.auth.invalidate()
    return {**new, "replaces": key_id}


# ========================================================================== org: audit
@org_admin.get("/audit")
async def list_audit(request: Request, a: OrgActor = Depends(require_org_admin),
                     limit: int = Query(100, ge=1, le=1000)):
    rows = await get_gateway(request).tenancy.list_audit(a.read_scope, limit)
    return {"object": "list", "data": [audit_view(r) for r in rows]}


# ===================================================================== org: telemetry
@org_admin.get("/telemetry/summary")
async def telemetry_summary(request: Request, a: OrgActor = Depends(require_org_admin),
                            window_hours: float = Query(24.0, gt=0, le=24 * 90)):
    gw = get_gateway(request)
    await gw.collector.flush(timeout=2.0)
    return await gw.repo.summary(window_hours, gw.settings.percentile_sample_limit, a.read_scope)


@org_admin.get("/telemetry/requests")
async def telemetry_requests(request: Request, a: OrgActor = Depends(require_org_admin),
                             limit: int = Query(50, ge=1, le=500)):
    gw = get_gateway(request)
    await gw.collector.flush(timeout=2.0)
    return {"object": "list", "data": await gw.repo.recent(limit, a.read_scope)}
