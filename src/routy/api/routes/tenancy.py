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


class BudgetFields(BaseModel):
    model_config = ConfigDict(extra="forbid")

    monthly_budget_usd: float | None = Field(None, ge=0)     # null removes the budget
    budget_action: Literal["reject", "downgrade"] | None = None


class OrgPatch(BudgetFields):
    name: str | None = Field(None, min_length=1, max_length=200)
    status: Literal["active", "suspended"] | None = None
    allow_platform_keys: bool | None = None


_NOT_NULL = {"name", "status", "allow_platform_keys"}


def _changes(body: BaseModel) -> dict[str, Any]:
    """PATCH semantics: only fields sent; null clears nullable fields (e.g. a budget)."""
    return {k: v for k, v in body.model_dump(exclude_unset=True).items() if v is not None or k not in _NOT_NULL}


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
    org = await gw.tenancy.update_org(org_id, _changes(body), actor=f"platform:{p.key_id}")
    if org is None:
        raise not_found("Organization")
    gw.auth.invalidate()  # suspension must take effect on cached keys
    gw.finance.invalidate()
    gw.tenant_providers.invalidate(org_id)
    return org_view(org)


@platform.post("/credentials/reencrypt")
async def reencrypt_credentials(request: Request, _p: Principal = Depends(require_admin_key)):
    """Re-encrypt every BYOK credential under the active master key (run after key rotation)."""
    return await get_gateway(request).reencrypt_credentials()


# ======================================================================= org: projects
class ProjectSettings(BudgetFields):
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
    gw = get_gateway(request)
    row = await gw.tenancy.update_project(a.scope, project_id, _changes(body), actor=a.actor)
    if row is None:
        raise not_found("Project")
    gw.finance.invalidate()
    gw.invalidate_projects()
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


# ================================================================== org: organization & money
class OrgSelfPatch(BudgetFields):
    name: str | None = Field(None, min_length=1, max_length=200)


@org_admin.get("/organization")
async def get_own_org(request: Request, a: OrgActor = Depends(require_org_admin)):
    org = await get_gateway(request).tenancy.get_org(a.scope.org_id)
    if org is None:
        raise not_found("Organization")
    return org_view(org)


@org_admin.patch("/organization")
async def patch_own_org(body: OrgSelfPatch, request: Request, a: OrgActor = Depends(require_org_admin)):
    """An organization admin may set its own name and organization-wide budget."""
    gw = get_gateway(request)
    org = await gw.tenancy.update_org(a.scope.org_id, _changes(body), actor=a.actor)
    if org is None:
        raise not_found("Organization")
    gw.finance.invalidate()
    return org_view(org)


def _period(period: str | None) -> str:
    from ...db.finance import month_of

    if period is None:
        return month_of(datetime.now(UTC))
    try:
        datetime.strptime(period, "%Y-%m")
    except ValueError:
        raise InvalidRequestError("period must be YYYY-MM", param="period") from None
    return period


@org_admin.get("/budgets")
async def budgets(request: Request, a: OrgActor = Depends(require_org_admin), period: str | None = None):
    """Budget accounting per scope for a month: limit, spent (actual), reserved (in-flight holds)."""
    gw = get_gateway(request)
    await gw.finance.flush()
    p = _period(period)
    rows = await gw.finance_repo.periods(a.scope, p)
    return {"object": "list", "period": p, "data": [
        {"scope_type": r.scope_type, "scope_id": r.scope_id, "limit_usd": r.limit_usd,
         "spent_usd": round(r.spent_usd, 8), "reserved_usd": round(r.reserved_usd, 8),
         "remaining_usd": None if r.limit_usd is None else round(r.limit_usd - r.spent_usd - r.reserved_usd, 8),
         "soft_limit_reached": r.soft_notified} for r in rows],
        "note": "Periods appear once a budget is configured and used. spent_usd is actual ledger cost."}


def _range(start: datetime | None, end: datetime | None, days: int) -> tuple[datetime, datetime]:
    from datetime import timedelta

    end = end or datetime.now(UTC)
    start = start or end - timedelta(days=days)
    if start.tzinfo is None:
        start = start.replace(tzinfo=UTC)
    if end.tzinfo is None:
        end = end.replace(tzinfo=UTC)
    if start >= end:
        raise InvalidRequestError("start must be before end", param="start")
    return start, end


@org_admin.get("/usage")
async def usage(request: Request, a: OrgActor = Depends(require_org_admin), start: datetime | None = None,
                end: datetime | None = None, project_id: str | None = None,
                group_by: Literal["day", "model", "project", "key", "provider"] = "day"):
    """Usage and cost from the append-only ledger (live). ``cost_usd`` is actual cost; rows whose usage
    the provider did not report are counted in ``estimated_usage_requests``. Savings are vs the
    project's ``baseline_model`` and only from provider-reported usage."""
    from ...db.tenancy import TenantScope

    gw = get_gateway(request)
    await gw.finance.flush()
    s, e = _range(start, end, 30)
    scope = a.read_scope
    if project_id is not None:
        scope = TenantScope(a.scope.org_id, project_id)
    rows = await gw.finance_repo.usage(scope, s, e, group_by)
    total = {k: round(sum(r[k] or 0 for r in rows), 8) for k in ("requests", "input_tokens", "output_tokens",
                                                                 "cost_usd", "estimated_usage_requests",
                                                                 "cached_requests")}
    sv = [r for r in rows if r["savings_usd"] is not None]
    total["savings_usd"] = round(sum(r["savings_usd"] for r in sv), 8) if sv else None
    total["baseline_cost_usd"] = round(sum(r["baseline_cost_usd"] for r in sv), 8) if sv else None
    return {"object": "list", "start": s.isoformat(), "end": e.isoformat(), "group_by": group_by,
            "total": total, "data": rows}


@org_admin.get("/usage/daily")
async def usage_daily(request: Request, a: OrgActor = Depends(require_org_admin), start: datetime | None = None,
                      end: datetime | None = None):
    """Pre-aggregated daily rollup (refreshed by the aggregation job; may lag the live ledger)."""
    s, e = _range(start, end, 30)
    rows = await get_gateway(request).finance_repo.daily(a.read_scope, s.date(), e.date())
    return {"object": "list", "data": [
        {"day": r.day.isoformat(), "organization_id": r.organization_id, "project_id": r.project_id or None,
         "api_key_id": r.api_key_id or None, "model": r.model_id or None, "provider": r.provider_id or None,
         "requests": r.requests, "input_tokens": r.input_tokens, "output_tokens": r.output_tokens,
         "cost_usd": round(r.cost_usd, 8), "estimated_usage_requests": r.estimated_usage_requests,
         "baseline_cost_usd": round(r.baseline_cost_usd, 8) if r.savings_requests else None,
         "savings_usd": round(r.savings_usd, 8) if r.savings_requests else None,
         "cached_requests": r.cached_requests} for r in rows]}


class AggregateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    days: int = Field(2, ge=1, le=400)


@platform.post("/usage/aggregate")
async def aggregate_usage(body: AggregateRequest, request: Request, _p: Principal = Depends(require_admin_key)):
    """Rebuild the daily rollup for the last ``days`` UTC days (idempotent)."""
    from datetime import timedelta

    gw = get_gateway(request)
    await gw.finance.flush()
    today = datetime.now(UTC).date()
    out = {}
    for i in range(body.days):
        d = today - timedelta(days=i)
        out[d.isoformat()] = await gw.finance_repo.aggregate_day(d)
    return {"aggregated": out}


# ======================================================================= org: routing policies
_ALIAS_RE = r"^[a-z0-9][a-z0-9._-]{0,99}$"


class PolicyFields(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: PolicyName | None = None
    accuracy_threshold: float | None = Field(None, ge=0.0, le=1.0)
    candidates: list[str] | None = Field(None, min_length=1, max_length=100)
    excluded_models: list[str] | None = Field(None, max_length=100)
    max_cost_usd: float | None = Field(None, gt=0)
    max_latency_ms: float | None = Field(None, gt=0)
    fallback: Literal["relax", "escalate"] | None = None
    escalation_model: str | None = None


class PolicyCreate(PolicyFields):
    project_id: str
    alias: str = Field(pattern=_ALIAS_RE)
    mode: PolicyName = "balance"


class PolicyPatch(PolicyFields):
    alias: str | None = Field(None, pattern=_ALIAS_RE)


def _validate_policy(request: Request, merged: dict[str, Any]) -> None:
    """Reject policies that could never route as written; no silent coercion."""
    gw = get_gateway(request)
    alias = merged.get("alias")
    if alias is not None:
        if alias.startswith("routy") or alias in gw.registry.aliases or alias in gw.registry:
            raise InvalidRequestError(f"alias {alias!r} collides with a built-in model, alias or the routy/ namespace",
                                      param="alias")
    learned = gw.learned
    routable = set(learned.engine.artifact.models) if learned is not None and learned.engine is not None else set()
    for mid in merged.get("candidates") or []:
        if mid not in routable:
            raise InvalidRequestError(f"candidate {mid!r} is not a profiled (routable) model of the active router",
                                      param="candidates")
    for mid in merged.get("excluded_models") or []:
        if mid not in gw.registry:
            raise InvalidRequestError(f"unknown model {mid!r}", param="excluded_models")
    esc = merged.get("escalation_model")
    if esc is not None and esc not in gw.registry:
        raise InvalidRequestError(f"unknown model {esc!r}", param="escalation_model")
    if merged.get("fallback") == "escalate" and not esc:
        raise InvalidRequestError("fallback 'escalate' requires escalation_model", param="escalation_model")


def _policy_cols(body: BaseModel) -> dict[str, Any]:
    d = body.model_dump(exclude_unset=True)
    d.pop("project_id", None)
    if "excluded_models" in d and d["excluded_models"] is None:
        d["excluded_models"] = []
    return d


@org_admin.get("/policies")
async def list_policies(request: Request, a: OrgActor = Depends(require_org_admin), project_id: str | None = None):
    from ...db.tenancy import policy_view

    rows = await get_gateway(request).tenancy.list_policies(a.scope, project_id)
    return {"object": "list", "data": [policy_view(r) for r in rows]}


@org_admin.post("/policies", status_code=201)
async def create_policy(body: PolicyCreate, request: Request, a: OrgActor = Depends(require_org_admin)):
    from ...db.tenancy import policy_view

    fields = _policy_cols(body)
    fields.setdefault("mode", body.mode)
    _validate_policy(request, {"fallback": "relax", **fields})
    gw = get_gateway(request)
    try:
        row = await gw.tenancy.create_policy(a.scope, project_id=body.project_id, fields=fields, actor=a.actor)
    except LookupError:
        raise not_found("Project") from None
    except Conflict as e:
        raise _conflict(e) from None
    gw.invalidate_policies()
    return policy_view(row)


@org_admin.get("/policies/{policy_id}")
async def get_policy(policy_id: str, request: Request, a: OrgActor = Depends(require_org_admin)):
    from ...db.tenancy import policy_view

    row = await get_gateway(request).tenancy.get_policy(a.scope, policy_id)
    if row is None:
        raise not_found("Policy")
    return policy_view(row)


@org_admin.patch("/policies/{policy_id}")
async def patch_policy(policy_id: str, body: PolicyPatch, request: Request, a: OrgActor = Depends(require_org_admin),
                       dry_run: bool = False):
    """Change a policy. Every change is audited and the diff is returned; ``dry_run=true`` previews it."""
    from ...db.tenancy import POLICY_FIELDS, policy_view

    gw = get_gateway(request)
    row = await gw.tenancy.get_policy(a.scope, policy_id)
    if row is None:
        raise not_found("Policy")
    changes = _policy_cols(body)
    for f in ("alias", "mode", "fallback"):
        if f in changes and changes[f] is None:
            raise InvalidRequestError(f"{f} cannot be null", param=f)
    current = {f: getattr(row, f) for f in POLICY_FIELDS}
    _validate_policy(request, {**current, **changes, "alias": changes.get("alias")})
    if dry_run:
        diff = {k: {"from": current[k], "to": v} for k, v in changes.items() if current[k] != v}
        return {"dry_run": True, "policy": policy_view(row), "diff": diff}
    try:
        res = await gw.tenancy.update_policy(a.scope, policy_id, changes, actor=a.actor)
    except Conflict as e:
        raise _conflict(e) from None
    if res is None:
        raise not_found("Policy")
    gw.invalidate_policies()
    return {"dry_run": False, "policy": policy_view(res[0]), "diff": res[1]}


@org_admin.delete("/policies/{policy_id}")
async def delete_policy(policy_id: str, request: Request, a: OrgActor = Depends(require_org_admin)):
    gw = get_gateway(request)
    if not await gw.tenancy.delete_policy(a.scope, policy_id, actor=a.actor):
        raise not_found("Policy")
    gw.invalidate_policies()
    return {"id": policy_id, "object": "policy", "deleted": True}
