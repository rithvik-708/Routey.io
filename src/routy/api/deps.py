"""FastAPI dependencies: gateway access, authentication, scope enforcement and rate limiting.

Principals (see core/auth.py):
* platform admin (``ROUTY_ADMIN_API_KEY``): platform endpoints and the global registry; acts on one
  organization's resources through the ``X-Routy-Organization`` header (default organization if
  absent), and reads telemetry across all organizations when the header is absent.
* organization admin key (scope ``admin``): its own organization only.
* project keys (scopes ``inference`` / ``route_only``) and legacy env keys (default org/project).
"""

from __future__ import annotations

from dataclasses import dataclass

from fastapi import Request

from ..core.auth import Principal
from ..core.exceptions import GatewayError
from ..core.request_context import RequestContext, new_request_id
from ..core.security import bearer_token, unauthorized
from ..db.models import DEFAULT_ORG_ID
from ..db.tenancy import TenantScope
from ..gateway import Gateway

ORG_HEADER = "x-routy-organization"


def get_gateway(request: Request) -> Gateway:
    return request.app.state.gateway


def _request_id(request: Request) -> str:
    return getattr(request.state, "request_id", None) or new_request_id()


def forbidden(message: str, code: str = "insufficient_scope") -> GatewayError:
    return GatewayError(403, message, code=code, error_type="permission_error")


def not_found(what: str) -> GatewayError:
    return GatewayError(404, f"{what} not found.", code="not_found", error_type="invalid_request_error")


async def authenticate(request: Request) -> Principal | None:
    token = bearer_token(request.headers.get("authorization"))
    if not token:
        return None
    return await get_gateway(request).auth.authenticate(token)


def _rate_limit(gw: Gateway, p: Principal) -> None:
    retry = gw.rate_limiter.check(p.key_id, p.rpm)
    if retry is not None:
        raise GatewayError(429, "Rate limit exceeded for this API key.", code="rate_limit_exceeded",
                           error_type="rate_limit_error", headers={"Retry-After": str(max(1, int(retry + 0.999)))})


async def require_inference_key(request: Request) -> RequestContext:
    gw = get_gateway(request)
    p = await authenticate(request)
    if p is None or p.is_platform_admin:
        raise unauthorized()
    if not p.has("inference") or p.project_id is None:
        raise forbidden("This API key does not have the 'inference' scope.")
    _rate_limit(gw, p)
    return RequestContext(request_id=_request_id(request), api_key_id=p.key_id, org_id=p.org_id,
                          project_id=p.project_id, environment=p.environment,
                          key_budget_usd=p.monthly_budget_usd, key_budget_action=p.budget_action,
                          key_shadow=p.shadow_mode)


async def require_route_key(request: Request) -> RequestContext:
    """Routing decisions without execution: ``route_only`` or ``inference`` scope."""
    gw = get_gateway(request)
    p = await authenticate(request)
    if p is None or p.is_platform_admin:
        raise unauthorized()
    if not (p.has("route_only") or p.has("inference")) or p.project_id is None:
        raise forbidden("This API key has neither the 'route_only' nor the 'inference' scope.")
    _rate_limit(gw, p)
    return RequestContext(request_id=_request_id(request), api_key_id=p.key_id, org_id=p.org_id,
                          project_id=p.project_id, environment=p.environment)


async def require_admin_key(request: Request) -> Principal:
    """Platform administration (global registry, organizations)."""
    p = await authenticate(request)
    if p is None or not (p.is_platform_admin or p.has("admin")):
        raise unauthorized("Admin endpoints require 'Authorization: Bearer <ROUTY_ADMIN_API_KEY>'.")
    if not p.is_platform_admin:
        raise forbidden("This endpoint requires the platform admin key.", code="platform_admin_required")
    return p


@dataclass(frozen=True)
class OrgActor:
    principal: Principal
    org_id: str | None   # None: platform admin without an organization header (all organizations)

    @property
    def actor(self) -> str:
        return f"platform:{self.principal.key_id}" if self.principal.is_platform_admin else self.principal.key_id

    @property
    def scope(self) -> TenantScope:
        """Scope for organization-owned writes and lookups (default organization for a bare platform admin)."""
        return TenantScope(self.org_id or DEFAULT_ORG_ID)

    @property
    def read_scope(self) -> TenantScope | None:
        """Scope for reads that a platform admin may run across all organizations."""
        return TenantScope(self.org_id) if self.org_id else None


async def require_org_admin(request: Request) -> OrgActor:
    gw = get_gateway(request)
    p = await authenticate(request)
    if p is None or not p.has("admin"):
        if p is not None and p.kind == "api_key":
            raise forbidden("This endpoint requires an admin key.")
        # Legacy env inference keys keep their Phase 1 behaviour (401 on admin endpoints).
        raise unauthorized("Admin endpoints require an admin API key.")
    header = (request.headers.get(ORG_HEADER) or "").strip() or None
    if p.is_platform_admin:
        if header is not None and await gw.tenancy.get_org(header) is None:
            raise not_found("Organization")
        return OrgActor(p, header)
    if header is not None and header != p.org_id:
        raise not_found("Organization")
    return OrgActor(p, p.org_id)
