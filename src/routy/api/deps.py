"""FastAPI dependencies: gateway access, authentication and inbound rate limiting."""

from __future__ import annotations

from fastapi import Request

from ..core.exceptions import GatewayError
from ..core.request_context import RequestContext, new_request_id
from ..core.security import bearer_token, key_id, unauthorized
from ..gateway import Gateway


def get_gateway(request: Request) -> Gateway:
    return request.app.state.gateway


def _request_id(request: Request) -> str:
    return getattr(request.state, "request_id", None) or new_request_id()


async def require_inference_key(request: Request) -> RequestContext:
    gw = get_gateway(request)
    token = bearer_token(request.headers.get("authorization"))
    if not token or not gw.keys.is_inference_key(token):
        raise unauthorized()
    kid = key_id(token)
    retry = gw.rate_limiter.check(kid)
    if retry is not None:
        raise GatewayError(429, "Rate limit exceeded for this API key.", code="rate_limit_exceeded",
                           error_type="rate_limit_error", headers={"Retry-After": str(max(1, int(retry + 0.999)))})
    return RequestContext(request_id=_request_id(request), api_key_id=kid)


async def require_admin_key(request: Request) -> str:
    gw = get_gateway(request)
    token = bearer_token(request.headers.get("authorization"))
    if not token or not gw.keys.is_admin_key(token):
        raise unauthorized("Admin endpoints require 'Authorization: Bearer <ROUTY_ADMIN_API_KEY>'.")
    return key_id(token)
