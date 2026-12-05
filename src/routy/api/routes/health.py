"""Liveness, readiness and Prometheus metrics."""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response

from ... import __version__
from ..deps import get_gateway, require_admin_key

router = APIRouter(tags=["health"])


@router.get("/health")
async def health():
    return {"status": "ok", "version": __version__}


@router.get("/ready")
async def ready(request: Request):
    result = await get_gateway(request).readiness()
    return JSONResponse(result, status_code=200 if result["ready"] else 503)


@router.get("/metrics")
async def metrics(request: Request):
    gw = get_gateway(request)
    if not gw.settings.metrics_public:
        await require_admin_key(request)
    return Response(gw.metrics.render(), media_type="text/plain; version=0.0.4")
