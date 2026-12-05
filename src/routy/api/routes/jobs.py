"""Background jobs, price sync and latency recalibration.

* ``POST /platform/jobs/price-sync``              platform admin; syncs OpenRouter catalogue prices.
* ``GET  /admin/jobs``, ``/admin/jobs/{id}``       an org admin sees its org's jobs; the platform admin all.
* ``POST /admin/latency/recalibrate``              refit latency from this org's telemetry (job).
  The platform admin without ``X-Routy-Organization`` recalibrates platform-wide fits.
* ``GET  /admin/latency/calibrations``             versions (org + platform rows).
* ``POST /admin/latency/calibrations/{id}/activate``  roll back/forward to a version (audited).
* ``POST /admin/latency/reset``                    deactivate all versions of a model: artifact fit again.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from ...core.auth import Principal
from ...core.exceptions import InvalidRequestError
from ...db.jobs import calibration_view, job_view
from ..deps import OrgActor, get_gateway, not_found, require_admin_key, require_org_admin

platform = APIRouter(prefix="/platform", tags=["jobs"])
admin = APIRouter(prefix="/admin", tags=["jobs"])


class PriceSyncIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dry_run: bool = False
    stale_days: int = Field(90, ge=1, le=3650)


@platform.post("/jobs/price-sync", status_code=202)
async def price_sync(request: Request, body: PriceSyncIn | None = None, p: Principal = Depends(require_admin_key)):
    gw = get_gateway(request)
    row = await gw.jobs.submit(None, "price_sync", (body or PriceSyncIn()).model_dump(), f"platform:{p.key_id}")
    return job_view(row)


@admin.get("/jobs")
async def list_jobs(request: Request, a: OrgActor = Depends(require_org_admin), kind: str | None = None,
                    limit: int = Query(50, ge=1, le=500)):
    rows = await get_gateway(request).jobs_repo.list_jobs(a.read_scope, limit, kind)
    return {"object": "list", "data": [job_view(r) for r in rows]}


@admin.get("/jobs/{job_id}")
async def get_job(job_id: str, request: Request, a: OrgActor = Depends(require_org_admin)):
    row = await get_gateway(request).jobs_repo.get(a.read_scope, job_id)
    if row is None:
        raise not_found("Job")
    return job_view(row)


class RecalibrateIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_id: str | None = None
    min_samples: int = Field(50, ge=10, le=100_000)
    days: int = Field(30, ge=1, le=365)
    dry_run: bool = False


def _engine_models(request: Request) -> list[str]:
    learned = get_gateway(request).learned
    if learned is None or learned.engine is None:
        raise InvalidRequestError("Learned routing is not enabled on this gateway.", code="router_unavailable")
    return list(learned.engine.artifact.models)


@admin.post("/latency/recalibrate", status_code=202)
async def recalibrate(request: Request, body: RecalibrateIn | None = None, a: OrgActor = Depends(require_org_admin)):
    b = body or RecalibrateIn()
    if b.model_id is not None and b.model_id not in _engine_models(request):
        raise InvalidRequestError(f"{b.model_id!r} is not a model of the active router", param="model_id")
    _engine_models(request)
    row = await get_gateway(request).jobs.submit(a.org_id, "latency_recalibrate", b.model_dump(), a.actor)
    return job_view(row)


@admin.get("/latency/calibrations")
async def list_calibrations(request: Request, a: OrgActor = Depends(require_org_admin), model_id: str | None = None):
    rows = await get_gateway(request).jobs_repo.calibrations(a.read_scope, model_id)
    return {"object": "list", "data": [calibration_view(r) for r in rows]}


async def _activate(request: Request, a: OrgActor, calibration_id: int | None, model_id: str) -> dict[str, Any]:
    gw = get_gateway(request)
    try:
        row = await gw.jobs_repo.set_active(a.org_id, calibration_id, model_id, a.actor)
    except LookupError:
        raise not_found("Calibration") from None
    gw.invalidate_latency()
    action = "latency.activate" if row is not None else "latency.reset"
    await gw.tenancy.record_audit(a.read_scope, a.actor, action, "latency_calibration",
                                  str(calibration_id) if calibration_id else model_id,
                                  {"model_id": row.model_id if row else model_id,
                                   "version": row.version if row else None})
    return {"model_id": row.model_id if row else model_id, "active": calibration_view(row) if row else None,
            "fit_in_use": f"calibration v{row.version}" if row else "artifact (or platform-wide calibration)"}


@admin.post("/latency/calibrations/{calibration_id}/activate")
async def activate_calibration(calibration_id: int, request: Request, a: OrgActor = Depends(require_org_admin)):
    return await _activate(request, a, calibration_id, "")


class ResetIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_id: str


@admin.post("/latency/reset")
async def reset_calibration(body: ResetIn, request: Request, a: OrgActor = Depends(require_org_admin)):
    if body.model_id not in _engine_models(request):
        raise InvalidRequestError(f"{body.model_id!r} is not a model of the active router", param="model_id")
    return await _activate(request, a, None, body.model_id)
