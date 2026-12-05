"""Request explorer, feedback and the shadow-mode report.

* ``GET  /v1/requests/{id}``  project keys see their project's requests; admin keys see their
  organization's. Bodies are returned only to admin keys, and only if bodies were logged.
* ``POST /v1/feedback``       score (0..1) and/or thumbs for a request the caller's project owns.
* ``GET  /admin/shadow/report`` what the learned router would have chosen for pinned requests.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ...core.request_context import RequestContext
from ...db.intel import feedback_view
from ...db.tenancy import TenantScope
from ..deps import (
    OrgActor,
    authenticate,
    get_gateway,
    not_found,
    require_inference_key,
    require_org_admin,
    unauthorized,
)
from .tenancy import _range

v1 = APIRouter(prefix="/v1", tags=["routing intelligence"])
admin = APIRouter(prefix="/admin", tags=["routing intelligence"])


@v1.get("/requests/{request_id}")
async def get_request(request_id: str, request: Request):
    gw = get_gateway(request)
    p = await authenticate(request)
    if p is None:
        raise unauthorized()
    is_admin = p.has("admin")
    scope: TenantScope | None
    if is_admin:
        scope = (await require_org_admin(request)).read_scope   # None: platform admin, all organizations
    else:
        if p.org_id is None or p.project_id is None or not (p.has("inference") or p.has("route_only")):
            raise unauthorized()
        scope = TenantScope(p.org_id, p.project_id)
    rows = await gw.repo.recent(1, scope, request_id=request_id)
    if not rows:
        raise not_found("Request")
    out = {"object": "request", **rows[0]}
    org_scope = TenantScope(out["organization_id"] or "")
    out["feedback"] = [feedback_view(f) for f in await gw.intel.feedback_for(org_scope, request_id)]
    if is_admin:
        out["bodies"] = await gw.intel.bodies(org_scope, request_id)
        if out["bodies"] is None:
            out["bodies_note"] = "Bodies are not stored for this request (logging is opt-in per project)."
    return out


class FeedbackIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: str = Field(min_length=1, max_length=64)
    score: float | None = Field(None, ge=0.0, le=1.0)
    thumbs: Literal["up", "down"] | None = None
    label: str | None = Field(None, max_length=64)

    @model_validator(mode="after")
    def _one(self) -> FeedbackIn:
        if self.score is None and self.thumbs is None:
            raise ValueError("provide score and/or thumbs")
        return self


@v1.post("/feedback", status_code=201)
async def post_feedback(body: FeedbackIn, request: Request, ctx: RequestContext = Depends(require_inference_key)):
    gw = get_gateway(request)
    assert ctx.org_id is not None
    row = await gw.intel.put_feedback(TenantScope(ctx.org_id, ctx.project_id), request_id=body.request_id,
                                      api_key_id=ctx.api_key_id or "unknown",
                                      fields=body.model_dump(exclude={"request_id"}))
    if row is None:
        raise not_found("Request")
    return feedback_view(row)


@admin.get("/shadow/report")
async def shadow_report(request: Request, a: OrgActor = Depends(require_org_admin), project_id: str | None = None,
                        start: datetime | None = None, end: datetime | None = None, days: int = 7):
    s, e = _range(start, end, days)
    return await get_gateway(request).intel.shadow_report(a.scope, s, e, project_id)
