"""Jobs and latency calibrations (versioned, tenant-scoped)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncEngine

from ..core.apikeys import new_id
from .engine import make_async_session_factory
from .models import JobRow, LatencyCalibrationRow
from .tenancy import TenantScope


def _now() -> datetime:
    return datetime.now(UTC)


def _iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    return (dt if dt.tzinfo else dt.replace(tzinfo=UTC)).isoformat()


def job_view(r: JobRow) -> dict[str, Any]:
    return {"id": r.id, "object": "job", "organization_id": r.organization_id, "kind": r.kind, "status": r.status,
            "progress": r.progress, "params": r.params, "result": r.result, "error": r.error,
            "created_by": r.created_by, "created_at": _iso(r.created_at), "started_at": _iso(r.started_at),
            "finished_at": _iso(r.finished_at)}


def calibration_view(r: LatencyCalibrationRow) -> dict[str, Any]:
    return {"id": r.id, "object": "latency_calibration", "organization_id": r.organization_id,
            "model_id": r.model_id, "router_version": r.router_version, "version": r.version, "kind": r.kind,
            "k": r.k, "b": r.b, "floor_s": r.floor, "n_obs": r.n_obs, "mae_s_before": r.mae_s_before,
            "mae_s_after": r.mae_s_after, "active": r.active, "note": r.note, "created_by": r.created_by,
            "created_at": _iso(r.created_at)}


def _org_cond(col: Any, scope: TenantScope | None) -> list[Any]:
    """None scope: platform (all orgs). Otherwise the org's own rows."""
    return [] if scope is None else [col == scope.org_id]


class JobRepository:
    def __init__(self, engine: AsyncEngine):
        self.sessions = make_async_session_factory(engine)

    # ------------------------------------------------------------------------ jobs
    async def create(self, org_id: str | None, kind: str, params: dict[str, Any], actor: str | None) -> JobRow:
        row = JobRow(id=new_id("job"), organization_id=org_id, kind=kind, status="queued", progress=0.0,
                     params=params, created_by=actor, created_at=_now())
        async with self.sessions.begin() as s:
            s.add(row)
        return row

    async def mark(self, job_id: str, **values: Any) -> None:
        async with self.sessions.begin() as s:
            await s.execute(update(JobRow).where(JobRow.id == job_id).values(**values))

    async def get(self, scope: TenantScope | None, job_id: str) -> JobRow | None:
        async with self.sessions() as s:
            return await s.scalar(select(JobRow).where(JobRow.id == job_id, *_org_cond(JobRow.organization_id, scope)))

    async def list_jobs(self, scope: TenantScope | None, limit: int = 50,
                        kind: str | None = None) -> list[JobRow]:
        q = select(JobRow).where(*_org_cond(JobRow.organization_id, scope))
        if kind:
            q = q.where(JobRow.kind == kind)
        async with self.sessions() as s:
            return list(await s.scalars(q.order_by(JobRow.created_at.desc()).limit(limit)))

    async def fail_orphans(self) -> int:
        """Jobs left queued/running by a previous process cannot resume: mark them failed."""
        async with self.sessions.begin() as s:
            res = await s.execute(update(JobRow).where(JobRow.status.in_(("queued", "running")))
                                  .values(status="failed", error="interrupted: gateway restarted", finished_at=_now()))
            return int(res.rowcount or 0)  # type: ignore[attr-defined]

    # ---------------------------------------------------------- latency calibrations
    async def add_calibration(self, org_id: str | None, fields: dict[str, Any], activate: bool,
                              actor: str | None) -> LatencyCalibrationRow:
        async with self.sessions.begin() as s:
            org = LatencyCalibrationRow.organization_id
            org_match = org.is_(None) if org_id is None else org == org_id
            cur = await s.scalar(select(func.max(LatencyCalibrationRow.version))
                                 .where(org_match, LatencyCalibrationRow.model_id == fields["model_id"]))
            if activate:
                await s.execute(update(LatencyCalibrationRow).where(
                    org_match, LatencyCalibrationRow.model_id == fields["model_id"]).values(active=False))
            row = LatencyCalibrationRow(organization_id=org_id, version=int(cur or 0) + 1, active=activate,
                                        created_by=actor, created_at=_now(), **fields)
            s.add(row)
        return row

    async def calibrations(self, scope: TenantScope | None, model_id: str | None = None,
                           include_platform: bool = True) -> list[LatencyCalibrationRow]:
        C = LatencyCalibrationRow
        q = select(C)
        if scope is not None:
            q = q.where(or_(C.organization_id == scope.org_id, C.organization_id.is_(None)) if include_platform
                        else C.organization_id == scope.org_id)
        if model_id:
            q = q.where(C.model_id == model_id)
        async with self.sessions() as s:
            return list(await s.scalars(q.order_by(C.model_id, C.version.desc())))

    async def active_fits(self, org_id: str | None, router_version: str) -> dict[str, LatencyCalibrationRow]:
        """Active fits for an org: its own, else the platform-wide one, for the given router version."""
        C = LatencyCalibrationRow
        async with self.sessions() as s:
            rows = list(await s.scalars(select(C).where(C.active.is_(True), C.router_version == router_version,
                                                        or_(C.organization_id.is_(None), C.organization_id == org_id))))
        out: dict[str, LatencyCalibrationRow] = {}
        for r in sorted(rows, key=lambda r: r.organization_id is not None):  # org rows override platform rows
            out[r.model_id] = r
        return out

    async def set_active(self, org_id: str | None, calibration_id: int | None, model_id: str,
                         actor: str | None) -> LatencyCalibrationRow | None:
        """Activate one version (rollback/forward) or, with ``calibration_id`` None, deactivate all
        versions so the artifact fit applies again. Returns the activated row (None for deactivation)."""
        C = LatencyCalibrationRow
        org_match = C.organization_id.is_(None) if org_id is None else C.organization_id == org_id
        async with self.sessions.begin() as s:
            target = None
            if calibration_id is not None:
                target = await s.scalar(select(C).where(C.id == calibration_id, org_match))
                if target is None:
                    raise LookupError(calibration_id)
                model_id = target.model_id
            await s.execute(update(C).where(org_match, C.model_id == model_id).values(active=False))
            if target is not None:
                target.active = True
            return target
