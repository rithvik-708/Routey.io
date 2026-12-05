"""Routing-intelligence data: request bodies, feedback and shadow-mode results. Every method is tenant-scoped."""

from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine

from .engine import make_async_session_factory
from .models import FeedbackRow, InferenceRequestRow, RequestBodyRow, ShadowResultRow
from .tenancy import TenantScope


def _now() -> datetime:
    return datetime.now(UTC)


def _iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    return (dt if dt.tzinfo else dt.replace(tzinfo=UTC)).isoformat()


def feedback_view(r: FeedbackRow) -> dict[str, Any]:
    return {"object": "feedback", "id": r.id, "request_id": r.request_id, "score": r.score, "thumbs": r.thumbs,
            "label": r.label, "source": r.source, "api_key_id": r.api_key_id, "created_at": _iso(r.created_at)}


class IntelRepository:
    def __init__(self, engine: AsyncEngine):
        self.sessions = make_async_session_factory(engine)

    # ------------------------------------------------------------------ ownership
    async def owns_request(self, scope: TenantScope, request_id: str) -> bool:
        R = InferenceRequestRow
        q = select(R.id).where(R.request_id == request_id, R.organization_id == scope.org_id)
        if scope.project_id is not None:
            q = q.where(R.project_id == scope.project_id)
        async with self.sessions() as s:
            return await s.scalar(q.limit(1)) is not None

    async def bodies(self, scope: TenantScope, request_id: str) -> dict[str, Any] | None:
        if not await self.owns_request(scope, request_id):
            return None
        async with self.sessions() as s:
            row = await s.get(RequestBodyRow, request_id)
            return None if row is None else {"request": row.request, "response": row.response}

    # ------------------------------------------------------------------- feedback
    async def put_feedback(self, scope: TenantScope, *, request_id: str, api_key_id: str, fields: dict[str, Any],
                           source: str = "user") -> FeedbackRow | None:
        """One feedback per (request, key); a second submission replaces the first. None: not owned."""
        if not await self.owns_request(scope, request_id):
            return None
        for _ in range(2):
            try:
                async with self.sessions.begin() as s:
                    row = await s.scalar(select(FeedbackRow).where(FeedbackRow.request_id == request_id,
                                                                    FeedbackRow.api_key_id == api_key_id))
                    if row is None:
                        row = FeedbackRow(request_id=request_id, organization_id=scope.org_id,
                                          project_id=scope.project_id, api_key_id=api_key_id)
                        s.add(row)
                    row.score, row.thumbs, row.label = fields.get("score"), fields.get("thumbs"), fields.get("label")
                    row.source, row.created_at = source, _now()
                    await s.flush()
                    return row
            except IntegrityError:   # concurrent first submission: retry as an update
                continue
        return None

    async def feedback_for(self, scope: TenantScope, request_id: str) -> list[FeedbackRow]:
        q = select(FeedbackRow).where(FeedbackRow.request_id == request_id,
                                      FeedbackRow.organization_id == scope.org_id)
        async with self.sessions() as s:
            return list(await s.scalars(q.order_by(FeedbackRow.created_at)))

    # --------------------------------------------------------------------- shadow
    async def insert_shadow(self, scope: TenantScope, fields: dict[str, Any]) -> None:
        try:
            async with self.sessions.begin() as s:
                s.add(ShadowResultRow(organization_id=scope.org_id, project_id=scope.project_id,
                                      created_at=_now(), **fields))
        except IntegrityError:   # already recorded for this request
            pass

    async def shadow_report(self, scope: TenantScope, start: datetime, end: datetime,
                            project_id: str | None = None) -> dict[str, Any]:
        S, R = ShadowResultRow, InferenceRequestRow
        q = (select(S, R.status, R.estimated_cost_usd, R.usage_source, R.latency_ms)
             .join(R, R.request_id == S.request_id, isouter=True)
             .where(S.organization_id == scope.org_id, S.created_at >= start, S.created_at < end))
        if project_id is not None:
            q = q.where(S.project_id == project_id)
        async with self.sessions() as s:
            rows = (await s.execute(q)).all()
        n = len(rows)
        agree = sum(1 for r in rows if r[0].shadow_model == r[0].actual_model)
        scored = [r[0] for r in rows if r[0].actual_model_scored]
        both_cost = [x for x in scored if x.predicted_cost_actual_usd is not None
                     and x.predicted_cost_shadow_usd is not None]
        pa = sum(x.predicted_cost_actual_usd or 0.0 for x in both_cost)
        ps = sum(x.predicted_cost_shadow_usd or 0.0 for x in both_cost)
        both_p = [x for x in scored if x.predicted_p_actual is not None and x.predicted_p_shadow is not None]
        both_lat = [x for x in scored if x.predicted_latency_actual_ms is not None
                    and x.predicted_latency_shadow_ms is not None]
        measured = [r for r in rows if r[1] == "success" and r[3] == "provider" and r[2] is not None]

        def mean(v: list[float]) -> float | None:
            return round(sum(v) / len(v), 6) if v else None

        pairs = Counter((r[0].actual_model, r[0].shadow_model) for r in rows)
        return {
            "object": "shadow.report", "start": _iso(start), "end": _iso(end), "project_id": project_id,
            "requests": n,
            "agreement_rate": round(agree / n, 4) if n else None,
            "actual_model_scored": len(scored),
            "predicted": {
                "note": "Router predictions only. The shadow model was never called; these are not realised savings.",
                "requests_compared": len(both_cost),
                "cost_actual_model_usd": round(pa, 8) if both_cost else None,
                "cost_shadow_model_usd": round(ps, 8) if both_cost else None,
                "cost_delta_usd": round(pa - ps, 8) if both_cost else None,
                "cost_delta_pct": round((pa - ps) / pa * 100, 2) if both_cost and pa > 0 else None,
                "p_correct_actual_mean": mean([x.predicted_p_actual for x in both_p]),  # type: ignore[misc]
                "p_correct_shadow_mean": mean([x.predicted_p_shadow for x in both_p]),  # type: ignore[misc]
                "latency_actual_ms_mean": mean([x.predicted_latency_actual_ms for x in both_lat]),  # type: ignore[misc]
                "latency_shadow_ms_mean": mean([x.predicted_latency_shadow_ms for x in both_lat]),  # type: ignore[misc]
            },
            "measured": {
                "note": "Actual cost of the same requests from provider-reported usage.",
                "requests": len(measured),
                "cost_usd": round(sum(float(r[2] or 0.0) for r in measured), 8) if measured else None,
                "latency_ms_mean": mean([r[4] for r in measured if r[4] is not None]),
            },
            "pairs": [{"actual_model": a, "shadow_model": b, "requests": c} for (a, b), c in pairs.most_common(20)],
            "router_versions": sorted({r[0].router_version for r in rows}),
        }

    async def shadow_count(self, scope: TenantScope) -> int:
        async with self.sessions() as s:
            return int(await s.scalar(select(func.count(ShadowResultRow.id))
                                      .where(ShadowResultRow.organization_id == scope.org_id)) or 0)
