"""Financial persistence: budget reservations, settlement, the append-only usage ledger and rollups.

Overspend protection: a reservation is one transaction of conditional updates, one per budget scope
(key, project, organization):

    UPDATE budget_periods SET reserved_usd = reserved_usd + :x
     WHERE scope = ... AND spent_usd + reserved_usd + :x <= :limit

If any scope has no room, the whole transaction rolls back. On Postgres the row lock plus re-evaluation
of the WHERE clause under READ COMMITTED serialises concurrent reservations per scope. On SQLite this
repository uses its own engine whose transactions start with ``BEGIN IMMEDIATE``, so reservations take
the write lock up front instead of failing on a lock upgrade.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any

from sqlalchemy import case, delete, event, func, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from ..core.apikeys import new_id
from .engine import make_async_engine, make_async_session_factory
from .models import BudgetPeriodRow, BudgetReservationRow, UsageDailyRow, UsageLedgerRow
from .tenancy import TenantScope

log = logging.getLogger(__name__)

SOFT_LIMIT_RATIO = 0.8
SCOPE_COLUMNS = {"org": "organization_id", "project": "project_id", "key": "api_key_id"}


def month_of(dt: datetime) -> str:
    return dt.strftime("%Y-%m")


def month_start(dt: datetime) -> datetime:
    return dt.replace(day=1, hour=0, minute=0, second=0, microsecond=0)


@dataclass(frozen=True)
class BudgetScope:
    scope_type: str        # org | project | key
    scope_id: str
    limit_usd: float
    action: str            # reject | downgrade


@dataclass(frozen=True)
class Reservation:
    id: str
    amount_usd: float
    period_ids: tuple[int, ...]


class BudgetExceeded(Exception):
    def __init__(self, scope: BudgetScope):
        super().__init__(f"{scope.scope_type} budget exhausted")
        self.scope = scope


@dataclass(frozen=True)
class SoftLimitEvent:
    scope_type: str
    scope_id: str
    organization_id: str
    period: str
    spent_usd: float
    limit_usd: float


def _make_immediate(engine: AsyncEngine) -> None:
    """SQLite: start every transaction with BEGIN IMMEDIATE (documented aiosqlite recipe)."""

    @event.listens_for(engine.sync_engine, "connect")
    def _no_autobegin(dbapi_conn, _rec):  # pragma: no cover - driver plumbing
        dbapi_conn.isolation_level = None

    @event.listens_for(engine.sync_engine, "begin")
    def _begin(conn):  # pragma: no cover - driver plumbing
        conn.exec_driver_sql("BEGIN IMMEDIATE")


class FinanceRepository:
    def __init__(self, engine: AsyncEngine, database_url: str):
        self.engine = engine
        self.is_sqlite = engine.dialect.name == "sqlite"
        if self.is_sqlite:
            self.write_engine = make_async_engine(database_url)
            _make_immediate(self.write_engine)
        else:
            self.write_engine = engine
        self.sessions: async_sessionmaker[AsyncSession] = make_async_session_factory(engine)
        self.writes: async_sessionmaker[AsyncSession] = make_async_session_factory(self.write_engine)

    async def dispose(self) -> None:
        if self.write_engine is not self.engine:
            await self.write_engine.dispose()

    def _insert(self):
        return sqlite_insert if self.is_sqlite else pg_insert

    # ================================================================ reservations
    async def reserve(self, org_id: str, scopes: list[BudgetScope], amount: float, request_id: str,
                      ttl_s: float, now: datetime | None = None) -> Reservation:
        """Hold ``amount`` against every scope atomically, or raise ``BudgetExceeded``."""
        now = now or datetime.now(UTC)
        period = month_of(now)
        ids: list[int] = []
        async with self.writes.begin() as s:
            for sc in scopes:
                await self._ensure_period(s, org_id, sc, period, now)
                row = (await s.execute(
                    update(BudgetPeriodRow)
                    .where(BudgetPeriodRow.scope_type == sc.scope_type, BudgetPeriodRow.scope_id == sc.scope_id,
                           BudgetPeriodRow.period == period,
                           BudgetPeriodRow.spent_usd + BudgetPeriodRow.reserved_usd + amount <= sc.limit_usd)
                    .values(reserved_usd=BudgetPeriodRow.reserved_usd + amount, limit_usd=sc.limit_usd,
                            updated_at=now)
                    .returning(BudgetPeriodRow.id))).first()
                if row is None:
                    raise BudgetExceeded(sc)        # rolls back the holds already taken in this transaction
                ids.append(int(row[0]))
            rid = new_id("rsv")
            s.add(BudgetReservationRow(id=rid, request_id=request_id, organization_id=org_id, amount_usd=amount,
                                       period_ids=ids, status="held", created_at=now,
                                       expires_at=now + timedelta(seconds=ttl_s)))
        return Reservation(rid, amount, tuple(ids))

    async def _ensure_period(self, s: AsyncSession, org_id: str, sc: BudgetScope, period: str,
                             now: datetime) -> None:
        exists = await s.scalar(select(BudgetPeriodRow.id).where(
            BudgetPeriodRow.scope_type == sc.scope_type, BudgetPeriodRow.scope_id == sc.scope_id,
            BudgetPeriodRow.period == period))
        if exists is not None:
            return
        # A budget set mid-month starts from what the ledger already recorded this month.
        col = getattr(UsageLedgerRow, SCOPE_COLUMNS[sc.scope_type])
        spent = await s.scalar(select(func.coalesce(func.sum(UsageLedgerRow.cost_usd), 0.0))
                               .where(col == sc.scope_id, UsageLedgerRow.created_at >= month_start(now)))
        stmt = self._insert()(BudgetPeriodRow).values(
            organization_id=org_id, scope_type=sc.scope_type, scope_id=sc.scope_id, period=period,
            limit_usd=sc.limit_usd, spent_usd=float(spent or 0.0), reserved_usd=0.0, soft_notified=False,
            updated_at=now).on_conflict_do_nothing(index_elements=["scope_type", "scope_id", "period"])
        await s.execute(stmt)

    # ================================================================== settlement
    async def settle(self, reservation: Reservation | None, ledger: dict[str, Any],
                     now: datetime | None = None) -> list[SoftLimitEvent]:
        """Release the hold, add the actual cost and append the ledger row, in one transaction."""
        now = now or datetime.now(UTC)
        actual = float(ledger.get("cost_usd") or 0.0)
        events: list[SoftLimitEvent] = []
        async with self.writes.begin() as s:
            if reservation is not None:
                status = await s.scalar(select(BudgetReservationRow.status)
                                        .where(BudgetReservationRow.id == reservation.id))
                if status == "held":
                    # held -> settled: drop the hold, add the actual cost
                    release, charge = reservation.amount_usd, actual
                else:
                    # the sweeper already charged the full hold: correct it to the actual cost
                    release, charge = 0.0, actual - reservation.amount_usd
                await s.execute(update(BudgetReservationRow).where(BudgetReservationRow.id == reservation.id)
                                .values(status="settled"))
                for pid in reservation.period_ids:
                    await s.execute(update(BudgetPeriodRow).where(BudgetPeriodRow.id == pid).values(
                        reserved_usd=case((BudgetPeriodRow.reserved_usd - release < 0, 0.0),
                                          else_=BudgetPeriodRow.reserved_usd - release),
                        spent_usd=BudgetPeriodRow.spent_usd + charge, updated_at=now))
                rows = list(await s.scalars(select(BudgetPeriodRow).where(
                    BudgetPeriodRow.id.in_(reservation.period_ids), BudgetPeriodRow.soft_notified.is_(False),
                    BudgetPeriodRow.limit_usd.is_not(None))))
                for r in rows:
                    if r.limit_usd and r.spent_usd >= SOFT_LIMIT_RATIO * r.limit_usd:
                        r.soft_notified = True
                        events.append(SoftLimitEvent(r.scope_type, r.scope_id, r.organization_id, r.period,
                                                     r.spent_usd, r.limit_usd))
            else:
                # No budget applies; still keep period rows (if any exist) in step with spending.
                await self._charge_existing_periods(s, ledger, actual, now)
            s.add(UsageLedgerRow(**ledger))
        return events

    async def _charge_existing_periods(self, s: AsyncSession, ledger: dict[str, Any], actual: float,
                                       now: datetime) -> None:
        if not actual:
            return
        period = month_of(now)
        for stype, col in SCOPE_COLUMNS.items():
            sid = ledger.get(col)
            if sid:
                await s.execute(update(BudgetPeriodRow).where(
                    BudgetPeriodRow.scope_type == stype, BudgetPeriodRow.scope_id == sid,
                    BudgetPeriodRow.period == period).values(spent_usd=BudgetPeriodRow.spent_usd + actual))

    async def expire_stale(self, now: datetime | None = None) -> int:
        """Charge holds whose request never settled (crash, lost task) at their full reserved amount.

        Conservative by design: the budget may be over-counted, never under-counted. A late settle
        corrects the charge to the actual cost."""
        now = now or datetime.now(UTC)
        n = 0
        async with self.writes.begin() as s:
            stale = list(await s.scalars(select(BudgetReservationRow).where(
                BudgetReservationRow.status == "held", BudgetReservationRow.expires_at < now)))
            for r in stale:
                r.status = "expired"
                for pid in r.period_ids:
                    await s.execute(update(BudgetPeriodRow).where(BudgetPeriodRow.id == pid).values(
                        reserved_usd=case((BudgetPeriodRow.reserved_usd - r.amount_usd < 0, 0.0),
                                          else_=BudgetPeriodRow.reserved_usd - r.amount_usd),
                        spent_usd=BudgetPeriodRow.spent_usd + r.amount_usd, updated_at=now))
                n += 1
        if n:
            log.warning("expired stale budget reservations", extra={"count": n})
        return n

    # ======================================================================= reads
    async def periods(self, scope: TenantScope, period: str) -> list[BudgetPeriodRow]:
        async with self.sessions() as s:
            return list(await s.scalars(select(BudgetPeriodRow).where(
                BudgetPeriodRow.organization_id == scope.org_id, BudgetPeriodRow.period == period)
                .order_by(BudgetPeriodRow.scope_type, BudgetPeriodRow.scope_id)))

    async def ledger_row(self, scope: TenantScope, request_id: str) -> UsageLedgerRow | None:
        async with self.sessions() as s:
            return await s.scalar(select(UsageLedgerRow).where(UsageLedgerRow.request_id == request_id,
                                                               UsageLedgerRow.organization_id == scope.org_id))

    async def usage(self, scope: TenantScope | None, start: datetime, end: datetime, group_by: str) -> list[dict]:
        """Live aggregation over the ledger. ``group_by``: day | model | project | key | provider."""
        L = UsageLedgerRow
        dims = {"model": L.model_id, "project": L.project_id, "key": L.api_key_id, "provider": L.provider_id,
                "day": func.date(L.created_at)}
        dim = dims[group_by]
        conds = [L.created_at >= start, L.created_at < end]
        if scope is not None:
            conds.append(L.organization_id == scope.org_id)
            if scope.project_id:
                conds.append(L.project_id == scope.project_id)
        q: Any = (select(dim.label("k"), func.count(L.id), func.sum(L.input_tokens), func.sum(L.output_tokens),
                    func.sum(L.cost_usd), func.sum(case((L.usage_source == "estimated", 1), else_=0)),
                    func.sum(L.baseline_cost_usd), func.sum(L.savings_usd),
                    func.sum(case((L.savings_usd.is_not(None), 1), else_=0)),
                    func.sum(case((L.cached.is_(True), 1), else_=0)))
             .where(*conds).group_by(dim).order_by(dim))
        async with self.sessions() as s:
            rows = (await s.execute(q)).all()
        return [{"key": str(k) if k is not None else None, "requests": int(n), "input_tokens": int(ti or 0),
                 "output_tokens": int(to or 0), "cost_usd": round(float(c or 0.0), 8),
                 "estimated_usage_requests": int(est or 0),
                 "baseline_cost_usd": None if not sv_n else round(float(b or 0.0), 8),
                 "savings_usd": None if not sv_n else round(float(sv or 0.0), 8), "savings_requests": int(sv_n or 0),
                 "cached_requests": int(cached or 0)}
                for k, n, ti, to, c, est, b, sv, sv_n, cached in rows]

    async def daily(self, scope: TenantScope | None, start: date, end: date) -> list[UsageDailyRow]:
        conds = [UsageDailyRow.day >= start, UsageDailyRow.day <= end]
        if scope is not None:
            conds.append(UsageDailyRow.organization_id == scope.org_id)
        async with self.sessions() as s:
            return list(await s.scalars(select(UsageDailyRow).where(*conds)
                                        .order_by(UsageDailyRow.day, UsageDailyRow.model_id)))

    async def aggregate_day(self, day: date) -> int:
        """Rebuild the rollup for one UTC day from the ledger (idempotent)."""
        L = UsageLedgerRow
        start = datetime(day.year, day.month, day.day, tzinfo=UTC)
        end = start + timedelta(days=1)
        q = (select(L.organization_id, func.coalesce(L.project_id, ""), func.coalesce(L.api_key_id, ""),
                    func.coalesce(L.model_id, ""), func.coalesce(L.provider_id, ""), func.count(L.id),
                    func.coalesce(func.sum(L.input_tokens), 0), func.coalesce(func.sum(L.output_tokens), 0),
                    func.coalesce(func.sum(L.cost_usd), 0.0),
                    func.sum(case((L.usage_source == "estimated", 1), else_=0)),
                    func.coalesce(func.sum(L.baseline_cost_usd), 0.0), func.coalesce(func.sum(L.savings_usd), 0.0),
                    func.sum(case((L.savings_usd.is_not(None), 1), else_=0)),
                    func.sum(case((L.cached.is_(True), 1), else_=0)))
             .where(L.created_at >= start, L.created_at < end)
             .group_by(L.organization_id, L.project_id, L.api_key_id, L.model_id, L.provider_id))
        now = datetime.now(UTC)
        async with self.writes.begin() as s:
            rows = (await s.execute(q)).all()
            await s.execute(delete(UsageDailyRow).where(UsageDailyRow.day == day))
            for org, prj, key, model, prov, n, ti, to, c, est, b, sv, sv_n, cached in rows:
                s.add(UsageDailyRow(day=day, organization_id=org, project_id=prj, api_key_id=key, model_id=model,
                                    provider_id=prov, requests=int(n), input_tokens=int(ti), output_tokens=int(to),
                                    cost_usd=float(c), estimated_usage_requests=int(est or 0),
                                    baseline_cost_usd=float(b), savings_usd=float(sv),
                                    savings_requests=int(sv_n or 0), cached_requests=int(cached or 0),
                                    updated_at=now))
        return len(rows)
