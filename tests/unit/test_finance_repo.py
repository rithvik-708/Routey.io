"""Budget reservations: no overspend under concurrency, atomic multi-scope holds, settlement, sweeper.

Runs on SQLite by default and on Postgres when ROUTY_TEST_PG_URL is set (see tests/conftest.py)."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import pytest

from routy.db.engine import make_async_engine, upgrade_head
from routy.db.finance import BudgetExceeded, BudgetScope, FinanceRepository, month_of
from routy.db.tenancy import TenantScope
from routy.services.finance import cost_of, input_token_upper_bound, output_token_cap

ORG = "org_default"


@pytest.fixture
async def repo(database_url):
    await asyncio.to_thread(upgrade_head, database_url)
    engine = make_async_engine(database_url)
    r = FinanceRepository(engine, database_url)
    yield r
    await r.dispose()
    await engine.dispose()


def ledger(rid: str, cost: float, **kw) -> dict:
    return {"request_id": rid, "created_at": datetime.now(UTC), "organization_id": ORG, "project_id": "prj_default",
            "api_key_id": kw.pop("key", "key_a"), "status": "success", "usage_source": "provider", "cost_usd": cost,
            **kw}


async def periods(repo) -> dict:
    return {(p.scope_type, p.scope_id): p for p in await repo.periods(TenantScope(ORG), month_of(datetime.now(UTC)))}


async def test_concurrent_reservations_never_exceed_the_limit(repo):
    scope = BudgetScope("key", "key_a", limit_usd=1.0, action="reject")

    async def one(i: int) -> bool:
        try:
            await repo.reserve(ORG, [scope], 0.1, f"r{i}", ttl_s=600)
            return True
        except BudgetExceeded:
            return False

    results = await asyncio.gather(*(one(i) for i in range(40)))
    p = (await periods(repo))[("key", "key_a")]
    assert sum(results) == 10, results            # exactly limit / amount holds succeed
    assert p.spent_usd + p.reserved_usd <= 1.0 + 1e-9
    assert p.reserved_usd == pytest.approx(1.0)


async def test_multi_scope_reservation_is_atomic(repo):
    key = BudgetScope("key", "key_a", 10.0, "reject")
    project = BudgetScope("project", "prj_default", 0.05, "reject")
    with pytest.raises(BudgetExceeded) as e:
        await repo.reserve(ORG, [key, project], 0.1, "r1", ttl_s=600)
    assert e.value.scope.scope_type == "project"
    ps = await periods(repo)
    # the key hold taken before the project check was rolled back
    assert ("key", "key_a") not in ps or ps[("key", "key_a")].reserved_usd == 0


async def test_settle_releases_hold_and_charges_actual_and_soft_limit(repo):
    scope = BudgetScope("key", "key_a", 1.0, "reject")
    r1 = await repo.reserve(ORG, [scope], 0.5, "r1", ttl_s=600)
    assert await repo.settle(r1, ledger("r1", 0.3)) == []
    p = (await periods(repo))[("key", "key_a")]
    assert (p.spent_usd, p.reserved_usd) == (pytest.approx(0.3), pytest.approx(0.0))
    r2 = await repo.reserve(ORG, [scope], 0.6, "r2", ttl_s=600)
    events = await repo.settle(r2, ledger("r2", 0.55))
    assert [(e.scope_type, round(e.spent_usd, 2)) for e in events] == [("key", 0.85)]   # crossed 80%
    r3 = await repo.reserve(ORG, [scope], 0.1, "r3", ttl_s=600)
    assert await repo.settle(r3, ledger("r3", 0.01)) == []                             # notified once
    with pytest.raises(BudgetExceeded):
        await repo.reserve(ORG, [scope], 0.2, "r4", ttl_s=600)


async def test_stale_reservation_charged_conservatively_then_corrected(repo):
    scope = BudgetScope("key", "key_a", 1.0, "reject")
    r = await repo.reserve(ORG, [scope], 0.4, "r1", ttl_s=60)
    assert await repo.expire_stale(datetime.now(UTC) + timedelta(seconds=120)) == 1
    p = (await periods(repo))[("key", "key_a")]
    assert (p.spent_usd, p.reserved_usd) == (pytest.approx(0.4), pytest.approx(0.0))   # full hold charged
    await repo.settle(r, ledger("r1", 0.1))                                            # late settle corrects
    p = (await periods(repo))[("key", "key_a")]
    assert (p.spent_usd, p.reserved_usd) == (pytest.approx(0.1), pytest.approx(0.0))


async def test_budget_set_mid_month_counts_existing_ledger_spend(repo):
    await repo.settle(None, ledger("before", 0.7))                       # spent before any budget existed
    with pytest.raises(BudgetExceeded):
        await repo.reserve(ORG, [BudgetScope("key", "key_a", 1.0, "reject")], 0.5, "r1", ttl_s=600)
    await repo.reserve(ORG, [BudgetScope("key", "key_a", 1.0, "reject")], 0.25, "r2", ttl_s=600)


async def test_daily_aggregation_is_idempotent(repo):
    await repo.settle(None, ledger("a", 0.2, model_id="m1", input_tokens=10, output_tokens=5))
    await repo.settle(None, ledger("b", 0.3, model_id="m1", input_tokens=10, output_tokens=5,
                                   baseline_cost_usd=0.5, savings_usd=0.2))
    await repo.settle(None, ledger("c", 0.1, model_id="m2", usage_source="estimated"))
    today = datetime.now(UTC).date()
    assert await repo.aggregate_day(today) == 2
    assert await repo.aggregate_day(today) == 2
    rows = {r.model_id: r for r in await repo.daily(TenantScope(ORG), today, today)}
    assert rows["m1"].requests == 2 and rows["m1"].cost_usd == pytest.approx(0.5)
    assert rows["m1"].savings_requests == 1 and rows["m1"].savings_usd == pytest.approx(0.2)
    assert rows["m2"].estimated_usage_requests == 1


def test_cost_helpers():
    from routy.core.request_validator import ChatCompletionRequest
    from routy.registry.schemas import ModelConfig, PriceVersion

    price = PriceVersion(input_per_1m_tokens=1.0, output_per_1m_tokens=2.0, effective_from="2026-01-01")
    assert cost_of(price, 1_000_000, 500_000) == pytest.approx(2.0)
    assert cost_of(PriceVersion(input_per_1m_tokens=None, output_per_1m_tokens=2.0, effective_from="2026-01-01"),
                   1, 1) is None
    body = ChatCompletionRequest(model="m", messages=[{"role": "user", "content": "héllo wörld " * 50}], max_tokens=64)
    assert input_token_upper_bound(body) > len("héllo wörld " * 50) / 4     # comfortably above a real tokenizer
    m = ModelConfig(id="p/m", provider="p", provider_model_id="m", metadata={"max_output_tokens": 32})
    assert output_token_cap(body, m, 4096) == 32
    assert output_token_cap(ChatCompletionRequest(model="m", messages=[{"role": "user", "content": "x"}]),
                            ModelConfig(id="p/m", provider="p", provider_model_id="m"), 4096) == 4096
