"""Budgets and the ledger end to end: 402 contract, downgrade, honest cost/savings, usage APIs."""

from __future__ import annotations

import httpx
import openai
import pytest

from tests.conftest import ADMIN, AUTH, base_config, openai_completion
from tests.e2e.test_tenancy import bearer, new_org, new_project_key

MSG = {"model": "openai/gpt-4.1-mini", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100}


def priced_config() -> dict:
    cfg = base_config()
    for m in cfg["models"]:
        if m["id"] == "groq/gpt-oss-20b":
            m["pricing"] = [{"input_per_1m_tokens": 0.1, "output_per_1m_tokens": 0.2, "effective_from": "2026-01-01"}]
    return cfg


@pytest.fixture
def ok(upstream):
    upstream.on("api.openai.com", lambda r: httpx.Response(200, json=openai_completion(prompt_tokens=10,
                                                                                      completion_tokens=5)))
    upstream.on("api.groq.com", lambda r: httpx.Response(200, json=openai_completion(prompt_tokens=10,
                                                                                    completion_tokens=5)))
    upstream.on("api.anthropic.com", lambda r: httpx.Response(500, json={"error": {"message": "x"}}))
    return upstream


async def ledger(h, admin_key: str, **params) -> dict:
    await h.gateway.finance.flush()
    return (await h.client.get("/admin/usage", headers=bearer(admin_key), params=params)).json()


async def test_ledger_actual_cost_and_savings_vs_baseline(make_app, ok):
    async with make_app(priced_config()) as h:
        _, admin = await new_org(h, "Ledger")
        pid, kid, key = await new_project_key(h, admin)
        await h.client.patch(f"/admin/projects/{pid}", headers=bearer(admin),
                             json={"baseline_model": "anthropic/sonnet"})
        h.gateway.finance.invalidate()
        assert (await h.client.post("/v1/chat/completions", headers=bearer(key), json=MSG)).status_code == 200
        u = await ledger(h, admin, group_by="model")
        row = u["data"][0]
        actual = (10 * 1.0 + 5 * 2.0) / 1e6                 # provider usage x price at request time
        baseline = (10 * 2.0 + 5 * 10.0) / 1e6              # same tokens at the baseline's price
        assert row["key"] == "openai/gpt-4.1-mini" and row["cost_usd"] == pytest.approx(actual)
        assert row["baseline_cost_usd"] == pytest.approx(baseline)
        assert row["savings_usd"] == pytest.approx(baseline - actual)
        assert u["total"]["estimated_usage_requests"] == 0


async def test_missing_usage_is_estimated_and_flagged_without_savings(make_app, upstream):
    upstream.on("api.openai.com", lambda r: httpx.Response(200, json=openai_completion("x" * 400, prompt_tokens=None)))
    async with make_app() as h:
        _, admin = await new_org(h, "NoUsage")
        pid, _, key = await new_project_key(h, admin)
        await h.client.patch(f"/admin/projects/{pid}", headers=bearer(admin), json={"baseline_model": "anthropic/sonnet"})
        h.gateway.finance.invalidate()
        await h.client.post("/v1/chat/completions", headers=bearer(key), json=MSG)
        u = await ledger(h, admin, group_by="model")
        row = u["data"][0]
        assert row["estimated_usage_requests"] == 1 and row["output_tokens"] == 100   # 400 chars / 4, flagged
        assert row["savings_usd"] is None and u["total"]["savings_usd"] is None       # never from estimates
        # telemetry still reports provider usage only (Phase 1 contract)
        await h.flush()
        rec = (await h.recent(1))[0]
        assert rec["usage_source"] == "unavailable" and rec["input_tokens"] is None


async def test_hard_budget_rejects_with_402_via_openai_sdk(make_app, ok):
    async with make_app() as h:
        _, admin = await new_org(h, "Broke")
        _, kid, key = await new_project_key(h, admin, monthly_budget_usd=0.0001)
        client = openai.AsyncOpenAI(api_key=key, base_url="http://routy/v1", http_client=h.client, max_retries=0)
        with pytest.raises(openai.APIStatusError) as e:
            await client.chat.completions.create(**MSG)
        assert e.value.status_code == 402 and e.value.code == "budget_exceeded"
        assert ok.count("api.openai.com") == 0                          # rejected before any upstream call


async def test_spending_stops_at_the_budget(make_app, ok):
    async with make_app() as h:
        _, admin = await new_org(h, "Tight")
        _, kid, key = await new_project_key(h, admin, monthly_budget_usd=0.0004)
        codes = []
        for _ in range(30):
            r = await h.client.post("/v1/chat/completions", headers=bearer(key), json=MSG)
            codes.append(r.status_code)
            await h.gateway.finance.flush()
            if r.status_code == 402:
                break
        assert codes[-1] == 402 and set(codes[:-1]) == {200}
        b = (await h.client.get("/admin/budgets", headers=bearer(admin))).json()["data"]
        k = next(x for x in b if x["scope_type"] == "key")
        assert k["spent_usd"] + k["reserved_usd"] <= 0.0004 + 1e-12 and k["reserved_usd"] == 0


async def test_project_and_org_budgets_apply(make_app, ok):
    async with make_app() as h:
        org_id, admin = await new_org(h, "Layers")
        pid, _, key = await new_project_key(h, admin)
        r = await h.client.patch("/admin/organization", headers=bearer(admin), json={"monthly_budget_usd": 0.00001})
        assert r.status_code == 200 and r.json()["monthly_budget_usd"] == 0.00001
        r = await h.client.post("/v1/chat/completions", headers=bearer(key), json=MSG)
        assert r.status_code == 402 and "organization budget" in r.json()["error"]["message"]
        await h.client.patch("/admin/organization", headers=bearer(admin), json={"monthly_budget_usd": None})
        await h.client.patch(f"/admin/projects/{pid}", headers=bearer(admin), json={"monthly_budget_usd": 0.00001})
        r = await h.client.post("/v1/chat/completions", headers=bearer(key), json=MSG)
        assert r.status_code == 402 and "project budget" in r.json()["error"]["message"]
        await h.client.patch(f"/admin/projects/{pid}", headers=bearer(admin), json={"monthly_budget_usd": None})
        assert (await h.client.post("/v1/chat/completions", headers=bearer(key), json=MSG)).status_code == 200


async def test_downgrade_picks_cheapest_capable_model(make_app, ok):
    async with make_app(priced_config()) as h:
        _, admin = await new_org(h, "Frugal")
        _, _, key = await new_project_key(h, admin, monthly_budget_usd=0.0001, budget_action="downgrade")
        r = await h.client.post("/v1/chat/completions", headers=bearer(key), json=MSG)
        assert r.status_code == 200, r.text
        assert r.headers["x-routy-budget-downgraded"] == "1" and r.headers["x-routy-model"] == "groq/gpt-oss-20b"
        assert r.headers["x-routy-routing-strategy"] == "static+budget_downgrade"
        # a request that needs tools cannot be downgraded to a model without tools -> 402
        tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
        r = await h.client.post("/v1/chat/completions", headers=bearer(key), json={**MSG, "tools": tools})
        assert r.status_code == 402
        await h.flush()
        rec = (await h.recent(2))[1]
        assert "budget downgrade" in rec["routing"]["reason"]


async def test_unpriced_primary_under_budget_is_refused(make_app, ok):
    async with make_app() as h:
        _, admin = await new_org(h, "Unpriced")
        _, _, key = await new_project_key(h, admin, monthly_budget_usd=5.0)
        r = await h.client.post("/v1/chat/completions", headers=bearer(key), json={**MSG, "model": "groq/gpt-oss-20b"})
        assert r.status_code == 402 and r.json()["error"]["code"] == "budget_unpriced_model"
        # without a budget, unpriced models work as in Phase 1
        _, _, free_key = await new_project_key(h, admin, slug="free")
        r = await h.client.post("/v1/chat/completions", headers=bearer(free_key),
                                json={**MSG, "model": "groq/gpt-oss-20b"})
        assert r.status_code == 200


async def test_failed_requests_cost_nothing_and_release_holds(make_app, upstream):
    upstream.on("api.openai.com", lambda r: httpx.Response(400, json={"error": {"message": "bad"}}))
    async with make_app() as h:
        _, admin = await new_org(h, "Fails")
        _, _, key = await new_project_key(h, admin, monthly_budget_usd=1.0)
        assert (await h.client.post("/v1/chat/completions", headers=bearer(key), json=MSG)).status_code == 400
        u = await ledger(h, admin, group_by="model")
        assert u["total"]["cost_usd"] == 0 and u["total"]["requests"] == 1
        b = (await h.client.get("/admin/budgets", headers=bearer(admin))).json()["data"]
        assert b[0]["reserved_usd"] == 0 and b[0]["spent_usd"] == 0


async def test_usage_isolation_and_daily_rollup(make_app, ok):
    async with make_app() as h:
        _, admin_a = await new_org(h, "UA")
        _, admin_b = await new_org(h, "UB")
        _, _, key_a = await new_project_key(h, admin_a)
        await h.client.post("/v1/chat/completions", headers=bearer(key_a), json=MSG)
        await h.client.post("/v1/chat/completions", headers=AUTH, json=MSG)        # default org
        assert (await ledger(h, admin_b))["total"]["requests"] == 0
        assert (await ledger(h, admin_a))["total"]["requests"] == 1
        assert (await ledger(h, ADMIN.get("Authorization").split()[1]))["total"]["requests"] == 2  # platform: all
        r = await h.client.post("/platform/usage/aggregate", headers=ADMIN, json={"days": 1})
        assert r.status_code == 200 and list(r.json()["aggregated"].values()) == [2]
        daily_a = (await h.client.get("/admin/usage/daily", headers=bearer(admin_a))).json()["data"]
        assert len(daily_a) == 1 and daily_a[0]["requests"] == 1
        assert (await h.client.get("/admin/usage/daily", headers=bearer(admin_b))).json()["data"] == []
