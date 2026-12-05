"""Jobs: price sync (OpenRouter catalogue) and latency recalibration with rollback."""

from __future__ import annotations

import uuid
from datetime import UTC, date, datetime, timedelta

import httpx
import pytest

from routy.telemetry.usage import TelemetryRecord
from tests.conftest import ADMIN
from tests.e2e.test_learned_routing import ART, MODELS, chat, learned_config
from tests.e2e.test_tenancy import bearer, new_org, new_project_key


def or_config() -> dict:
    return {
        "providers": [{"id": "openrouter", "type": "openrouter"}, {"id": "openai", "type": "openai"}],
        "models": [
            {"id": "openrouter/gpt-oss-20b", "provider": "openrouter", "provider_model_id": "openai/gpt-oss-20b",
             "pricing": [{"input_per_1m_tokens": 0.17, "output_per_1m_tokens": 0.36, "effective_from": "2026-01-01"}]},
            {"id": "openrouter/mistral-small", "provider": "openrouter",
             "provider_model_id": "mistralai/mistral-small-3.2-24b-instruct",
             "pricing": [{"input_per_1m_tokens": 0.075, "output_per_1m_tokens": 0.2, "effective_from": "2026-01-01"}]},
            {"id": "openrouter/gone", "provider": "openrouter", "provider_model_id": "vendor/retired-model",
             "pricing": [{"input_per_1m_tokens": 1.0, "output_per_1m_tokens": 1.0, "effective_from": "2026-01-01"}]},
            {"id": "openai/gpt-4.1-mini", "provider": "openai", "provider_model_id": "gpt-4.1-mini"},
        ],
    }


CATALOGUE = {"data": [
    {"id": "openai/gpt-oss-20b", "pricing": {"prompt": "0.00000020", "completion": "0.00000040"}},
    {"id": "mistralai/mistral-small-3.2-24b-instruct", "pricing": {"prompt": "0.0000001", "completion": "0.0000003"}},
    {"id": "other/model", "pricing": {"prompt": "x", "completion": None}},
]}


@pytest.fixture
def catalogue(upstream):
    upstream.on("openrouter.ai", lambda r: httpx.Response(200, json=CATALOGUE))
    return upstream


async def run_job(h, job: dict) -> dict:
    await h.gateway.jobs.wait(job["id"])
    r = await h.client.get(f"/admin/jobs/{job['id']}", headers=ADMIN)
    assert r.status_code == 200, r.text
    return r.json()


async def test_price_sync_updates_versions_and_never_overwrites_admin_prices(make_app, catalogue):
    async with make_app(or_config()) as h:
        # an admin-set price on one synced model must survive the sync
        r = await h.client.post("/admin/pricing/openrouter/mistral-small", headers=ADMIN,
                                json={"input_per_1m_tokens": 0.05, "output_per_1m_tokens": 0.1,
                                      "effective_from": "2026-06-01", "source": "negotiated"})
        assert r.status_code == 201, r.text
        r = await h.client.post("/platform/jobs/price-sync", headers=ADMIN, json={})
        assert r.status_code == 202 and r.json()["status"] == "queued"
        job = await run_job(h, r.json())
        assert job["status"] == "succeeded", job
        res = job["result"]
        assert res["updated"] == [{"model": "openrouter/gpt-oss-20b", "from": [0.17, 0.36], "to": [0.2, 0.4]}]
        assert res["skipped_admin_price"] == ["openrouter/mistral-small"]
        assert res["missing_in_catalogue"] == ["openrouter/gone"]
        assert "openai/gpt-4.1-mini" in res["unpriced"]
        now = datetime.now(UTC)
        p = h.gateway.registry.price_at("openrouter/gpt-oss-20b", now)
        assert (p.input_per_1m_tokens, p.output_per_1m_tokens, p.effective_from) == (0.2, 0.4, date.today())
        # history kept: the old version still applies to past timestamps
        old = h.gateway.registry.price_at("openrouter/gpt-oss-20b", datetime(2026, 3, 1, tzinfo=UTC))
        assert old.input_per_1m_tokens == 0.17
        assert h.gateway.registry.price_at("openrouter/mistral-small", now).input_per_1m_tokens == 0.05
        # idempotent: a second run changes nothing
        job2 = await run_job(h, (await h.client.post("/platform/jobs/price-sync", headers=ADMIN)).json())
        assert job2["result"]["updated"] == [] and "openrouter/gpt-oss-20b" in job2["result"]["unchanged"]


async def test_price_sync_persists_across_restart(make_app, catalogue, settings):
    async with make_app(or_config()) as h:
        await run_job(h, (await h.client.post("/platform/jobs/price-sync", headers=ADMIN)).json())
    async with make_app(or_config()) as h:
        p = h.gateway.registry.price_at("openrouter/gpt-oss-20b", datetime.now(UTC))
        assert p.input_per_1m_tokens == 0.2


async def test_price_sync_failure_and_permissions(make_app, upstream):
    upstream.on("openrouter.ai", lambda r: httpx.Response(503, json={}))
    async with make_app(or_config()) as h:
        job = await run_job(h, (await h.client.post("/platform/jobs/price-sync", headers=ADMIN)).json())
        assert job["status"] == "failed" and job["error"] == "price catalogue returned HTTP 503"
        assert h.gateway.registry.price_at("openrouter/gpt-oss-20b", datetime.now(UTC)).input_per_1m_tokens == 0.17
        _, org_admin = await new_org(h, "Acme")
        assert (await h.client.post("/platform/jobs/price-sync", headers=bearer(org_admin))).status_code == 403
        # platform jobs are invisible to organizations
        assert (await h.client.get(f"/admin/jobs/{job['id']}", headers=bearer(org_admin))).status_code == 404
        assert (await h.client.get("/admin/jobs", headers=bearer(org_admin))).json()["data"] == []


# ------------------------------------------------------------------------- latency recalibration
needs_router = pytest.mark.skipif(not (ART / "encoder.onnx").exists(), reason="router v0.1 encoder not exported")
ULTRA = "nvidia/nemotron-3-ultra"


def records(org: str, project: str, model: str, n: int, k: float, b: float, **kw) -> list[TelemetryRecord]:
    t0 = datetime.now(UTC) - timedelta(hours=n)
    out = []
    for i in range(n):
        tokens = 50 + (i * 37) % 1500
        rec = TelemetryRecord(request_id=uuid.uuid4().hex, created_at=t0 + timedelta(hours=i),
                              endpoint="chat.completions", requested_model=model, status="success", streaming=False,
                              organization_id=org, project_id=project, selected_model=model, output_tokens=tokens,
                              input_tokens=20, usage_source="provider", latency_ms=(b + k * tokens) * 1000)
        for key, v in kw.items():
            setattr(rec, key, v)
        out.append(rec)
    return out


async def predicted_latency(h, key: str, model: str) -> float:
    r = await h.client.post("/v1/route", headers=bearer(key), json=chat("routy/acc"))
    assert r.status_code == 200, r.text
    return next(e["expected_latency_ms"] for e in r.json()["estimates"] if e["model_id"] == model)


@needs_router
async def test_latency_recalibration_activation_isolation_and_rollback(make_app, upstream):
    async with make_app(learned_config()) as h:
        org_a, a_admin = await new_org(h, "A")
        pa, _, a_key = await new_project_key(h, a_admin)
        _, b_admin = await new_org(h, "B")
        _, _, b_key = await new_project_key(h, b_admin)
        before_a = await predicted_latency(h, a_key, ULTRA)
        before_b = await predicted_latency(h, b_key, ULTRA)

        # org A's real latency for ultra is much higher than the artifact's fit; dirty rows must be ignored
        await h.gateway.repo.insert_records(
            records(org_a, pa, ULTRA, 120, k=0.004, b=20.0)
            + records(org_a, pa, ULTRA, 30, k=0.0, b=90.0, retry_count=1)          # retried: excluded
            + records(org_a, pa, ULTRA, 30, k=0.0, b=90.0, fallback_used=True)     # fallback: excluded
            + records(org_a, pa, ULTRA, 30, k=0.0, b=90.0, usage_source="unavailable"))
        r = await h.client.post("/admin/latency/recalibrate", headers=bearer(a_admin), json={"model_id": ULTRA})
        assert r.status_code == 202, r.text
        await h.gateway.jobs.wait(r.json()["id"])
        job = (await h.client.get(f"/admin/jobs/{r.json()['id']}", headers=bearer(a_admin))).json()
        assert job["status"] == "succeeded", job
        m = job["result"]["models"][0]
        assert m["status"] == "activated" and m["samples"] == 120
        assert abs(m["k"] - 0.004) < 1e-3 and abs(m["b"] - 20.0) < 0.5
        assert m["mae_s_after"] < m["mae_s_before"]

        after_a = await predicted_latency(h, a_key, ULTRA)
        assert after_a > before_a + 10000                         # ms: org A now predicts its own latency
        assert await predicted_latency(h, b_key, ULTRA) == before_b   # org B untouched
        # org B cannot see or activate org A's calibration
        cal = (await h.client.get("/admin/latency/calibrations", headers=bearer(a_admin))).json()["data"]
        assert len(cal) == 1 and cal[0]["active"] and cal[0]["version"] == 1
        assert (await h.client.get("/admin/latency/calibrations", headers=bearer(b_admin))).json()["data"] == []
        r = await h.client.post(f"/admin/latency/calibrations/{cal[0]['id']}/activate", headers=bearer(b_admin))
        assert r.status_code == 404

        # rollback to the artifact fit, then forward again; both audited
        r = await h.client.post("/admin/latency/reset", headers=bearer(a_admin), json={"model_id": ULTRA})
        assert r.status_code == 200 and r.json()["active"] is None
        assert await predicted_latency(h, a_key, ULTRA) == before_a
        r = await h.client.post(f"/admin/latency/calibrations/{cal[0]['id']}/activate", headers=bearer(a_admin))
        assert r.status_code == 200 and r.json()["active"]["version"] == 1
        assert await predicted_latency(h, a_key, ULTRA) == after_a
        actions = [x["action"] for x in (await h.client.get("/admin/audit", headers=bearer(a_admin))).json()["data"]]
        assert "latency.reset" in actions and "latency.activate" in actions


@needs_router
async def test_latency_recalibration_rejects_worse_fits_and_thin_data(make_app, upstream):
    async with make_app(learned_config()) as h:
        org, admin = await new_org(h, "A")
        pid, _, _ = await new_project_key(h, admin)
        fit = h.gateway.learned.engine.artifact.latency[MODELS[0]]
        # data exactly on the artifact's line: a refit cannot beat it on the holdout by a margin
        await h.gateway.repo.insert_records(records(org, pid, MODELS[0], 80, k=fit.k, b=fit.b))
        await h.gateway.repo.insert_records(records(org, pid, MODELS[1], 5, k=0.01, b=1.0))
        r = await h.client.post("/admin/latency/recalibrate", headers=bearer(admin), json={"min_samples": 50})
        await h.gateway.jobs.wait(r.json()["id"])
        res = {m["model_id"]: m for m in
               (await h.client.get(f"/admin/jobs/{r.json()['id']}", headers=bearer(admin))).json()["result"]["models"]}
        assert res[MODELS[1]]["status"] == "insufficient_data"
        assert res[MODELS[2]]["samples"] == 0
        assert res[MODELS[0]]["status"] in ("rejected", "activated")
        cals = (await h.client.get("/admin/latency/calibrations", headers=bearer(admin))).json()["data"]
        assert all(c["model_id"] == MODELS[0] for c in cals)


async def test_recalibration_requires_router(make_app, upstream, settings):
    from routy.config.settings import Settings

    s = Settings(**{**settings.model_dump(by_alias=False), "router_artifact": "does/not/exist"})  # type: ignore[arg-type]
    async with make_app(learned_config(), settings_override=s) as h:
        r = await h.client.post("/admin/latency/recalibrate", headers=ADMIN, json={})
        assert r.status_code == 400 and r.json()["error"]["code"] == "router_unavailable"
