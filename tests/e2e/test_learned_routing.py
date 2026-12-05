"""Learned routing end to end: virtual policy models, project policies, telemetry of predictions.

Upstreams are mocked; the router itself is the real v0.1 artifact (skipped if the ONNX encoder is absent).
"""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from routy.config.settings import Settings
from tests.conftest import ADMIN, AUTH, openai_completion
from tests.e2e.test_tenancy import bearer, new_org, new_project_key

ART = Path(__file__).resolve().parents[2] / "artifacts" / "router-v0.1"
pytestmark = pytest.mark.skipif(not (ART / "encoder.onnx").exists(), reason="router v0.1 encoder not exported")

MODELS = ["nvidia/nemotron-3.5-lightning", "nvidia/minimax-m3.1-flash", "nvidia/nemotron-3-ultra",
          "gemini/gemini-3.1-flash-lite", "gemini/gemini-3.5-flash-lite"]
PROMPT = "Prove that the square root of 2 is irrational."


def learned_config() -> dict:
    # Every artifact model is served by the (mocked) NIM endpoint; the ids are what the router scores.
    return {
        "providers": [{"id": "nvidia_nim", "type": "nvidia_nim"}, {"id": "openai", "type": "openai"}],
        "models": [
            *[{"id": m, "provider": "nvidia_nim", "provider_model_id": m.split("/", 1)[1],
               "pricing": [{"input_per_1m_tokens": 0.1 * (i + 1), "output_per_1m_tokens": 0.4 * (i + 1),
                            "effective_from": "2026-01-01", "source": "test"}]}
              for i, m in enumerate(MODELS)],
            {"id": "openai/gpt-4.1-mini", "provider": "openai", "provider_model_id": "gpt-4.1-mini",
             "pricing": [{"input_per_1m_tokens": 1.0, "output_per_1m_tokens": 2.0, "effective_from": "2026-01-01"}]},
        ],
        "aliases": {"fast": {"model": "openai/gpt-4.1-mini"}},
    }


@pytest.fixture
def nim(upstream):
    def handler(r: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=openai_completion("ok"))

    upstream.on("integrate.api.nvidia.com", handler)
    upstream.on("api.openai.com", handler)
    return upstream


def chat(model: str, text: str = PROMPT) -> dict:
    return {"model": model, "messages": [{"role": "user", "content": text}]}


async def test_virtual_models_route_with_predictions_and_telemetry(make_app, nim):
    async with make_app(learned_config()) as h:
        r = await h.client.post("/v1/chat/completions", headers=AUTH, json=chat("routy/balance"))
        assert r.status_code == 200, r.text
        assert r.headers["x-routy-routing-strategy"] == "learned:balance"
        chosen = r.headers["x-routy-model"]
        assert chosen in MODELS
        assert nim.bodies("integrate.api.nvidia.com")[-1]["model"] == chosen.split("/", 1)[1]
        await h.flush()
        rec = (await h.recent(1))[0]
        assert rec["policy"] == "balance"
        ex = rec["routing"]
        assert ex["router_version"] == "v0.1" and ex["routing_ms"] is not None
        assert rec["predicted"]["p_correct"] is not None
        assert rec["predicted"]["cost_usd"] is not None
        assert {c["model_id"] for c in ex["candidates"]} == set(MODELS)
        assert set(ex["pareto"]) <= set(MODELS)


async def test_acc_mode_matches_engine_argmax_and_is_deterministic(make_app, nim):
    async with make_app(learned_config()) as h:
        engine = h.gateway.learned.engine
        out = engine.predict(PROMPT, PROMPT, None)
        best = out.models[int(out.p_correct.argmax())]
        picks = set()
        for _ in range(3):
            r = await h.client.post("/v1/route", headers=AUTH, json=chat("routy/acc"))
            assert r.status_code == 200, r.text
            picks.add(r.json()["primary"])
        assert picks == {best}
        body = r.json()
        assert body["strategy"] == "learned:acc" and body["router_version"] == "v0.1"
        assert len(body["estimates"]) == 5 and body["routing_ms"] >= 0
        assert nim.count("integrate.api.nvidia.com") == 0     # /v1/route never executes


async def test_pinned_models_are_unchanged(make_app, nim):
    async with make_app(learned_config()) as h:
        r = await h.client.post("/v1/chat/completions", headers=AUTH, json=chat("nvidia/nemotron-3-ultra"))
        assert r.status_code == 200
        assert r.headers["x-routy-model"] == "nvidia/nemotron-3-ultra"
        assert not r.headers["x-routy-routing-strategy"].startswith("learned")


async def test_models_list_shows_virtual_models(make_app, nim):
    async with make_app(learned_config()) as h:
        ids = {m["id"]: m for m in (await h.client.get("/v1/models", headers=AUTH)).json()["data"]}
        for v in ("routy/balance", "routy/efficient", "routy/acc", "routy/auto"):
            assert v in ids
        assert set(ids["routy/balance"]["routy"]["candidates"]) == set(MODELS)


async def test_router_unavailable_returns_503(make_app, nim, settings):
    s = Settings(**{**settings.model_dump(by_alias=False), "router_artifact": "does/not/exist"})  # type: ignore[arg-type]
    async with make_app(learned_config(), settings_override=s) as h:
        r = await h.client.post("/v1/chat/completions", headers=AUTH, json=chat("routy/balance"))
        assert r.status_code == 503, r.text
        assert r.json()["error"]["code"] == "router_unavailable"
        r = await h.client.post("/v1/chat/completions", headers=AUTH, json=chat("nvidia/nemotron-3-ultra"))
        assert r.status_code == 200


async def test_project_policy_alias_lifecycle(make_app, nim):
    async with make_app(learned_config()) as h:
        _, admin = await new_org(h, "Acme")
        pid, _, key = await new_project_key(h, admin)
        two = ["nvidia/nemotron-3.5-lightning", "gemini/gemini-3.1-flash-lite"]
        r = await h.client.post("/admin/policies", headers=bearer(admin),
                                json={"project_id": pid, "alias": "cheap", "mode": "efficient", "candidates": two})
        assert r.status_code == 201, r.text
        pol = r.json()
        for _ in range(2):
            r = await h.client.post("/v1/route", headers=bearer(key), json=chat("cheap"))
            assert r.status_code == 200, r.text
            assert r.json()["primary"] in two and r.json()["alias"] == "cheap"
            assert {e["model_id"] for e in r.json()["estimates"]} == set(two)

        # dry run previews, changes nothing
        r = await h.client.patch(f"/admin/policies/{pol['id']}?dry_run=true", headers=bearer(admin),
                                 json={"mode": "acc"})
        assert r.status_code == 200 and r.json()["diff"] == {"mode": {"from": "efficient", "to": "acc"}}
        assert (await h.client.get(f"/admin/policies/{pol['id']}", headers=bearer(admin))).json()["mode"] == "efficient"
        # the real change is applied immediately (cache invalidated) and audited
        r = await h.client.patch(f"/admin/policies/{pol['id']}", headers=bearer(admin), json={"mode": "acc"})
        assert r.status_code == 200 and r.json()["policy"]["mode"] == "acc"
        r = await h.client.post("/v1/route", headers=bearer(key), json=chat("cheap"))
        assert r.json()["strategy"] == "learned:acc"
        audit = (await h.client.get("/admin/audit", headers=bearer(admin))).json()["data"]
        upd = next(a for a in audit if a["action"] == "policy.update")
        assert upd["details"] == {"mode": {"from": "efficient", "to": "acc"}}

        # alias is per project: the legacy default project does not see it
        r = await h.client.post("/v1/route", headers=AUTH, json=chat("cheap"))
        assert r.status_code == 404 or r.status_code == 400

        r = await h.client.delete(f"/admin/policies/{pol['id']}", headers=bearer(admin))
        assert r.status_code == 200
        r = await h.client.post("/v1/route", headers=bearer(key), json=chat("cheap"))
        assert r.status_code in (400, 404)


async def test_policy_validation(make_app, nim):
    async with make_app(learned_config()) as h:
        _, admin = await new_org(h, "Acme")
        pid, _, _ = await new_project_key(h, admin)
        bad = [
            {"alias": "routy-x"}, {"alias": "fast"}, {"alias": "nvidia/nemotron-3-ultra"}, {"alias": "Has Space"},
            {"alias": "p", "candidates": ["openai/gpt-4.1-mini"]},     # not profiled by the router
            {"alias": "p", "fallback": "escalate"},                     # no escalation model
            {"alias": "p", "escalation_model": "nope/x"},
            {"alias": "p", "mode": "fastest"},
            {"alias": "p", "accuracy_threshold": 1.5},
        ]
        for b in bad:
            r = await h.client.post("/admin/policies", headers=bearer(admin), json={"project_id": pid, **b})
            assert r.status_code in (400, 422), (b, r.text)
        ok = {"project_id": pid, "alias": "p", "fallback": "escalate", "escalation_model": "openai/gpt-4.1-mini"}
        assert (await h.client.post("/admin/policies", headers=bearer(admin), json=ok)).status_code == 201
        assert (await h.client.post("/admin/policies", headers=bearer(admin), json=ok)).status_code == 409
        r = await h.client.post("/admin/policies", headers=bearer(admin), json={**ok, "project_id": "prj_nope"})
        assert r.status_code == 404


async def test_policies_are_tenant_isolated(make_app, nim):
    async with make_app(learned_config()) as h:
        _, a_admin = await new_org(h, "A")
        _, b_admin = await new_org(h, "B")
        pid, _, _ = await new_project_key(h, a_admin)
        _, _, b_key = await new_project_key(h, b_admin)
        pol = (await h.client.post("/admin/policies", headers=bearer(a_admin),
                                   json={"project_id": pid, "alias": "mine"})).json()
        for method, url in [("GET", f"/admin/policies/{pol['id']}"), ("PATCH", f"/admin/policies/{pol['id']}"),
                            ("DELETE", f"/admin/policies/{pol['id']}")]:
            r = await h.client.request(method, url, headers=bearer(b_admin), json={"mode": "acc"} if method == "PATCH" else None)
            assert r.status_code == 404, (method, r.text)
        assert (await h.client.get("/admin/policies", headers=bearer(b_admin))).json()["data"] == []
        # org B cannot create a policy in org A's project, nor use org A's alias
        r = await h.client.post("/admin/policies", headers=bearer(b_admin), json={"project_id": pid, "alias": "x"})
        assert r.status_code == 404
        r = await h.client.post("/v1/route", headers=bearer(b_key), json=chat("mine"))
        assert r.status_code in (400, 404)


async def test_hard_cost_limit_without_candidates_is_400(make_app, nim):
    async with make_app(learned_config()) as h:
        _, admin = await new_org(h, "Acme")
        pid, _, key = await new_project_key(h, admin)
        await h.client.post("/admin/policies", headers=bearer(admin),
                            json={"project_id": pid, "alias": "tiny", "max_cost_usd": 1e-12})
        r = await h.client.post("/v1/chat/completions", headers=bearer(key), json=chat("tiny"))
        assert r.status_code == 400 and r.json()["error"]["code"] == "no_routable_candidate"
        assert nim.count("integrate.api.nvidia.com") == 0


async def test_project_default_policy_and_route_only_scope(make_app, nim):
    async with make_app(learned_config()) as h:
        _, admin = await new_org(h, "Acme")
        pid, _, _ = await new_project_key(h, admin)
        r = await h.client.patch(f"/admin/projects/{pid}", headers=bearer(admin), json={"default_policy": "acc"})
        assert r.status_code == 200
        r = await h.client.post("/admin/keys", headers=bearer(admin),
                                json={"name": "router", "project_id": pid, "scopes": ["route_only"]})
        rk = r.json()["key"]
        r = await h.client.post("/v1/route", headers=bearer(rk), json=chat("routy/auto"))
        assert r.status_code == 200 and r.json()["strategy"] == "learned:acc"
        r = await h.client.post("/v1/chat/completions", headers=bearer(rk), json=chat("routy/auto"))
        assert r.status_code == 403
        assert (await h.client.post("/v1/route", headers=ADMIN, json=chat("routy/auto"))).status_code == 401


# ------------------------------------------------------------------ explorer, feedback, shadow mode
async def test_request_explorer_and_feedback(make_app, nim):
    async with make_app(learned_config()) as h:
        _, a_admin = await new_org(h, "A")
        pid, _, key = await new_project_key(h, a_admin)
        await h.client.patch(f"/admin/projects/{pid}", headers=bearer(a_admin), json={"log_bodies": True})
        _, b_admin = await new_org(h, "B")
        _, _, b_key = await new_project_key(h, b_admin)
        r = await h.client.post("/v1/chat/completions", headers=bearer(key), json=chat("routy/efficient"))
        rid = r.headers["x-routy-request-id"]
        await h.flush()

        r = await h.client.get(f"/v1/requests/{rid}", headers=bearer(key))
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["request_id"] == rid and body["routing"]["candidates"] and "bodies" not in body
        r = await h.client.get(f"/v1/requests/{rid}", headers=bearer(a_admin))
        assert r.json()["bodies"]["request"]["messages"][0]["content"] == PROMPT
        for other in (b_key, b_admin):
            assert (await h.client.get(f"/v1/requests/{rid}", headers=bearer(other))).status_code == 404
        assert (await h.client.get(f"/v1/requests/{rid}", headers=AUTH)).status_code == 404  # default project

        assert (await h.client.post("/v1/feedback", headers=bearer(key),
                                    json={"request_id": rid})).status_code == 400
        r = await h.client.post("/v1/feedback", headers=bearer(key), json={"request_id": rid, "thumbs": "down"})
        assert r.status_code == 201, r.text
        r = await h.client.post("/v1/feedback", headers=bearer(key),
                                json={"request_id": rid, "score": 0.9, "label": "good"})
        assert r.status_code == 201 and r.json()["score"] == 0.9
        fb = (await h.client.get(f"/v1/requests/{rid}", headers=bearer(key))).json()["feedback"]
        assert len(fb) == 1 and fb[0]["score"] == 0.9 and fb[0]["thumbs"] is None   # replaced, not duplicated
        r = await h.client.post("/v1/feedback", headers=bearer(b_key), json={"request_id": rid, "thumbs": "up"})
        assert r.status_code == 404


async def test_bodies_not_stored_by_default(make_app, nim):
    async with make_app(learned_config()) as h:
        r = await h.client.post("/v1/chat/completions", headers=AUTH, json=chat("routy/acc"))
        rid = r.headers["x-routy-request-id"]
        await h.flush()
        body = (await h.client.get(f"/v1/requests/{rid}", headers=ADMIN)).json()
        assert body["bodies"] is None and "opt-in" in body["bodies_note"]


async def test_shadow_mode_records_predictions_without_calling_shadow_model(make_app, nim):
    async with make_app(learned_config()) as h:
        _, admin = await new_org(h, "Acme")
        pid, _, key = await new_project_key(h, admin)
        r = await h.client.patch(f"/admin/projects/{pid}", headers=bearer(admin), json={"shadow_mode": True})
        assert r.status_code == 200
        for _ in range(3):
            r = await h.client.post("/v1/chat/completions", headers=bearer(key), json=chat("nvidia/nemotron-3-ultra"))
            assert r.status_code == 200 and r.headers["x-routy-model"] == "nvidia/nemotron-3-ultra"
        # only the pinned model was ever called
        assert {b["model"] for b in nim.bodies("integrate.api.nvidia.com")} == {"nemotron-3-ultra"}
        import asyncio
        await asyncio.gather(*list(h.gateway._tasks))
        await h.flush()
        rep = (await h.client.get("/admin/shadow/report", headers=bearer(admin))).json()
        assert rep["requests"] == 3 and rep["actual_model_scored"] == 3
        assert rep["predicted"]["requests_compared"] == 3 and "not realised" in rep["predicted"]["note"]
        assert rep["pairs"][0]["actual_model"] == "nvidia/nemotron-3-ultra"
        assert rep["router_versions"] == ["v0.1"]
        assert rep["measured"]["requests"] == 3
        # other organizations see nothing
        _, other = await new_org(h, "Other")
        assert (await h.client.get("/admin/shadow/report", headers=bearer(other))).json()["requests"] == 0


async def test_shadow_mode_off_by_default(make_app, nim):
    async with make_app(learned_config()) as h:
        await h.client.post("/v1/chat/completions", headers=AUTH, json=chat("nvidia/nemotron-3-ultra"))
        assert not h.gateway._tasks
        rep = (await h.client.get("/admin/shadow/report", headers=ADMIN)).json()
        assert rep["requests"] == 0


async def test_budget_downgrade_stays_within_policy(make_app, nim):
    async with make_app(learned_config()) as h:
        _, admin = await new_org(h, "Acme")
        pid, _, _ = await new_project_key(h, admin)
        two = ["gemini/gemini-3.1-flash-lite", "gemini/gemini-3.5-flash-lite"]   # the two priciest test models
        await h.client.post("/admin/policies", headers=bearer(admin),
                            json={"project_id": pid, "alias": "pricey", "mode": "acc", "candidates": two})
        # upper bounds with the 4096-token output cap: 3.1 ~ $0.0066, 3.5 ~ $0.0082, cheapest overall ~ $0.0016
        for budget, expect in [(0.0075, 200), (0.003, 402)]:
            r = await h.client.post("/admin/keys", headers=bearer(admin),
                                    json={"name": f"b{budget}", "project_id": pid, "monthly_budget_usd": budget,
                                          "budget_action": "downgrade"})
            key = r.json()["key"]
            r = await h.client.post("/v1/chat/completions", headers=bearer(key), json=chat("pricey"))
            assert r.status_code == expect, (budget, r.text)
            if expect == 200:
                assert r.headers["x-routy-model"] in two


async def test_policy_patch_rejects_null_required_fields(make_app, nim):
    async with make_app(learned_config()) as h:
        _, admin = await new_org(h, "Acme")
        pid, _, _ = await new_project_key(h, admin)
        pol = (await h.client.post("/admin/policies", headers=bearer(admin),
                                   json={"project_id": pid, "alias": "p"})).json()
        for f in ("mode", "fallback", "alias"):
            r = await h.client.patch(f"/admin/policies/{pol['id']}", headers=bearer(admin), json={f: None})
            assert r.status_code == 400, (f, r.text)
