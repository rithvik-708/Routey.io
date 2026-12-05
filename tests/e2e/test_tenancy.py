"""Multi-tenancy end to end: organizations, projects, keys, scopes, isolation and audit."""

from __future__ import annotations

import httpx
import pytest

from tests.conftest import ADMIN, AUTH, openai_completion

MSG = {"model": "openai/gpt-4.1-mini", "messages": [{"role": "user", "content": "hi"}]}


def bearer(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


async def new_org(h, name: str, **kw) -> tuple[str, str]:
    kw.setdefault("allow_platform_keys", True)
    r = await h.client.post("/platform/orgs", headers=ADMIN, json={"name": name, **kw})
    assert r.status_code == 201, r.text
    body = r.json()
    return body["id"], body["admin_key"]["key"]


async def new_project_key(h, admin_key: str, slug: str = "app", **key_kw) -> tuple[str, str, str]:
    r = await h.client.post("/admin/projects", headers=bearer(admin_key), json={"name": slug.title(), "slug": slug})
    assert r.status_code == 201, r.text
    pid = r.json()["id"]
    r = await h.client.post("/admin/keys", headers=bearer(admin_key),
                            json={"name": "svc", "project_id": pid, **key_kw})
    assert r.status_code == 201, r.text
    return pid, r.json()["id"], r.json()["key"]


@pytest.fixture
def ok_upstream(upstream):
    upstream.on("api.openai.com", lambda r: httpx.Response(200, json=openai_completion()))
    return upstream


async def test_org_lifecycle_and_project_key_inference(make_app, ok_upstream):
    async with make_app() as h:
        org_id, admin_key = await new_org(h, "Acme Corp", allow_platform_keys=True)
        assert admin_key.startswith("rty-live-")
        pid, kid, key = await new_project_key(h, admin_key)
        r = await h.client.post("/v1/chat/completions", headers=bearer(key), json=MSG)
        assert r.status_code == 200, r.text
        await h.flush()
        rec = (await h.recent(1))[0]
        assert (rec["organization_id"], rec["project_id"], rec["api_key_id"]) == (org_id, pid, kid)
        # key metadata never exposes the plaintext or the digest
        listed = (await h.client.get("/admin/keys", headers=bearer(admin_key))).json()["data"]
        assert {k["id"] for k in listed} >= {kid}
        assert key not in str(listed) and "hashed_key" not in str(listed)
        for t in list(h.gateway.auth._touch_tasks):
            await t
        got = (await h.client.get(f"/admin/keys/{kid}", headers=bearer(admin_key))).json()
        assert got["active"] and got["last_used_at"] is not None


async def test_legacy_env_key_maps_to_default_org(make_app, ok_upstream):
    async with make_app() as h:
        assert (await h.client.post("/v1/chat/completions", headers=AUTH, json=MSG)).status_code == 200
        await h.flush()
        rec = (await h.recent(1))[0]
        assert (rec["organization_id"], rec["project_id"]) == ("org_default", "prj_default")


async def test_scope_enforcement(make_app, ok_upstream):
    async with make_app() as h:
        _, admin_key = await new_org(h, "Scopes")
        pid, _, infer_key = await new_project_key(h, admin_key)
        r = await h.client.post("/admin/keys", headers=bearer(admin_key),
                                json={"name": "router", "project_id": pid, "scopes": ["route_only"]})
        route_key = r.json()["key"]
        # org admin key cannot run inference
        r = await h.client.post("/v1/chat/completions", headers=bearer(admin_key), json=MSG)
        assert r.status_code == 403 and r.json()["error"]["code"] == "insufficient_scope"
        # route_only key cannot run inference
        assert (await h.client.post("/v1/chat/completions", headers=bearer(route_key), json=MSG)).status_code == 403
        # inference key cannot administer
        assert (await h.client.get("/admin/keys", headers=bearer(infer_key))).status_code == 403
        # org admin cannot touch the platform or the global registry
        assert (await h.client.get("/platform/orgs", headers=bearer(admin_key))).status_code == 403
        r = await h.client.post("/admin/models", headers=bearer(admin_key),
                                json={"id": "x/y", "provider": "openai", "provider_model_id": "y"})
        assert r.status_code == 403 and r.json()["error"]["code"] == "platform_admin_required"
        # platform admin key is not an inference key (Phase 1 behaviour)
        assert (await h.client.post("/v1/chat/completions", headers=ADMIN, json=MSG)).status_code == 401
        # inference/route_only keys must belong to a project
        r = await h.client.post("/admin/keys", headers=bearer(admin_key), json={"name": "x", "scopes": ["inference"]})
        assert r.status_code == 400 and r.json()["error"]["param"] == "project_id"


async def test_revocation_rotation_and_expiry(make_app, ok_upstream):
    async with make_app() as h:
        _, admin_key = await new_org(h, "Rotate")
        pid, kid, key = await new_project_key(h, admin_key)
        assert (await h.client.post("/v1/chat/completions", headers=bearer(key), json=MSG)).status_code == 200
        r = await h.client.post(f"/admin/keys/{kid}/rotate", headers=bearer(admin_key))
        assert r.status_code == 201 and r.json()["replaces"] == kid
        new_key = r.json()["key"]
        # old key stops working immediately (cache evicted), new key works
        assert (await h.client.post("/v1/chat/completions", headers=bearer(key), json=MSG)).status_code == 401
        assert (await h.client.post("/v1/chat/completions", headers=bearer(new_key), json=MSG)).status_code == 200
        r = await h.client.delete(f"/admin/keys/{r.json()['id']}", headers=bearer(admin_key))
        assert r.status_code == 200 and r.json()["active"] is False
        assert (await h.client.post("/v1/chat/completions", headers=bearer(new_key), json=MSG)).status_code == 401
        r = await h.client.post("/admin/keys", headers=bearer(admin_key),
                                json={"name": "old", "project_id": pid, "expires_at": "2020-01-01T00:00:00Z"})
        assert r.status_code == 400


async def test_suspended_org_keys_stop_working(make_app, ok_upstream):
    async with make_app() as h:
        org_id, admin_key = await new_org(h, "Suspend")
        _, _, key = await new_project_key(h, admin_key)
        assert (await h.client.post("/v1/chat/completions", headers=bearer(key), json=MSG)).status_code == 200
        r = await h.client.patch(f"/platform/orgs/{org_id}", headers=ADMIN, json={"status": "suspended"})
        assert r.status_code == 200
        assert (await h.client.post("/v1/chat/completions", headers=bearer(key), json=MSG)).status_code == 401
        assert (await h.client.get("/admin/keys", headers=bearer(admin_key))).status_code == 401


async def test_per_key_rpm_limit(make_app, ok_upstream):
    async with make_app() as h:
        _, admin_key = await new_org(h, "Limits")
        _, _, key = await new_project_key(h, admin_key, rpm=2)
        codes = [(await h.client.post("/v1/chat/completions", headers=bearer(key), json=MSG)).status_code
                 for _ in range(3)]
        assert codes == [200, 200, 429]


async def test_cross_tenant_isolation_matrix(make_app, ok_upstream):
    """Org B's admin key must see none of org A's resources: every id lookup is a 404."""
    async with make_app() as h:
        org_a, admin_a = await new_org(h, "Tenant A")
        org_b, admin_b = await new_org(h, "Tenant B")
        pid_a, kid_a, key_a = await new_project_key(h, admin_a)
        await h.client.post("/v1/chat/completions", headers=bearer(key_a), json=MSG)
        await h.flush()
        B = bearer(admin_b)
        for method, path, body in [
            ("GET", f"/admin/projects/{pid_a}", None),
            ("PATCH", f"/admin/projects/{pid_a}", {"name": "pwned"}),
            ("GET", f"/admin/keys/{kid_a}", None),
            ("PATCH", f"/admin/keys/{kid_a}", {"rpm": 1}),
            ("DELETE", f"/admin/keys/{kid_a}", None),
            ("POST", f"/admin/keys/{kid_a}/rotate", None),
        ]:
            r = await h.client.request(method, path, headers=B, json=body)
            assert r.status_code == 404, (method, path, r.status_code)
        # B cannot mint a key in A's project
        r = await h.client.post("/admin/keys", headers=B, json={"name": "x", "project_id": pid_a})
        assert r.status_code == 404
        # B cannot select A through the organization header
        r = await h.client.get("/admin/projects", headers={**B, "X-Routy-Organization": org_a})
        assert r.status_code == 404
        # lists and telemetry contain nothing of A
        for path in ("/admin/projects", "/admin/keys", "/admin/audit", "/admin/telemetry/requests"):
            data = (await h.client.get(path, headers=B)).json()["data"]
            assert org_a not in str(data) and pid_a not in str(data) and kid_a not in str(data), path
        summary = (await h.client.get("/admin/telemetry/summary", headers=B)).json()
        assert summary["requests"]["total"] == 0
        # A's key still works and A sees its own request
        assert (await h.client.post("/v1/chat/completions", headers=bearer(key_a), json=MSG)).status_code == 200
        await h.flush()
        mine = (await h.client.get("/admin/telemetry/requests", headers=bearer(admin_a))).json()["data"]
        assert len(mine) == 2 and all(r["organization_id"] == org_a for r in mine)
        # the platform admin sees everything without a header, one org with it
        everything = (await h.client.get("/admin/telemetry/requests", headers=ADMIN)).json()["data"]
        assert len(everything) == 2
        only_b = (await h.client.get("/admin/telemetry/requests",
                                     headers={**ADMIN, "X-Routy-Organization": org_b})).json()["data"]
        assert only_b == []


async def test_audit_log_records_actions_without_secrets(make_app, ok_upstream):
    async with make_app() as h:
        org_id, admin_key = await new_org(h, "Audited")
        _, kid, key = await new_project_key(h, admin_key)
        await h.client.delete(f"/admin/keys/{kid}", headers=bearer(admin_key))
        audit = (await h.client.get("/admin/audit", headers=bearer(admin_key))).json()["data"]
        actions = [a["action"] for a in audit]
        for expected in ("organization.create", "api_key.create", "project.create", "api_key.revoke"):
            assert expected in actions
        assert key not in str(audit) and admin_key not in str(audit)


async def test_platform_admin_acts_on_org_via_header(make_app, ok_upstream):
    async with make_app() as h:
        org_id, _ = await new_org(h, "Managed")
        r = await h.client.post("/admin/projects", headers={**ADMIN, "X-Routy-Organization": org_id},
                                json={"name": "Ops"})
        assert r.status_code == 201 and r.json()["organization_id"] == org_id
        r = await h.client.get("/admin/projects", headers=ADMIN)  # no header: default organization
        assert [p["id"] for p in r.json()["data"]] == ["prj_default"]
        r = await h.client.get("/admin/projects", headers={**ADMIN, "X-Routy-Organization": "org_missing"})
        assert r.status_code == 404


async def test_slug_conflicts_and_validation(make_app):
    async with make_app() as h:
        await new_org(h, "Dup", slug="dup")
        r = await h.client.post("/platform/orgs", headers=ADMIN, json={"name": "Dup 2", "slug": "dup"})
        assert r.status_code == 409
        r = await h.client.post("/platform/orgs", headers=ADMIN, json={"name": "Bad", "slug": "Bad Slug!"})
        assert r.status_code == 400
        r = await h.client.post("/admin/projects", headers=ADMIN, json={"name": "P", "baseline_model": "nope/x"})
        assert r.status_code == 400 and r.json()["error"]["param"] == "baseline_model"
