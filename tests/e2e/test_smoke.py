import httpx

from tests.conftest import ADMIN, AUTH, openai_completion


async def test_vertical_slice(make_app, upstream):
    upstream.on("api.openai.com", lambda r: httpx.Response(200, json=openai_completion("hi there")))
    async with make_app() as h:
        r = await h.client.post("/v1/chat/completions", headers=AUTH,
                                json={"model": "openai/gpt-4.1-mini", "messages": [{"role": "user", "content": "hi"}]})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["choices"][0]["message"]["content"] == "hi there"
        assert body["model"] == "openai/gpt-4.1-mini"
        await h.flush()
        s = await h.client.get("/admin/telemetry/summary", headers=ADMIN)
        assert s.json()["requests"]["total"] == 1
