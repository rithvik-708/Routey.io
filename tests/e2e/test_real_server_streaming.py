"""Real sockets: Routy under uvicorn talking to a local mock upstream under uvicorn.

Verifies what in-process ASGI transports can hide: SSE is not buffered (the first token reaches
the client before the upstream has finished), and a client disconnect closes the upstream stream
and is recorded in telemetry as ``client_disconnected``.
"""

from __future__ import annotations

import asyncio
import json
import socket
import time
from contextlib import asynccontextmanager

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

from routy.main import create_app
from routy.registry.schemas import RoutyConfig
from tests.conftest import ADMIN, AUTH

GAP_S = 0.6  # pause between upstream chunks


def _chunk(content: str | None = None, finish: str | None = None, usage: dict | None = None) -> bytes:
    ev = {"id": "u", "object": "chat.completion.chunk", "created": 1, "model": "local",
          "choices": [] if usage else [{"index": 0, "delta": {} if content is None else {"content": content},
                                        "finish_reason": finish}]}
    if usage:
        ev["usage"] = usage
    return f"data: {json.dumps(ev)}\n\n".encode()


def mock_upstream_app(state: dict) -> FastAPI:
    app = FastAPI()

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        n = (await request.json()).get("max_tokens") or 4
        state["started"] = True

        async def gen():
            try:
                for i in range(n):
                    yield _chunk(f"t{i} ")
                    await asyncio.sleep(GAP_S)
                yield _chunk(finish="stop")
                yield _chunk(usage={"prompt_tokens": 3, "completion_tokens": n, "total_tokens": 3 + n})
                yield b"data: [DONE]\n\n"
                state["completed"] = True
            finally:
                state["closed"] = True

        return StreamingResponse(gen(), media_type="text/event-stream")

    return app


def _socket() -> socket.socket:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", 0))
    return s


@asynccontextmanager
async def serve(app):
    sock = _socket()
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", lifespan="on"))
    task = asyncio.create_task(server.serve(sockets=[sock]))
    for _ in range(200):
        if server.started:
            break
        await asyncio.sleep(0.02)
    assert server.started, "server failed to start"
    try:
        yield f"http://127.0.0.1:{sock.getsockname()[1]}"
    finally:
        server.should_exit = True
        await asyncio.wait_for(task, 10)
        sock.close()


@asynccontextmanager
async def stack(settings):
    state: dict = {}
    async with serve(mock_upstream_app(state)) as upstream_url:
        cfg = RoutyConfig.model_validate({
            "providers": [{"id": "local", "type": "openai_compatible", "base_url": f"{upstream_url}/v1",
                           "allow_private_network": True}],  # trusted file config only
            "models": [{"id": "local/model", "provider": "local", "provider_model_id": "local"}],
        })
        async with serve(create_app(settings, config=cfg)) as routy_url:
            yield routy_url, state


async def test_sse_is_not_buffered(settings):
    async with stack(settings) as (url, state), httpx.AsyncClient(base_url=url, timeout=10) as c:
        t0 = time.perf_counter()
        first_at = None
        events = []
        async with c.stream("POST", "/v1/chat/completions", headers=AUTH, json={
                "model": "local/model", "messages": [{"role": "user", "content": "hi"}], "stream": True,
                "max_tokens": 4, "stream_options": {"include_usage": True}}) as r:
            assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
            async for line in r.aiter_lines():
                if line.startswith("data: "):
                    if first_at is None:
                        first_at = time.perf_counter() - t0
                    events.append(line[6:])
        total = time.perf_counter() - t0
    assert events[-1] == "[DONE]"
    text = "".join(json.loads(e)["choices"][0]["delta"].get("content", "")
                   for e in events[:-1] if json.loads(e)["choices"])
    assert text == "t0 t1 t2 t3 "
    assert total >= 4 * GAP_S * 0.9
    assert first_at < GAP_S, f"first token took {first_at:.2f}s: response was buffered"


async def test_client_disconnect_closes_upstream_and_is_recorded(settings):
    async with stack(settings) as (url, state), httpx.AsyncClient(base_url=url, timeout=10) as c:
        async with c.stream("POST", "/v1/chat/completions", headers=AUTH, json={
                "model": "local/model", "messages": [{"role": "user", "content": "hi"}], "stream": True,
                "max_tokens": 50}) as r:
            async for line in r.aiter_lines():
                if line.startswith("data: "):
                    break  # read one event, then hang up
        for _ in range(100):
            if state.get("closed"):
                break
            await asyncio.sleep(0.05)
        assert state.get("closed") and not state.get("completed"), "upstream stream was not closed"
        rec = None
        for _ in range(100):
            data = (await c.get("/admin/telemetry/requests?limit=1", headers=ADMIN)).json()["data"]
            if data:
                rec = data[0]
                break
            await asyncio.sleep(0.05)
    assert rec is not None and rec["status"] == "client_disconnected" and rec["streaming"] is True
