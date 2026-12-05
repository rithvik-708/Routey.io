"""Shared fixtures. No real API keys or network access are needed: every upstream provider is
served by ``MockUpstream`` through ``httpx.MockTransport``."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from routy.config.settings import Settings
from routy.main import create_app
from routy.registry.schemas import RoutyConfig

INFER_KEY = "test-inference-key-0123456789"
ADMIN_KEY = "test-admin-key-0123456789abc"
AUTH = {"Authorization": f"Bearer {INFER_KEY}"}
ADMIN = {"Authorization": f"Bearer {ADMIN_KEY}"}

PROVIDER_ENV = {
    "OPENAI_API_KEY": "sk-test-openai-000000000000",
    "NVIDIA_NIM_API_KEY": "nvapi-test-000000000000",
    "GEMINI_API_KEY": "AIzaTEST00000000000000000000",
    "ANTHROPIC_API_KEY": "sk-ant-test-0000000000000",
    "GROQ_API_KEY": "gsk_test000000000000",
    "CUSTOM_LLM_KEY": "custom-test-key",
}

Handler = Callable[[httpx.Request], httpx.Response]


class MockUpstream:
    """Routes requests by host to per-test handlers and records every request."""

    def __init__(self) -> None:
        self.handlers: dict[str, Handler] = {}
        self.requests: list[httpx.Request] = []

    def on(self, host: str, handler: Handler) -> None:
        self.handlers[host] = handler

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        handler = self.handlers.get(request.url.host)
        if handler is None:
            return httpx.Response(599, json={"error": {"message": f"no mock for {request.url.host}"}})
        return handler(request)

    def bodies(self, host: str | None = None) -> list[dict[str, Any]]:
        return [json.loads(r.content) for r in self.requests
                if (host is None or r.url.host == host) and r.content]

    def count(self, host: str) -> int:
        return sum(1 for r in self.requests if r.url.host == host)


# ------------------------------------------------------------------ payload helpers
def openai_completion(content: str = "Hello!", *, prompt_tokens: int | None = 10, completion_tokens: int | None = 5,
                      finish: str = "stop", model: str = "upstream-model") -> dict[str, Any]:
    body: dict[str, Any] = {
        "id": "chatcmpl-upstream", "object": "chat.completion", "created": 1700000000, "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": finish}],
    }
    if prompt_tokens is not None:
        body["usage"] = {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                         "total_tokens": prompt_tokens + (completion_tokens or 0)}
    return body


def sse_body(events: list[dict[str, Any] | str], *, named: bool = False) -> bytes:
    out = []
    for ev in events:
        if isinstance(ev, str):
            out.append(f"data: {ev}\n\n")
        elif named:
            out.append(f"event: {ev['type']}\ndata: {json.dumps(ev)}\n\n")
        else:
            out.append(f"data: {json.dumps(ev)}\n\n")
    return "".join(out).encode()


def openai_stream(pieces: list[str], *, usage: bool = True) -> bytes:
    events: list[dict[str, Any] | str] = [
        {"id": "u1", "object": "chat.completion.chunk", "created": 1, "model": "m",
         "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]}]
    for p in pieces:
        events.append({"id": "u1", "object": "chat.completion.chunk", "created": 1, "model": "m",
                       "choices": [{"index": 0, "delta": {"content": p}, "finish_reason": None}]})
    events.append({"id": "u1", "object": "chat.completion.chunk", "created": 1, "model": "m",
                   "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
    if usage:
        events.append({"id": "u1", "object": "chat.completion.chunk", "created": 1, "model": "m", "choices": [],
                       "usage": {"prompt_tokens": 7, "completion_tokens": len(pieces), "total_tokens": 7 + len(pieces)}})
    events.append("[DONE]")
    return sse_body(events)


def sse_response(body: bytes) -> httpx.Response:
    return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})


def parse_sse(text: str) -> list[Any]:
    out = []
    for block in text.split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data: "):
                data = line[6:]
                out.append(data if data == "[DONE]" else json.loads(data))
    return out


# ---------------------------------------------------------------------- configuration
def base_config() -> dict[str, Any]:
    return {
        "providers": [
            {"id": "openai", "type": "openai"},
            {"id": "nvidia_nim", "type": "nvidia_nim"},
            {"id": "gemini", "type": "gemini"},
            {"id": "anthropic", "type": "anthropic", "options": {"default_max_tokens": 1024}},
            {"id": "groq", "type": "groq"},
            {"id": "custom", "type": "openai_compatible", "base_url": "https://custom.example.com/v1",
             "api_key_env": "CUSTOM_LLM_KEY"},
        ],
        "models": [
            {"id": "openai/gpt-4.1-mini", "provider": "openai", "provider_model_id": "gpt-4.1-mini",
             "capabilities": {"tools": True, "vision": True},
             "pricing": [{"input_per_1m_tokens": 1.0, "output_per_1m_tokens": 2.0, "effective_from": "2026-01-01",
                          "source": "test"}]},
            {"id": "nvidia/llama-3.3-70b", "provider": "nvidia_nim", "provider_model_id": "meta/llama-3.3-70b-instruct",
             "fallbacks": ["openai/gpt-4.1-mini", "groq/gpt-oss-20b"]},
            {"id": "gemini/flash", "provider": "gemini", "provider_model_id": "gemini-2.5-flash",
             "capabilities": {"vision": True}},
            {"id": "anthropic/sonnet", "provider": "anthropic", "provider_model_id": "claude-sonnet-5-5",
             "capabilities": {"tools": True, "vision": True},
             "pricing": [{"input_per_1m_tokens": 2.0, "output_per_1m_tokens": 10.0, "effective_from": "2026-11-03"}]},
            {"id": "groq/gpt-oss-20b", "provider": "groq", "provider_model_id": "openai/gpt-oss-20b"},
            {"id": "custom/llm", "provider": "custom", "provider_model_id": "my-llm",
             "capabilities": {"completions": True}},
        ],
        "aliases": {"fast": {"model": "groq/gpt-oss-20b", "fallbacks": ["openai/gpt-4.1-mini"]}},
    }


@pytest.fixture
def provider_env(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    for k in ("NVIDIA_API_KEY", "NIM_API", "GOOGLE_API_KEY", "GROQ_API"):
        monkeypatch.delenv(k, raising=False)
    for k, v in PROVIDER_ENV.items():
        monkeypatch.setenv(k, v)
    return PROVIDER_ENV


@pytest.fixture(scope="session")
def _migrated_sqlite_template(tmp_path_factory):
    """Run the migrations once per session; each test gets a copy of the resulting file."""
    from routy.db.engine import upgrade_head

    path = tmp_path_factory.mktemp("template") / "template.db"
    upgrade_head(f"sqlite:///{path.as_posix()}")
    return path


@pytest.fixture
def database_url(tmp_path, _migrated_sqlite_template):
    """SQLite file per test by default. With ROUTY_TEST_PG_URL (an admin URL such as
    postgresql://routy:routy@localhost:55432/routy) every test gets its own fresh Postgres database."""
    import os
    import uuid

    admin_url = os.environ.get("ROUTY_TEST_PG_URL")
    if not admin_url:
        import shutil

        target = tmp_path / "routy.db"
        shutil.copyfile(_migrated_sqlite_template, target)
        yield f"sqlite:///{target.as_posix()}"
        return
    import psycopg

    name = f"routy_t_{uuid.uuid4().hex[:12]}"
    conninfo = admin_url.replace("postgresql+psycopg://", "postgresql://")
    with psycopg.connect(conninfo, autocommit=True) as c:
        c.execute(f'CREATE DATABASE "{name}"')
    base = conninfo.rsplit("/", 1)[0]
    yield f"{base}/{name}"
    with psycopg.connect(conninfo, autocommit=True) as c:
        c.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


@pytest.fixture
def settings(database_url) -> Settings:
    return Settings(ROUTY_ENV="test", ROUTY_API_KEY=INFER_KEY, ROUTY_ADMIN_API_KEY=ADMIN_KEY,
                    DATABASE_URL=database_url, ROUTY_DEFAULT_TIMEOUT=5,
                    ROUTY_REQUEST_DEADLINE=20, ROUTY_RATE_LIMIT_RPM=10_000, _env_file=None)  # type: ignore[call-arg]


@pytest.fixture
def upstream() -> MockUpstream:
    return MockUpstream()


async def _public_dns(host: str, port: int) -> list[str]:
    return ["93.184.216.34"]


async def _no_sleep(_s: float) -> None:
    return None


class AppHarness:
    def __init__(self, app, client: httpx.AsyncClient, upstream: MockUpstream):
        self.app = app
        self.client = client
        self.upstream = upstream
        self.gateway = app.state.gateway

    async def flush(self) -> None:
        await self.gateway.collector.flush()

    async def recent(self, n: int = 50) -> list[dict[str, Any]]:
        return await self.gateway.repo.recent(n)


@pytest.fixture
def make_app(settings, upstream, provider_env):
    """Factory: ``async with make_app(config_overrides) as h: ...``"""
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def factory(config: dict[str, Any] | None = None, settings_override: Settings | None = None, **kw):
        cfg = RoutyConfig.model_validate(config or base_config())
        http = httpx.AsyncClient(transport=httpx.MockTransport(upstream), follow_redirects=False)
        app = create_app(settings_override or settings, config=cfg, http_client=http,
                         dns_resolver=kw.pop("dns_resolver", _public_dns), sleep=kw.pop("sleep", _no_sleep), **kw)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://routy") as client:
                yield AppHarness(app, client, upstream)
        await http.aclose()

    return factory
