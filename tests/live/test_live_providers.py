"""Opt-in live provider checks against real APIs. They cost a few tokens each.

Run:   uv run pytest -m live tests/live -v
Keys:  read from the environment, or from ``.env`` in the project root (see .env.example).
       A provider whose key is missing is skipped, never failed.
Model: override any default with ROUTY_LIVE_MODEL_<PROVIDER>, e.g. ROUTY_LIVE_MODEL_GEMINI=gemini/gemini-2.5-flash.
"""

from __future__ import annotations

import json
import os

import httpx
import pytest

from routy.config.loader import load_config
from routy.config.settings import Settings, get_secret, load_dotenv
from routy.main import create_app

pytestmark = pytest.mark.live


@pytest.fixture(autouse=True, scope="module")
def _dotenv_keys():
    """Load .env only while these tests run, then restore os.environ so the real .env never leaks
    into the rest of the suite (it is collected even when deselected)."""
    saved = dict(os.environ)
    load_dotenv()
    yield
    os.environ.clear()
    os.environ.update(saved)

INFER, ADMIN = "live-test-inference-key-000", "live-test-admin-key-0000000"
DEFAULT_MODELS = {
    "openai": "openai/gpt-4.1-mini",
    "nvidia_nim": "nvidia/nemotron-3.5-lightning",
    "gemini": "gemini/gemini-2.5-flash",
    "anthropic": "anthropic/claude-haiku-5-5",
    "groq": "groq/gpt-oss-20b",
    "openrouter": "openrouter/gpt-oss-20b",
}
KEY_ENV = {"openai": "OPENAI_API_KEY", "nvidia_nim": "NVIDIA_NIM_API_KEY", "gemini": "GEMINI_API_KEY",
           "anthropic": "ANTHROPIC_API_KEY", "groq": "GROQ_API_KEY",
           "openrouter": "OPENROUTER_API_KEY"}


def model_for(provider: str) -> str:
    return os.environ.get(f"ROUTY_LIVE_MODEL_{provider.upper()}", DEFAULT_MODELS[provider])


@pytest.fixture
async def live_client(tmp_path):
    cfg = load_config("configs/routy.yaml")
    for m in cfg.models:  # isolate each provider: no fallback may mask a failure
        m.fallbacks.clear()
    cfg.aliases.clear()
    settings = Settings(ROUTY_ENV="test", ROUTY_API_KEY=INFER, ROUTY_ADMIN_API_KEY=ADMIN,
                        DATABASE_URL=f"sqlite:///{(tmp_path / 'live.db').as_posix()}", ROUTY_MAX_RETRIES=1,
                        _env_file=None)  # type: ignore[call-arg]
    app = create_app(settings, config=cfg)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://routy",
                                     timeout=90) as c:
            yield c, app.state.gateway


@pytest.mark.parametrize("provider", list(DEFAULT_MODELS))
async def test_live_chat_and_stream(provider, live_client):
    if not get_secret(KEY_ENV[provider]):
        pytest.skip(f"{KEY_ENV[provider]} not set")
    client, gw = live_client
    auth = {"Authorization": f"Bearer {INFER}"}
    model = model_for(provider)
    body = {"model": model, "max_tokens": 512,  # room for reasoning models to also answer
            "messages": [{"role": "user", "content": "Reply with exactly the word: pong"}]}

    r = await client.post("/v1/chat/completions", headers=auth, json=body)
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["model"] == model and r.headers["x-routy-provider"] == provider
    assert data["choices"][0]["message"]["content"] or data["choices"][0]["finish_reason"] == "length"

    chunks, text = 0, ""
    async with client.stream("POST", "/v1/chat/completions", headers=auth,
                             json={**body, "stream": True, "stream_options": {"include_usage": True}}) as s:
        assert s.status_code == 200, await s.aread()
        async for line in s.aiter_lines():
            if line.startswith("data: ") and line != "data: [DONE]":
                chunks += 1
                if '"content"' in line:
                    ev = json.loads(line[6:])
                    for ch in ev.get("choices", []):
                        text += ch.get("delta", {}).get("content") or ""
    assert chunks > 0

    await gw.collector.flush()
    recs = await gw.repo.recent(2)
    assert all(rec["status"] == "success" and rec["provider"] == provider for rec in recs)
    print(f"\n[{provider}] {model}: non-stream usage={data.get('usage')} stream_text={text!r} "
          f"latency_ms={[rec['latency_ms'] for rec in recs]} cost={[rec['estimated_cost'] for rec in recs]}")


async def test_live_provider_health(live_client):
    _, gw = live_client
    health = await gw.provider_health()
    for pid, h in health.items():
        print(f"\n[{pid}] {h}")
    assert health
