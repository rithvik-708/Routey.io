from __future__ import annotations

from datetime import UTC, date, datetime

import httpx
import pytest
from pydantic import ValidationError

from routy.config.loader import load_config
from routy.providers.registry import ProviderRegistry
from routy.registry.models import ModelRegistry
from routy.registry.schemas import ModelConfig, PriceVersion, ProviderConfig, RoutyConfig
from tests.conftest import base_config


def model(mid="p/m", provider="p", **kw):
    return ModelConfig(id=mid, provider=provider, provider_model_id="upstream-" + mid.split("/")[-1], **kw)


def test_shipped_config_is_valid():
    cfg = load_config("configs/routy.yaml")
    assert {p.type for p in cfg.providers} >= {"openai", "nvidia_nim", "gemini", "anthropic", "groq"}
    assert "nvidia/llama-3.3-70b" in {m.id for m in cfg.models}
    for m in cfg.models:  # every shipped price carries provenance
        for p in m.pricing:
            assert p.source and p.effective_from > date(2000, 1, 1)


def test_config_cross_reference_validation():
    bad = base_config()
    bad["models"][0]["provider"] = "nope"
    with pytest.raises(ValidationError, match="unknown provider"):
        RoutyConfig.model_validate(bad)
    bad = base_config()
    bad["models"][1]["fallbacks"] = ["missing/model"]
    with pytest.raises(ValidationError, match="not a registered model"):
        RoutyConfig.model_validate(bad)
    bad = base_config()
    bad["aliases"] = {"openai/gpt-4.1-mini": "groq/gpt-oss-20b"}
    with pytest.raises(ValidationError, match="collides"):
        RoutyConfig.model_validate(bad)
    with pytest.raises(ValidationError, match="itself"):
        model("a/b", fallbacks=["a/b"])
    with pytest.raises(ValidationError, match="base_url"):
        ProviderConfig(id="x", type="openai_compatible")
    with pytest.raises(ValidationError):
        model("bad id with spaces")


def test_register_enable_disable_and_lookup():
    reg = ModelRegistry(known_providers=lambda: {"p", "q"})
    reg.register(model("p/a"))
    reg.register(model("q/b", provider="q", fallbacks=["p/a"]))
    with pytest.raises(ValueError, match="already registered"):
        reg.register(model("p/a"))
    with pytest.raises(ValueError, match="unknown provider"):
        reg.register(model("z/c", provider="z"))
    with pytest.raises(ValueError, match="fallback"):
        reg.register(model("p/d", fallbacks=["p/missing"]))
    assert {m.id for m in reg.available()} == {"p/a", "q/b"}
    reg.set_enabled("p/a", False)
    assert not reg.is_available("p/a") and reg.is_available("q/b")
    assert [m.id for m in reg.by_provider("q")] == ["q/b"]


def test_availability_follows_provider():
    usable = {"p": True, "q": False}
    reg = ModelRegistry([model("p/a"), model("q/b", provider="q")], provider_available=usable.__getitem__)
    assert [m.id for m in reg.available()] == ["p/a"]


def test_price_versions_are_selected_by_date():
    m = model(pricing=[
        PriceVersion(input_per_1m_tokens=1, output_per_1m_tokens=2, effective_from=date(2026, 1, 1)),
        PriceVersion(input_per_1m_tokens=3, output_per_1m_tokens=4, effective_from=date(2026, 6, 1)),
    ])
    assert m.price_at(datetime(2025, 12, 31, tzinfo=UTC)) is None
    assert m.price_at(datetime(2026, 3, 1, tzinfo=UTC)).input_per_1m_tokens == 1
    assert m.price_at(datetime(2026, 7, 1, tzinfo=UTC)).input_per_1m_tokens == 3
    reg = ModelRegistry([m])
    with pytest.raises(ValueError, match="already exists"):
        reg.add_price(m.id, PriceVersion(input_per_1m_tokens=9, output_per_1m_tokens=9, effective_from=date(2026, 1, 1)))
    reg.add_price(m.id, PriceVersion(input_per_1m_tokens=5, output_per_1m_tokens=6, effective_from=date(2026, 9, 1)))
    assert reg.price_at(m.id, datetime(2026, 10, 1, tzinfo=UTC)).output_per_1m_tokens == 6


async def test_provider_registry_credentials_and_describe(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-live-should-never-appear-000")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API", raising=False)
    async with httpx.AsyncClient() as c:
        reg = ProviderRegistry(c)
        reg.add(ProviderConfig(id="openai", type="openai"))
        reg.add(ProviderConfig(id="groq", type="groq"))
        reg.add(ProviderConfig(id="local", type="openai_compatible", base_url="https://llm.example.com/v1"))
        assert reg.is_usable("openai") and not reg.is_usable("groq")
        assert reg.is_usable("local"), "custom endpoint without api_key_env needs no key"
        d = reg.describe(reg.get("openai"))
        assert d["api_key_configured"] is True and d["api_key_env"] == "OPENAI_API_KEY"
        assert "sk-live" not in str(d)
        with pytest.raises(ValueError, match="already exists"):
            reg.add(ProviderConfig(id="openai", type="openai"))


async def test_provider_env_aliases(monkeypatch):
    monkeypatch.delenv("NVIDIA_NIM_API_KEY", raising=False)
    monkeypatch.setenv("NIM_API", "nvapi-from-orco-alias")
    async with httpx.AsyncClient() as c:
        reg = ProviderRegistry(c)
        assert reg.add(ProviderConfig(id="nim", type="nvidia_nim")).api_key == "nvapi-from-orco-alias"


async def test_custom_provider_private_url_rejected_unless_trusted():
    async with httpx.AsyncClient() as c:
        reg = ProviderRegistry(c)
        with pytest.raises(ValueError, match="not allowed"):
            reg.add(ProviderConfig(id="a", type="openai_compatible", base_url="http://127.0.0.1:8000/v1"))
        reg.add(ProviderConfig(id="b", type="openai_compatible", base_url="http://127.0.0.1:8000/v1",
                               allow_private_network=True))
        with pytest.raises(ValueError, match="not allowed"):  # admin source can never opt in
            reg.add(ProviderConfig(id="c", type="openai_compatible", base_url="http://10.0.0.5/v1",
                                   allow_private_network=True, source="admin"))
