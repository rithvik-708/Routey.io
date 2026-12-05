"""Static router, retry policy/budget and the executor (with fake providers)."""

from __future__ import annotations

from collections.abc import AsyncIterator

import httpx
import pytest

from routy.core.exceptions import ErrorKind, GatewayError, ModelNotFoundError, ProviderError
from routy.core.request_validator import ChatCompletionRequest, RequestFeatures, RoutyOptions
from routy.providers.base import (
    BaseLLMProvider,
    ProviderHealth,
    ProviderRequest,
    ProviderResponse,
    StreamEvent,
    Usage,
)
from routy.providers.registry import ProviderRegistry, register_provider_type
from routy.registry.models import ModelRegistry
from routy.registry.schemas import AliasConfig, FallbackPolicy, ModelConfig, ProviderConfig
from routy.resilience.fallback import ExecutionTrace, Executor
from routy.resilience.retry import RetryBudget, RetryPolicy
from routy.resilience.timeout import Deadline
from routy.routing.base import RoutingContext
from routy.routing.static_router import StaticRouter


def req(model="a/one", **kw) -> ChatCompletionRequest:
    return ChatCompletionRequest(model=model, messages=[{"role": "user", "content": "x"}], **kw)


def ctx(r: ChatCompletionRequest) -> RoutingContext:
    return RoutingContext("rid", r.model, r, RequestFeatures.from_request(r), options=r.routy)


def m(mid, fallbacks=(), provider="fake", **caps):
    return ModelConfig(id=mid, provider=provider, provider_model_id=mid, fallbacks=list(fallbacks),
                       capabilities={"chat": True, "streaming": True, **caps})


def registry(*models, unavailable=(), aliases=None, policy=None):
    reg = ModelRegistry(aliases=aliases or {}, fallback_policy=policy or FallbackPolicy(),
                        provider_available=lambda p: p not in unavailable)
    for x in models:
        reg.register(x)
    return reg


# ------------------------------------------------------------------------- router
async def test_router_explicit_model_and_reason():
    reg = registry(m("a/two"), m("a/one", fallbacks=["a/two"]))
    d = await StaticRouter(reg).select_model(ctx(req()))
    assert d.primary.id == "a/one" and [f.id for f in d.fallbacks] == ["a/two"]
    assert d.strategy == "static" and "explicitly requested" in d.reason and d.estimates == []


async def test_router_errors():
    reg = registry(m("a/one"), m("b/x", provider="down"), unavailable={"down"})
    with pytest.raises(ModelNotFoundError):
        await StaticRouter(reg).select_model(ctx(req("zz/none")))
    with pytest.raises(ModelNotFoundError, match="not currently available"):
        await StaticRouter(reg).select_model(ctx(req("b/x")))
    reg.set_enabled("a/one", False)
    with pytest.raises(ModelNotFoundError):
        await StaticRouter(reg).select_model(ctx(req()))


async def test_router_capability_gaps():
    reg = registry(m("a/one"))
    tools = [{"type": "function", "function": {"name": "f"}}]
    with pytest.raises(GatewayError, match="tools"):
        await StaticRouter(reg).select_model(ctx(req(tools=tools)))
    img = ChatCompletionRequest(model="a/one", messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}]}])
    with pytest.raises(GatewayError, match="image"):
        await StaticRouter(reg).select_model(ctx(img))


async def test_router_fallback_filtering_dedupe_and_cap():
    reg = registry(m("a/f1"), m("a/f2", streaming=False), m("b/f3", provider="down"), m("a/f4"), m("a/f5"),
                   unavailable={"down"}, policy=FallbackPolicy(max_fallbacks=2))
    reg.register(m("a/one", fallbacks=["a/f1", "a/f1", "a/f2", "b/f3", "a/f4", "a/f5"]))
    d = await StaticRouter(reg).select_model(ctx(req(stream=True)))
    assert [f.id for f in d.fallbacks] == ["a/f1", "a/f4"]
    reasons = {s.model_id: s.reason for s in d.skipped}
    assert reasons == {"a/f2": "does not support streaming", "b/f3": "unavailable", "a/f5": "max_fallbacks reached"}


async def test_router_request_override_alias_and_disable():
    reg = registry(m("a/one"), m("a/two"), aliases={"fast": AliasConfig(model="a/one", fallbacks=["a/two"])})
    d = await StaticRouter(reg).select_model(ctx(req("fast")))
    assert d.alias == "fast" and d.primary.id == "a/one" and [f.id for f in d.fallbacks] == ["a/two"]
    d = await StaticRouter(reg).select_model(ctx(req(routy=RoutyOptions(fallback_models=["a/one", "nope/x"]))))
    assert d.fallbacks == [] and d.skipped[0].model_id == "nope/x", "primary is never its own fallback"
    d = await StaticRouter(reg).select_model(ctx(req("fast", routy=RoutyOptions(fallback=False))))
    assert d.candidates == [d.primary]
    reg2 = registry(m("a/one"), policy=FallbackPolicy(allow_request_override=False))
    with pytest.raises(GatewayError, match="disabled"):
        await StaticRouter(reg2).select_model(ctx(req(routy=RoutyOptions(fallback_models=["a/one"]))))


# ---------------------------------------------------------------- retry & budget
def test_backoff_full_jitter_bounds():
    p = RetryPolicy(base_delay=0.5, max_delay=3)
    assert p.backoff(0, rng=lambda: 1.0) == 0.5
    assert p.backoff(2, rng=lambda: 1.0) == 2.0
    assert p.backoff(10, rng=lambda: 1.0) == 3.0
    assert p.backoff(3, rng=lambda: 0.0) == 0.0


def test_retry_decisions():
    p = RetryPolicy(max_retries=2, max_retry_after=10)
    err = ProviderError(ErrorKind.UPSTREAM_SERVER)
    assert p.delay_for(err, 0, rng=lambda: 1.0) == 0.25
    assert p.delay_for(err, 2) is None, "retry limit reached"
    assert p.delay_for(ProviderError(ErrorKind.AUTHENTICATION), 0) is None
    assert p.delay_for(ProviderError(ErrorKind.INVALID_REQUEST), 0) is None
    assert p.delay_for(ProviderError(ErrorKind.RATE_LIMIT, retry_after=3), 0) == 3
    assert p.delay_for(ProviderError(ErrorKind.RATE_LIMIT, retry_after=30), 0) is None


def test_retry_budget_limits_storms():
    now = [0.0]
    b = RetryBudget(ratio=0.1, min_retries=2, window_s=10, clock=lambda: now[0])
    for _ in range(10):
        b.record_request()
    assert [b.try_acquire() for _ in range(4)] == [True, True, True, False]  # 2 + 0.1*10 = 3
    now[0] = 20.0
    assert b.try_acquire(), "window slides"


def test_deadline():
    t = [0.0]
    d = Deadline(5, clock=lambda: t[0])
    assert d.attempt_timeout(30) == 5
    t[0] = 4.0
    assert d.attempt_timeout(30) == 1 and not d.expired
    t[0] = 6.0
    assert d.expired and d.remaining() == 0


# ---------------------------------------------------------------------- executor
class FakeProvider(BaseLLMProvider):
    provider_type = "fake"
    default_base_url = "https://fake.example.com"
    script: dict[str, list] = {}

    async def generate(self, request: ProviderRequest) -> ProviderResponse:
        step = self.script[request.model.id].pop(0)
        if isinstance(step, Exception):
            raise step
        return ProviderResponse(body={"choices": [{"index": 0, "message": {"role": "assistant", "content": step}}]},
                                usage=Usage())

    async def generate_stream(self, request: ProviderRequest) -> AsyncIterator[StreamEvent]:
        step = self.script[request.model.id].pop(0)
        if isinstance(step, Exception):
            raise step
        yield StreamEvent(chunk={"choices": [{"index": 0, "delta": {"content": step}}]})

    async def health_check(self) -> ProviderHealth:
        return ProviderHealth("fake", True)

    @property
    def requires_api_key(self) -> bool:
        return False


register_provider_type("fake", FakeProvider)


async def run(script, models, request=None, *, policy=None, budget=None, stream=False, deadline=30.0):
    FakeProvider.script = script
    async with httpx.AsyncClient() as c:
        providers = ProviderRegistry(c)
        providers.add(ProviderConfig.model_construct(id="fake", type="fake", base_url=None, api_key_env=None,
                                                     enabled=True, timeout=None, allow_private_network=False,
                                                     stream_usage=True, unsupported_params="reject", options={},
                                                     source="config"))
        reg = registry(*models)
        sleeps: list[float] = []

        async def sleep(s):
            sleeps.append(s)

        ex = Executor(providers, policy or RetryPolicy(), budget or RetryBudget(), default_timeout=5, sleep=sleep,
                      rng=lambda: 0.5)
        r = request or req()
        d = await StaticRouter(reg).select_model(ctx(r))
        trace = ExecutionTrace()
        fn = ex.execute_stream if stream else ex.execute
        try:
            result = await fn(r, d, "rid", Deadline(deadline), trace)
        except Exception as e:  # noqa: BLE001
            return e, trace, sleeps
        return result, trace, sleeps


async def test_executor_retries_then_succeeds():
    err = ProviderError(ErrorKind.UPSTREAM_SERVER)
    res, trace, sleeps = await run({"a/one": [err, err, "ok"]}, [m("a/one")])
    assert res.body["choices"][0]["message"]["content"] == "ok"
    assert trace.retry_count == 2 and not trace.fallback_used and sleeps == [0.125, 0.25]


async def test_executor_non_retryable_stops_immediately():
    res, trace, _ = await run({"a/one": [ProviderError(ErrorKind.AUTHENTICATION)], "a/two": ["x"]},
                              [m("a/two"), m("a/one", fallbacks=["a/two"])])
    assert isinstance(res, ProviderError) and res.kind == ErrorKind.AUTHENTICATION
    assert len(trace.attempts) == 1


async def test_executor_total_attempt_cap():
    err = ProviderError(ErrorKind.NETWORK)
    res, trace, _ = await run({"a/one": [err] * 5, "a/two": [err] * 5}, [m("a/two"), m("a/one", fallbacks=["a/two"])],
                              policy=RetryPolicy(max_retries=4, max_total_attempts=3))
    assert isinstance(res, ProviderError) and len(trace.attempts) == 3


async def test_executor_budget_exhaustion_moves_to_fallback():
    err = ProviderError(ErrorKind.UPSTREAM_SERVER)
    res, trace, sleeps = await run({"a/one": [err, err], "a/two": ["fb"]}, [m("a/two"), m("a/one", fallbacks=["a/two"])],
                                   budget=RetryBudget(ratio=0, min_retries=0))
    assert res.body["choices"][0]["message"]["content"] == "fb" and sleeps == []
    assert trace.fallback_used and trace.model.id == "a/two"


async def test_executor_stream_commits_after_first_event():
    err = ProviderError(ErrorKind.TIMEOUT)
    res, trace, _ = await run({"a/one": [err, err, err], "a/two": ["streamed"]},
                              [m("a/two"), m("a/one", fallbacks=["a/two"])], req(stream=True), stream=True)
    assert res.first.chunk["choices"][0]["delta"]["content"] == "streamed"
    assert trace.fallback_used
    await res.aclose()


async def test_executor_deadline_already_expired():
    res, trace, _ = await run({"a/one": ["never"]}, [m("a/one")], deadline=0.0)
    assert isinstance(res, ProviderError) and res.kind == ErrorKind.TIMEOUT and trace.attempts == []
