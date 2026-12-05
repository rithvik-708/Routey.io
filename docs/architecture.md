# Architecture

Routy is one FastAPI process (a modular monolith). It has no microservices and needs no broker.
State lives in the database (SQLite by default, Postgres optional); everything else is in-memory
and rebuilt from the database at startup.

## Request lifecycle

```
HTTP request
  │ RequestIdMiddleware        assigns x-request-id (contextvar → every log line)
  │ BodySizeLimitMiddleware    413 if Content-Length or the bytes actually read > ROUTY_MAX_REQUEST_BYTES
  │ require_inference_key      Bearer key (SHA-256 digests, constant-time) → per-key token bucket (429 + Retry-After)
  │ pydantic validation        ChatCompletionRequest / CompletionRequest, extra="forbid" → 400 unsupported_parameter
  ▼
Gateway.infer(body, ctx)
  1. RequestFeatures.from_request   content-free features (counts, flags), stored with telemetry
  2. router.select_model(RoutingContext) → RoutingDecision
        primary, fallbacks, strategy, reason, alias, skipped[], estimates[] (empty in Phase 1)
  3. Executor.execute / execute_stream(request, decision, deadline, trace)
        for candidate in [primary, *fallbacks]:
            param check (reject → 400 on primary / skip on fallback; drop if configured)
            SSRF re-check for non-default endpoints (DNS resolved at call time)
            attempt loop: provider call (one HTTP attempt) with timeout = min(provider timeout, deadline left)
               retryable error → backoff (full jitter) or Retry-After (≤ cap), if the retry budget and
               max_total_attempts allow; else next candidate
               fallback-ineligible error → raise immediately
  4. normalize: id = chatcmpl-<request id>, model = Routy model id, usage only if provider reported it
  5. TelemetryRecord → TelemetryCollector.record (non-blocking put) → batched DB writes (async engine)
```

Streaming: `execute_stream` waits for the **first upstream event** inside the retry/fallback loop.
Until then, failures are retried or fall back and come back to the client as normal HTTP errors.
After the first event the response is committed (200 + SSE). Later upstream failures are sent as
an `error` SSE event, and the telemetry status becomes `stream_error`. When the client disconnects,
the upstream stream is closed (shielded from cancellation) and the record is written with status
`client_disconnected`. A test with real uvicorn servers verifies both behaviours.

## Components

| Module | Responsibility |
|---|---|
| `providers/base.py` | `BaseLLMProvider`: `generate`, `generate_stream`, `complete`, `complete_stream`, `health_check`, `check_params`. One attempt per call; maps HTTP/transport failures to `ProviderError(kind)`. |
| `providers/*.py` | Adapters. `openai`, `nvidia_nim` and `groq` subclass `openai_compatible` (passthrough). `gemini` and `anthropic` translate to their native APIs, including streams, tool calls (Anthropic), usage and finish reasons. |
| `providers/registry.py` | Builds providers from config, resolves keys from env (with aliases), validates endpoints, `describe()` without secrets. `register_provider_type` is the extension point. |
| `registry/` | Pydantic config schemas (cross-validated) and `ModelRegistry` (thread-safe; availability = enabled AND provider usable; price versions). |
| `routing/base.py` | `BaseRouter.select_model(ctx) -> RoutingDecision`, the stable contract for Phase 2. |
| `routing/static_router.py` | Phase 1 router: explicit model or alias; fallback assembly (precedence, dedupe, capability/availability filter, cap). |
| `routing/interfaces.py` | Protocols for Phase 2 (QueryEncoder, OutcomePredictor, RoutingPolicy, ...). Not implemented in Phase 1. |
| `resilience/` | `RetryPolicy`, `RetryBudget` (sliding window), `Deadline`, `Executor`, `ExecutionTrace`. |
| `telemetry/` | Prometheus `Metrics` (per app instance), `TelemetryCollector` (bounded queue; drops counted, never blocks requests), `estimate_cost`. |
| `db/` | SQLAlchemy models, engine (SQLite WAL + FK), `Repository` (config sync, admin overrides, telemetry insert, summary). |
| `gateway.py` | Wires everything together; lifecycle, readiness, admin operations. |

## Error taxonomy

`ErrorKind` decides retry and fallback behaviour and the HTTP status the client sees:

| Kind | Retry | Fallback | Client status |
|---|---|---|---|
| rate_limit | ✔ (Retry-After ≤ cap) | ✔ | 429 |
| timeout | ✔ | ✔ | 504 |
| network, upstream_server, protocol | ✔ | ✔ | 502 |
| not_found, config | ✘ | ✔ | 502/503 |
| invalid_request | ✘ | ✘ | 400 (upstream message, redacted) |
| authentication, permission | ✘ | ✘ | 502 `provider_authentication_failed` (a provider key problem is not the client's fault) |
| content_filter | ✘ | ✘ | 400 `content_filter` |
| unsupported | ✘ | next candidate | 400 |

All errors use the OpenAI envelope `{"error": {"message", "type", "param", "code"}}`, so OpenAI SDKs
raise the matching exception classes (verified in `tests/e2e/test_openai_sdk_contract.py`).

## Data model (Alembic `0001`)

* `providers`, `models`, `model_prices`: the registry store. Rows from YAML have `source=config`
  and are re-synced from the file at startup. Admin rows (`source=admin`) and admin overrides
  (`models.admin_enabled`) win and survive restarts. Prices are unique on
  `(model_id, effective_from)` and admin price versions are append-only.
* `inference_requests`: one row per routed request, covering status, error type, latency, TTFT,
  upstream latency, tokens and `usage_source`, estimated cost, a **snapshot of the price used**
  (input/output/effective_from/source/notional), retry count, fallback flag, content-free request
  features, tags, ignored params and API key id (`key_<sha256 prefix>`, never the key).
* `routing_executions`: the decision and every attempt (model, provider, status, error kind,
  upstream status, latency) plus skipped candidates with reasons.
* `request_bodies`: request/response bodies, only when `ROUTY_LOG_PROMPTS=true`.

These tables are the training-data foundation for Phase 2: features, chosen model and the
realised outcome (latency, tokens, cost, success) for every request.

## Phase 2 integration point

A learned router implements `BaseRouter.select_model` and fills `RoutingDecision.estimates` with
`CandidateEstimate(model_id, p_correct, output_tokens, latency_s, cost_usd)`, which the static
router leaves empty. The executor, telemetry, API and dashboard already carry these fields, so
plugging in Fused MF + FLARE needs no other change. The protocols in `routing/interfaces.py` sketch
the encoder/predictor/policy split used by Orco-ai.

## Decisions

1. **Own provider adapters instead of LiteLLM.** We need exact control over error classification
   (retry vs fallback), stream commit semantics, honest usage/cost and parameter rejection.
   The dependency surface stays small: httpx, FastAPI, pydantic, SQLAlchemy.
2. **Native Gemini and Anthropic APIs** rather than their OpenAI shims: accurate usage (Gemini
   thinking tokens, Anthropic cache tokens), real error types and full streaming fidelity.
3. **Reject over drop.** A parameter a provider cannot honour is a 400 by default. Silently
   ignoring `seed`, `tools` or `response_format` would produce wrong results that look fine.
4. **YAML seeds, DB stores.** The file stays reviewable in git, and admin changes persist.
5. **Async SQLAlchemy** (`aiosqlite` / `asyncpg`; Phase 1 used sync SQLAlchemy in worker threads).
   Phase 2 puts auth lookups and budget reservations on the request path, so the engine is async.
   Alembic still runs on a sync engine (`sqlite` / `psycopg`); `db/engine.py` translates URLs.
6. **No circuit breaker in Phase 1.** The retry budget plus the total-attempt cap prevent retry
   storms. A per-provider breaker is a Phase 2 candidate.
