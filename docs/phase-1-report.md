# Routy: Phase 1 completion report

Date: 2026-12-05 · Scope: `phase-1.md` (production-ready multi-provider inference gateway).

## Summary

Routy is a working OpenAI-compatible gateway. It serves `POST /v1/chat/completions` (JSON and
SSE), `POST /v1/completions` and `GET /v1/models` through six provider integrations, with static
routing, retries, fallback, deadlines, authentication, rate limiting, SSRF protection, telemetry
persisted through Alembic migrations, cost estimated from versioned sourced prices, Prometheus
metrics, an admin API and a Next.js dashboard that reads real telemetry.

The standard test suite passes: **129 tests, no API keys or network needed**, on Windows and on
Linux (in Docker). **NVIDIA NIM, Gemini and Groq are verified against their live APIs** (chat +
streaming + provider-reported usage + cost, 2026-12-05). OpenAI and Anthropic are implemented
and mock-verified only, because no keys were available. See
[Provider verification](#provider-verification).

Live verification found and fixed a real issue: NVIDIA retired `meta/llama-3.3-70b-instruct`
(the `nvidia/llama-3.3-70b` example in `phase-1.md`), and NIM answers **410 Gone**. Routy
classified 410 as an invalid request, which blocked fallback. It now maps 410 to `not_found`
(fallback-eligible; regression test added). The retired model is disabled in the shipped config,
and docs and examples use `nvidia/nemotron-3.5-lightning`.

## Definition of done

| Item | Status | Evidence |
|---|---|---|
| Starts with documented instructions | ✅ | README quickstart run verbatim on the host (`cp .env.example .env`, `check-config`, `routy serve`); `docker compose up` (container healthy, non-root) |
| OpenAI-compatible chat completions | ✅ | official `openai` SDK contract tests (chat, stream, models, legacy completions, error classes) |
| OpenAI, NVIDIA NIM, Gemini work | ✅ NIM + Gemini live · ⚠️ OpenAI mock-only | NIM and Gemini (and Groq) pass the live suite; OpenAI has no key available, so it is mock-verified (same passthrough code path as NIM/Groq, which pass live) |
| Other providers implemented or documented | ✅ mock-verified | Anthropic (native Messages API incl. tools + streaming), Groq, custom OpenAI-compatible |
| Model registration | ✅ | YAML + admin API; persists across restarts (e2e) |
| Static routing | ✅ | unit + integration (aliases, fallback precedence, capability filtering) |
| Streaming | ✅ | all providers translated to OpenAI SSE; real-socket test proves no buffering |
| Retry logic | ✅ | backoff with full jitter, Retry-After cap, retry budget, total-attempt cap |
| Fallback logic | ✅ | transient-only, no loops, skips unavailable/incapable candidates, trace recorded |
| Authentication | ✅ | inference/admin keys disjoint, 401 paths, rate limit 429 + Retry-After |
| Telemetry persisted | ✅ | SQLite and Postgres; migrations match the ORM exactly on both (autogenerate diff = `[]`) |
| Cost uses configured pricing | ✅ | versioned prices, price snapshot per row, no price → `null` (never 0) |
| Provider errors normalised | ✅ | OpenAI error envelope; SDK raises the right exception types; secrets redacted |
| Admin endpoints protected | ✅ | admin key only; never returns secrets (asserted) |
| Dashboard uses real telemetry | ✅ (data path) | `npm run build` + `tsc` pass; the proxy returned live summary/providers/requests JSON from a running gateway; all pages return 200; admin key absent from client bundle. Pages render client-side, and a visual check in a browser was not done. |
| Automated tests pass | ✅ | 129 passed (Windows, Python 3.12) · 128 passed in the Linux container (before the 410 test was added) · ruff + mypy clean · live: 4 passed, 2 skipped (no key) |
| Docker setup works | ✅ | image builds and runs; compose verified with SQLite and with the Postgres profile |
| Documentation complete | ✅ | README (12 sections), architecture, API, providers, configuration, security, examples |
| Research functionality intact | ✅ | `../Orco-ai` was only read; its git working tree is clean |

## What was implemented

* **API**: chat completions (JSON + SSE), legacy completions, model list/retrieve, `/health`,
  `/ready`, `/metrics`, and the admin API (providers, models, enable/disable, price versions,
  telemetry summary, recent requests with routing traces).
* **Providers**: `openai`, `nvidia_nim`, `groq` and `openai_compatible` (passthrough with forced
  stream usage). `gemini` uses the native generateContent/SSE API, with thinking tokens counted,
  safety mapping and RetryInfo. `anthropic` uses the native Messages API, with system/tool/image
  translation, the streaming event machine, tool-call deltas, cache-token usage and 529 handling.
* **Parameter honesty**: unknown fields return 400. Fields a provider cannot honour are rejected,
  or dropped per provider config and reported in `x-routy-ignored-params`. During fallback,
  incapable candidates are skipped and recorded.
* **Routing**: the `BaseRouter`/`RoutingDecision` contract, `StaticRouter`, and Phase 2
  protocols (no learned routing in Phase 1).
* **Resilience**: per-attempt timeout bounded by the request deadline; retries for transient
  kinds only; `Retry-After` honoured up to a cap; sliding-window retry budget; a total-attempt cap
  across candidates; stream commit after the first upstream event; `client_disconnected` handling.
* **Persistence**: Alembic migration `0001`, with tables providers, models, model_prices,
  inference_requests, routing_executions and request_bodies (opt-in). YAML seeds the database and
  admin overrides persist.
* **Telemetry**: an asynchronous batched collector (never blocks requests; drops and write failures
  are counted); a summary with success rate, p50/p95 latency, TTFT, tokens, cost coverage,
  fallback rate and per-model breakdown; Prometheus metrics; JSON logs with request IDs.
* **Security**: SHA-256 key digests with constant-time comparison, role separation, per-key rate
  limit, body-size limit (counts real bytes), SSRF checks (static ranges + DNS at registration and
  before every request + no redirects), secret redaction, prompt logging off by default.
* **Dashboard** (`dashboard/`): Overview, Requests (expandable attempt traces), Models (prices with
  provenance and notional flags) and Providers (key presence, on-demand health check). Uses a
  server-side GET-only allowlist proxy. Values the gateway does not have are shown as
  "unavailable".
* **Ops**: Dockerfile (multi-stage, non-root, healthcheck), compose (SQLite default, Postgres and
  dashboard profiles), `.dockerignore`, `.env.example` (verified to parse), `.gitignore`, and
  `routy` CLI (`serve`, `migrate`, `check-config`).

## What was reused from Orco-ai (ported, not linked)

| Orco-ai source | Used for |
|---|---|
| `core/config` `.env` loader and key-name conventions (`NIM_API`, `GROQ_API`, `GOOGLE_API_KEY`) | `config/settings.py` `load_dotenv` + env aliases, so existing keys work unchanged |
| `inference/gemini.py` (native Gemini client, thinking-token accounting) | `providers/gemini.py` (extended with streaming, error taxonomy, safety mapping) |
| `configs/registry.yaml` (verified 2026-11-25 prices with sources) | the NIM/Gemini/Groq prices in `configs/routy.yaml`, with `notional` flags carried over |
| `frontend/` shell (layout, Tailwind config, `globals.css`, `useApi`, UI primitives, palette) | `dashboard/`, with new pages and an API layer pointed at Routy telemetry |
| Fused MF + FLARE structure (encoder → predictor → policy) | the Phase 2 protocols in `routing/interfaces.py` and the `CandidateEstimate` fields |

The research code, trained models, experiments and datasets in `../Orco-ai` were not modified.

## Architectural decisions

See [architecture.md § Decisions](architecture.md#decisions). Key points: our own adapters instead
of LiteLLM (exact error, stream and usage semantics); native Gemini/Anthropic APIs; reject
unsupported parameters by default; YAML seeds and the database stores; sync SQLAlchemy in worker
threads; one process.

### Deviations from `project-scope.md`

| Scope doc | Phase 1 | Why |
|---|---|---|
| Product name "Switchyard" in the body of the scope doc | **Routy** | `phase-1.md` and the scope doc's title name the product Routy; the body still says Switchyard. |
| LiteLLM suggested as the provider layer | own adapters | LiteLLM's retry/fallback/usage behaviour conflicts with the executor's guarantees and adds a large dependency. |
| `/v1/completions` deferred | implemented | `phase-1.md` requires it. Supported where the provider supports it. |
| Router ported from Orco-ai | not ported (static router + interfaces) | Learned routing is a Phase 2 goal; `phase-1.md` forbids implementing FLARE now. |
| Circuit breaker | not implemented | Retry budget + attempt cap bound retry storms; breaker is a Phase 2 item. |
| Budget checks (in the scope doc's request diagram) / per-tenant keys | not implemented | Out of Phase 1 scope (single tenant, env-configured keys). |

## Tests executed

| Suite | Tests | What it covers |
|---|---|---|
| `tests/unit` | 76 | config & registry validation, shipped config provenance, price versions, provider registry (no secrets, env aliases, private-URL rules), request validation (12 invalid cases), normaliser, never-invented usage, router (aliases, precedence, dedupe, cap, capability gaps), backoff/jitter bounds, retry decisions, retry budget, deadline, executor with fake providers, auth paths, rate limiting, Settings rules, `.env.example` parsing, redaction, 13 SSRF URL cases, DNS checks, request-time DNS rebinding, body limit (incl. chunked), cost, percentiles, telemetry summary, price snapshots, opt-in prompt logging, telemetry failure isolation, summary windows, migration ↔ ORM parity |
| `tests/integration` | 39 | per provider with mocked upstreams: request translation, auth headers, response/usage mapping, streaming translation, provider errors (401/400/429/5xx/529/timeouts/connect errors), Gemini and Anthropic specifics (tools, images, thinking, cache tokens, safety blocks), fallback chains, alias fallbacks, per-request overrides, attempt cap, deadline, 410 Gone → fallback |
| `tests/e2e` | 14 | official `openai` SDK contract (chat, stream, models, completions, `AuthenticationError`/`NotFoundError`/`BadRequestError`/`RateLimitError`), admin flows (register custom provider + model then infer, validation, disable/enable, price version → cost, persistence across restart, readiness/metrics), **real uvicorn sockets**: SSE not buffered (first token arrives before upstream finishes) and client disconnect closes the upstream (`client_disconnected` recorded) |
| `tests/live` | 6 (opt-in) | per provider: real non-stream + stream call, telemetry recorded; provider health. Skips providers without keys. |

Commands run and results:

* `uv run pytest`: **129 passed, 6 deselected (live)** in ~26 s (Windows, Python 3.12).
* The same suite in `ghcr.io/astral-sh/uv:python3.12-bookworm-slim`: **128 passed** (run before the 410 regression test was added).
* Real-socket streaming tests repeated 4×: stable.
* `uv run pytest -m live` without keys: 5 skipped (no key), 1 passed (fixture + health path work).
* `uv run ruff check src tests`: clean. `uv run mypy src` (pydantic plugin): clean.
* `alembic` autogenerate diff vs ORM: `[]` on SQLite (test) and on Postgres 16 (compose).
* `docker build`: OK. Container ran as uid `routy`, applied migrations, healthcheck `healthy`.
  `/ready` returned 503 with no provider keys (correct), and 401/404 paths behaved as expected.
* `docker compose --profile postgres`: migrations at `0001`, admin PATCH persisted, telemetry
  row inserted, summary served from Postgres.
* Dashboard: `npm run build` OK; Docker image builds and serves as non-root `node`; live check against a running
  gateway through the proxy (summary, providers, requests); proxy rejects non-allowlisted paths
  (404) and non-GET (405); admin key not present in `.next/static`.
* `examples/python_client.py` and `examples/typescript_client.ts` (type-checked with `tsc
  --strict`) were run against a running gateway (custom provider → local mock upstream):
  completion, headers, streaming with usage, Routy options, error classes.

## Provider verification

| Provider | Implementation | Mocked integration tests | Live API (2026-12-05) |
|---|---|---|---|
| NVIDIA NIM | ✅ | ✅ | ✅ `nvidia/nemotron-3.5-lightning`: chat + stream, usage incl. reasoning tokens, cost; health OK |
| Google Gemini | ✅ native API | ✅ | ✅ `gemini/gemini-2.5-flash`: chat + stream, usage, cost (8×$0.30/M + 1×$2.50/M = $4.9e-6 ✓); health OK |
| Groq | ✅ | ✅ | ✅ `groq/gpt-oss-20b`: chat + stream, usage incl. reasoning tokens, cost; health OK |
| OpenAI | ✅ | ✅ | ❌ not run: no OpenAI key available |
| Anthropic | ✅ native API | ✅ | ❌ not run: no Anthropic key available |
| Custom OpenAI-compatible | ✅ | ✅ + real local server over sockets | n/a (verified against a real local HTTP server) |

Live keys were loaded from `../Orco-ai/.env` into the test process only (with the user's
approval). They were not printed, copied or written anywhere. Every enabled model id for NIM,
Gemini and Groq in `configs/routy.yaml` was also checked against each provider's live
`GET /models` catalog: all present. The OpenAI and Anthropic ids could not be checked.

"Mocked" means each test reproduces the provider's documented request/response/SSE format and
asserts on the exact upstream request Routy sends. That proves the translation logic, not that
the live service accepts every request today: model ids, API versions and prices change. Run
before production:

```bash
cp .env.example .env    # add provider keys
uv run pytest -m live -s
```

## Remaining limitations

* **OpenAI and Anthropic are not live-verified** (no keys). Run `uv run pytest -m live -s` with
  `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` before relying on them. The Anthropic adapter is the
  more complex translation, so it carries the most risk.
* Provider catalogs drift: NIM had already retired the `phase-1.md` example model. Re-run the live
  suite and the catalog check periodically.
* Gemini: no tool calling, `json_schema`, logprobs or remote image URLs (explicit 400s).
  Anthropic: no `n>1`, `seed`, `response_format` or logprobs; temperature/top_p rejected on API
  version `2026-10-21`.
* Retry/fallback only before the first streamed token (by design).
* Rate limits and the retry budget are per process; with several replicas they apply per replica.
* SSRF: a DNS TOCTOU window remains between Routy's check and httpx's resolution. Mitigate with
  egress controls (see security.md).
* Pricing: tiered or long-context pricing, cached-token discounts and batch pricing are not
  modelled. Cost = input × price_in + output × price_out. Several shipped prices are notional
  (reseller catalog) and flagged.
* No per-tenant keys, budgets, quotas or encrypted BYOK storage. No dashboard authentication
  (put it behind SSO or a proxy).
* No circuit breaker; no response caching; no embeddings/images/audio endpoints.
* Requests rejected before routing (401/413/429-local/schema 400s) are only in the access log, not
  in `inference_requests` or the Prometheus series.

## Phase 2 recommendations

1. **Live-verify OpenAI and Anthropic**, and add a scheduled live smoke job plus a catalog check
   (model ids vs each provider's `GET /models`) to catch retirements early.
2. **Learned routing**: implement `BaseRouter` with Fused MF + FLARE (`routing/interfaces.py`):
   MiniLM query encoder, MF interaction predictor for p(correct) and output length, latency/cost
   estimators from Routy's own telemetry, τ-filter → Pareto → policy (`acc`/`efficient`/`balance`).
   Fill `RoutingDecision.estimates` so predicted-vs-actual analysis is automatic.
3. **Training data loop**: export `inference_requests` + `routing_executions` (features, chosen
   model, realised latency/tokens/cost/status) as the profiling dataset; add an opt-in quality
   signal (feedback endpoint or LLM-judge offline).
4. **Reliability**: per-provider circuit breakers and health-weighted fallback ordering; shared
   rate limits and retry budgets (Redis) for multi-replica deployments; hedged requests for
   latency-sensitive aliases.
5. **Tenancy & cost control**: per-tenant API keys stored hashed in the database, budgets and
   quotas, encrypted BYOK provider keys, dashboard auth.
6. **Provider coverage**: Gemini tools/json_schema, Anthropic prompt-caching controls, Mistral and
   OpenRouter adapters, embeddings endpoint.
7. **SSRF hardening**: connect to the validated IP (pinned transport) or route custom endpoints
   through an egress proxy.
8. **Pricing**: model tiered and cached-token pricing; scheduled price-sheet refresh with review.
