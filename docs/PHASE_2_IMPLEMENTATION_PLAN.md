# Routy Phase 2: implementation plan

Date: 2026-12-05 · Baseline: Phase 1, commit `d195ed3` (`main`) · Work branch: `phase-2`

This plan follows an audit of the Phase 1 code (`src/routy`, 4.9k lines, 129 tests) and of the Orco-ai
research router, which was read for reference only: it was not modified and is not imported.

## 1. Existing architecture (Phase 1)

```
client ─► FastAPI (RequestId → BodySizeLimit → auth: env keys → in-process token bucket → pydantic)
            └► Gateway.infer ─► StaticRouter ─► Executor (deadline, retries, budget of retries, fallback)
                                                   └► provider adapters (openai, nvidia_nim, groq,
                                                      openai_compatible, gemini native, anthropic native)
            └► TelemetryCollector (async queue) ─► sync SQLAlchemy in worker threads ─► SQLite / Postgres
            └► Prometheus /metrics · JSON logs · /admin/* (env admin key) · Next.js dashboard (read-only proxy)
```

| Area | Phase 1 state | Files |
|---|---|---|
| Auth | Env keys `ROUTY_API_KEY(S)` (inference) and `ROUTY_ADMIN_API_KEY` (admin), SHA-256 digests, constant-time compare. Single tenant. | `core/security.py`, `api/deps.py` |
| Rate limit | Per-key token bucket in process memory | `core/security.py::RateLimiter` |
| Providers | Six adapters; keys from env only; SSRF validation with DNS re-check | `providers/*`, `providers/registry.py` |
| Routing | `StaticRouter` (explicit model or alias plus fallbacks). `BaseRouter` contract with `RoutingDecision.estimates`, always empty | `routing/*` |
| Resilience | Retry policy with full jitter, sliding retry budget, total-attempt cap, deadline, stream commit at first event. No circuit breaker | `resilience/*` |
| Persistence | Alembic `0001` with tables providers, models, model_prices, inference_requests, routing_executions, request_bodies. Sync engine in threads | `db/*`, `migrations/` |
| Cost | Versioned prices; cost only from provider usage; price snapshot per row | `telemetry/cost.py`, `registry/schemas.py` |
| Observability | Prometheus registry per app, JSON logs with request id, no tracing | `telemetry/metrics.py`, `core/logging.py` |
| Admin | Providers (`openai_compatible` via env var name), models, enable/disable, price versions, telemetry summary and recent requests | `api/routes/admin.py` |
| Dashboard | Overview, Requests, Models, Providers. Read-only GET allowlist proxy, admin key server-side, no login | `dashboard/` |
| Deploy | Dockerfile (non-root), compose (SQLite, optional Postgres and dashboard) | root |

## 2. Gaps for Phase 2

The spec assumes Phase 1 has a learned router with predictions and an uncertainty guard. **It does
not.** So the following can only be built after the router is ported (§4.3):

- Shadow mode
- The predicted fields in requests
- The candidate and Pareto view in the request explorer
- Prediction health
- Latency recalibration
- Cold-start profiling of the model vector

Missing entirely:
- Multi-tenancy
- Database-backed API keys and scopes
- BYOK
- Budgets and the usage ledger
- Redis
- The worker
- Circuit breakers
- Sticky routing
- The cache
- Embeddings
- OpenTelemetry
- Alerting
- Helm
- The dashboard's write paths and login
- Load testing
- Multi-domain profiling

## 3. Extend vs refactor

| Component | Decision |
|---|---|
| Provider adapters, Executor, error taxonomy, normaliser, SSRF checks | **Extend**. Add Mistral and OpenRouter types, per-tenant credentials, a breaker hook in the Executor |
| `BaseRouter` / `RoutingDecision` / `CandidateEstimate` | **Extend**. `LearnedRouter` implements the existing contract; `StaticRouter` stays for pinned models |
| `ModelRegistry`, YAML seed, price versions | **Extend**. Org-scoped custom models, routable flag, price metadata, staleness |
| Repositories (sync, threads) | **Refactor** to SQLAlchemy async (`asyncpg` / `aiosqlite`) behind repositories that take a `TenantScope` |
| `api/deps.py` auth | **Refactor** to database-backed keys with scopes. Legacy env keys map onto a bootstrapped `default` org/project |
| In-process `RateLimiter` | **Refactor** behind an interface with a Redis implementation (RPM + TPM) and the in-memory one as fallback |
| `inference_requests`, `routing_executions` | **Evolve** with additive migrations (tenant ids, predictions, baseline, savings, candidates) |
| Dashboard | **Extend**: same shell and palette, new pages, write proxy with CSRF, login gate |
| Admin `/admin/providers` | **Evolve** into BYOK credential CRUD. Global env providers remain visible to the platform admin and to orgs allowed to use platform keys |

## 4. Design

### 4.1 Tenancy and auth
- **Hierarchy:** org → project → API key.
- **Key format:** `rty-live-<secret>` and `rty-test-<secret>`, with a 32-byte secret from `secrets.token_urlsafe`.
- **Storage:** `prefix` (first 12 characters, indexed and unique) plus `hashed_key = HMAC-SHA256(ROUTY_KEY_PEPPER, key)`, checked with a constant-time compare. Plaintext is returned exactly once, at creation.
- **Scopes:** `inference`, `route_only` (routing decision without execution) and `admin` (org administration).
- **Platform admin:** `ROUTY_ADMIN_API_KEY` creates orgs and acts across them only through explicit `/platform/*` routes.
- **Isolation:** every org-owned query takes a `TenantScope` and filters on it. Cross-tenant ids return 404, never 403, so they cannot be enumerated.
- **Audit log:** key creation and revocation, credential changes, policy changes and model registration.

### 4.2 BYOK
- **Encryption:** AES-256-GCM (`cryptography`), random 96-bit nonce, AAD = `org_id|credential_id|provider`.
- **Envelope:** `v<key_version>:<b64(nonce‖ciphertext)>`.
- **Key management:** a `KeyProvider` interface with `EnvKeyProvider` (`ROUTY_MASTER_KEYS`). A rotation job re-encrypts every credential under the newest key.
- **Use:** secrets are decrypted only in memory, into a TTL cache of provider instances per (org, provider).
- **Validation:** the connectivity test reuses `BaseLLMProvider.health_check()` and the SSRF checks.

### 4.3 Learned router v0.1 (port)
- **Export:** `scripts/export_orco_router.py` runs once in Orco-ai's venv and writes numpy/JSON artifacts plus an ONNX MiniLM encoder into `artifacts/router-v0.1/`.
- **Runtime:** numpy + onnxruntime + tokenizers, no torch. Parity tests compare against Orco's cached embeddings and predictions.
- **Virtual models:** `routy/balance`, `routy/efficient`, `routy/acc`, plus per-project policy aliases.
- **Uncertainty guard:** when no candidate reaches τ, apply `relax` or `escalate` (to the project's `escalation_model`). The reason is recorded.

### 4.4 Money
- **Budget periods:** monthly, per org, project and key.
- **Reservation:** an atomic conditional `UPDATE` reserves an upper-bound cost before execution. The request is settled after completion in the same transaction as the append-only `usage_ledger` insert. A sweeper releases stale reservations.
- **Limits:**
  - Soft limit (80%): event plus alert.
  - Hard limit: 402 (`reject`), or a downgrade to `efficient` among candidates that still satisfy every hard constraint.
- **Accounting:**
  - Actual cost comes from provider usage. A tokenizer estimate is used only when usage is missing, and is flagged as estimated.
  - Baseline cost = the project's baseline model price × actual tokens.
  - Savings are computed only when both costs are known and the baseline is above zero.
  - Cache hits cost $0 and are reported separately.

### 4.5 Redis (optional) and the worker
- **Redis** (`ROUTY_REDIS_URL`) backs:
  - rate limiting (Lua token bucket, RPM and TPM)
  - breaker state (closed / open / half-open)
  - sticky routing
  - the exact-match cache
  - the arq queue
- **Without Redis:** in-memory implementations behind the same interfaces.
- **Worker:** `routy worker` (arq), with jobs mirrored in the `jobs` table.
- **Cron jobs:** daily usage aggregation, price sync (OpenRouter catalog), latency recalibration, reservation sweeper, alert rule evaluation.

## 5. Database schema changes

All changes are additive migrations. Phase 1 rows are backfilled into the `default` org.

| Table | Purpose / key columns |
|---|---|
| organizations | id, name, slug (unique), plan, status, allow_platform_keys, timestamps |
| projects | org FK (cascade), name, default_policy, escalation_model, baseline_model, log_bodies, shadow_mode, cache_enabled, cache_ttl_s, monthly_budget_usd, budget_action |
| api_keys | project FK, name, prefix (unique), hashed_key, scopes, rpm, tpm, monthly_budget_usd, budget_action, cache_enabled, last_used_at, created_at, revoked_at |
| provider_credentials | org FK, provider, encrypted_secret, key_version, base_url, status, last_checked_at, timestamps; unique (org, provider) |
| models (evolved) | + organization_id (NULL = global), context_window, routable, router_version, tokenizer, price_source, price_date, profiled_at, profile; capabilities gain json_mode, reasoning, embeddings |
| policies | project FK, alias, policy, accuracy_threshold, candidates, excluded_models, max_cost_usd, max_latency_ms, fallback; unique (project, alias) |
| inference_requests (evolved) | + organization_id, project_id, api_key_ref, policy, router_version, predicted_accuracy/output_tokens/latency_ms/cost_usd, baseline_cost_usd, actual_cost_usd, savings_usd, fallback_chain, cached, shadow |
| routing_executions (evolved) | + candidates, pareto_set, routing_ms, fallback_reason |
| request_bodies | + organization_id, expires_at (retention) |
| feedback | request FK, org, project, score, thumb, comment, source (user/judge/implicit) |
| usage_ledger | append-only per successful request: tokens, usage_source, actual, baseline, savings, model, provider, project, key, ts |
| budget_periods / budget_reservations | atomic budget accounting |
| usage_daily | aggregated by date, org, project, key, model, provider, tag |
| shadow_results | request FK, baseline model, actual cost and latency, would-select model, predicted cost/latency/accuracy, no_candidate, escalation |
| latency_calibrations | scope (global / org / project), model, k, b, prefill coefficient, n, MAE before/after, version, active |
| jobs | type, status, progress, payload, result, error, timestamps |
| audit_log, alert_rules, alert_events, model_price_history | as named |

## 6. API plan

| Endpoint | Scope | Notes |
|---|---|---|
| `POST /v1/chat/completions`, `/v1/completions` | inference | unchanged contract; accepts virtual policy models; returns 402 when over budget |
| `POST /v1/embeddings` | inference | pass-through, metered, not routed |
| `POST /v1/route` | route_only / inference | routing decision only (no execution) |
| `GET /v1/requests/{id}` | inference (own project) | routing explanation; bodies only if logged and the key has `admin` |
| `POST /v1/feedback` | inference | score in [0, 1] or thumbs; ownership checked |
| `/platform/orgs` (CRUD) | platform admin | bootstrap: create an org, its first project and admin key |
| `/admin/projects`, `/admin/keys`, `/admin/providers`, `/admin/models`, `/admin/policies`, `/admin/alerts` | admin | CRUD, org-scoped |
| `POST /admin/models/{id}/cold-start`, `GET /admin/jobs/{id}` | admin | asynchronous profiling |
| `/admin/usage`, `/admin/usage/daily`, `/admin/shadow/report`, `/admin/prediction-health`, `/admin/telemetry/*` | admin | analytics, org-scoped |
| `POST /admin/calibrations/{id}/activate` | admin | latency calibration rollback |

## 7. Background jobs

| Job | Trigger | Idempotency |
|---|---|---|
| aggregate_usage_daily | cron 00:15 UTC + on demand | upsert by (date, dims) |
| sync_prices | cron daily | history append; never overwrites admin/tenant prices |
| recalibrate_latency | cron daily | new version; activated only if MAE improves; old versions kept |
| sweep_reservations | every 5 min | releases reservations older than deadline + margin |
| evaluate_alerts | every minute | dedupe key + cooldown |
| cold_start_profile | API | progress in `jobs`; resumable per prompt |
| rotate_credentials | manual | re-encrypt under newest key version |

## 8. Dashboard plan

Extend `dashboard/` with these pages:
- Overview (with date filters)
- Cost and savings (realised and shadow-estimated shown separately)
- Routing analytics
- Request explorer with an inspector (candidates, Pareto, predicted vs actual, feedback)
- Prediction health
- API keys and budgets
- Providers
- Models (register, cold-start)
- Policies

The proxy gains an allowlisted set of write routes with a same-origin check. Login uses
`DASHBOARD_PASSWORD` and an HMAC-signed httpOnly session cookie.

## 9. Testing strategy

- **Default suite:** SQLite (aiosqlite) and fakeredis. The 129 Phase 1 tests must keep passing.
- **Markers:**
  - `pg` runs against real Postgres.
  - `redis` runs against real Redis (compose test stack).
  - `live` is opt-in and uses real providers.
- **Isolation matrix:** every org-owned endpoint, called with org B's admin key against org A's resources, must return 404.
- **Budget concurrency:** parallel requests against a tight hard budget must never overspend (SQLite and Postgres).
- **Router parity:** the port must match Orco's outputs on exported fixtures.
- **Contracts:** OpenAI Python and JS SDKs.
- **Fault injection:** 429, 500, timeouts, outages, Redis down, DB down, worker crash, mid-stream disconnect.
- **Load:** Locust with a mocked upstream, reporting measured numbers only.

## 10. Risks

| Risk | Mitigation |
|---|---|
| Async DB refactor touches every persistence path | Migrate behind repositories; keep Phase 1 tests green at each step |
| Router v0.1 has weak evidence (200 prompts, 5 models, notional prices) | Label it, keep pinned models as the default, show its metrics, gate v1.0 on regression |
| ONNX encoder parity with sentence-transformers | Cosine parity test on Orco's cached embeddings (≥ 0.999) |
| CPU encoder latency vs the 15 ms p95 target | Measure; short-text fast path; cap sequence length at 256 as in training |
| Budget races | Atomic conditional UPDATE plus a concurrency test on Postgres |
| Dashboard write surface | Login gate, CSRF check, allowlist, confirmation dialogs |
| Redis outage | Explicit fallbacks per feature, with a metric and logs |
| Scope exceeds one session | Depth-first in spec order; honest status in `PHASE_2_IMPLEMENTATION_REPORT.md` |
