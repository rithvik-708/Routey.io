# Phase 2 implementation report

> This report is updated with every Phase 2 commit on branch `phase-2`. It records what exists and what
> was verified. Nothing is claimed that has not been measured. "Verified" means covered by tests that
> pass on SQLite and, where noted, on PostgreSQL 16 (`ROUTY_TEST_PG_URL`).

**Status:** modules 2A and 2B are complete. 2C is in progress. 2D, 2E and 2F have not started.
**Test suite:** 215 tests pass on SQLite. The full suite also passes on PostgreSQL 16 (last full run at
203 tests; the 2C test files were re-run on Postgres afterwards). ruff and mypy (strict on `src/`) are
clean.
**Phase 1 compatibility:** all 129 Phase 1 tests still pass unchanged, apart from the async-repository
call-site updates in 1ce7a15.

## Summary by module

| Module | State | Commit(s) |
|---|---|---|
| 2A.1 Async persistence (SQLAlchemy asyncio, aiosqlite/asyncpg, sync Alembic) | fully implemented, verified (SQLite + Postgres) | 1ce7a15, 7da61a7 |
| 2A.2 Tenancy: orgs → projects → keys, scopes, audit log, legacy env keys → default org | fully implemented, verified | e8a669e |
| 2A.3 BYOK: AES-256-GCM credentials, key versions, re-encrypt, tenant provider view, Mistral/OpenRouter | fully implemented, verified; OpenRouter live-verified | db18e9e |
| 2B Budgets (reservations, no overspend), append-only ledger, usage APIs, savings | fully implemented, verified (concurrency on SQLite + Postgres) | 50b1f74 |
| 2C.1 Router v0.1 (Orco Fused MF + FLARE, torch-free), learned routing, policies, `/v1/route` | fully implemented, verified; parity with Orco on 16 prompts × 3 modes | f6d87dc, 185b158 |
| 2C.2 Request explorer, feedback, shadow mode + report, per-project body logging | fully implemented, verified | 5e89a6f |
| 2C.3 Jobs, price sync, latency recalibration, org model registry, cold-start | not yet implemented | — |
| 2D Infrastructure (Redis, breaker, sticky, cache, worker, OTel, alerting, embeddings) | not started | — |
| 2E Dashboard v1 | not started | — |
| 2F Production (Helm, load test, fault injection, dataset builder, training, pilot) | not started | — |

## Details

### 2A Persistence and tenancy

* API keys are `rty-live-…` or `rty-test-…` (32 random bytes). Each is stored as an 8-character lookup
  prefix plus HMAC-SHA256 with a pepper, compared in constant time, and never stored in plaintext. The
  plaintext is shown once, when the key is created or rotated.
* Scopes are `inference`, `route_only` and `admin`. `ROUTY_ADMIN_API_KEY` is the platform admin (`/platform/*`).
  Org admins manage only their own org.
* Every org-owned repository method takes a `TenantScope`. A lint-style test enforces this.
* The cross-tenant isolation matrix returns 404 for every admin and v1 endpoint, including policies,
  request explorer, feedback and the shadow report.
* BYOK uses AES-256-GCM. AAD is `org|credential|provider`, the master keys are versioned
  (`ROUTY_MASTER_KEYS`), and `POST /platform/credentials/reencrypt` handles rotation.
* There is no fall-through to platform keys unless the org has `allow_platform_keys`.
* A tenant `base_url` is accepted only for `openai_compatible` providers and is SSRF-checked.

### 2B Financial infrastructure

* Reservations are conditional `UPDATE`s across key, project and org in one transaction. SQLite uses
  `BEGIN IMMEDIATE`.
* Settlement is written to the append-only `usage_ledger`. A stale-hold sweeper runs every 60 s.
* Hard limit: either `402 budget_exceeded` or a downgrade. A downgrade picks the cheapest capable model;
  for learned policies, only models the policy allows (tested).
* `402 budget_unpriced_model` is returned when a budget cannot be enforced because the model has no
  price.
* Soft limit at 80%: an audit entry and a metric.
* Actual cost comes only from provider-reported usage. When usage is missing, a characters ÷ 4 estimate
  is used and flagged `estimated`. Savings are computed only against a priced project `baseline_model`.
* Predicted cost is stored separately.

### 2C Routing intelligence

**Done:**

* **Router v0.1.** A torch-free inference port of the Orco Fused MF + FLARE router, using numpy,
  onnxruntime and tokenizers. The artifact is checked against SHA-256 checksums and is never unpickled.
  Parity tests reproduce Orco's embeddings, query features, predictions and decisions.
* **Virtual models.** `routy/{balance,efficient,acc,auto}`, plus per-project policy aliases with
  candidates, exclusions, `max_cost_usd`, `max_latency_ms`, and a `relax`/`escalate` low-confidence
  guard.
* **Policy API.** `/admin/policies` is validated, audited with diffs, and supports dry-run.
* **`POST /v1/route`.** Returns the routing decision only; nothing is executed or billed.
* **Telemetry.** Predictions, candidates, the Pareto set, `routing_ms` and `fallback_reason` are recorded.
* **`GET /v1/requests/{id}`** (bodies only for admins and only if logged) and **`POST /v1/feedback`**.
* **Shadow mode.** Predictions only; the shadow model is never called. `/admin/shadow/report` keeps
  predicted and measured values separate.

* **Jobs table** with an in-process runner. Interrupted jobs are marked failed on restart.
* **Price sync** from the OpenRouter catalogue (openrouter-served models only). Versioned, never overwrites admin prices, and reports stale and unpriced models.
* **Latency recalibration.** Robust (Huber) fits, holdout-gated activation, per-org versions, rollback/reset, applied at predict time. The artifact is untouched.

**Not yet:** org-scoped model registry and cold-start profiling.

## Measured numbers (development machine, Windows 11, 2 ORT threads)

| Metric | Value | Notes |
|---|---|---|
| Router routing time, short prompts | p50 ≈ 4.5 ms | uncached embedding |
| Router routing time, mixed incl. 256-token prompts | p95 ≈ 55 ms, max ≈ 209 ms | **misses the 15 ms p95 target** for long prompts; embeddings cached per prompt |
| Live spend so far | ≈ $0.0001 | OpenRouter connectivity checks only |

Not yet benchmarked: gateway overhead under load, RPS, memory, TTFT overhead. These are planned for 2F
(locust with a mocked upstream).

## Known limitations

* **The encoder is not in git.** `artifacts/router-v0.1/encoder.onnx` (87 MB) is gitignored. On a fresh
  checkout, in CI or in a Docker image built from git, learned routing is disabled (with a startup
  warning), virtual models return `503 router_unavailable`, and the parity and learned-routing tests are
  skipped. The file is regenerated with `scripts/export_orco_router.py`, which needs the Orco-ai
  environment.
* **Router v0.1 quality is limited.** It has 5 candidate models and was trained on 200 prompts.
  Orco-reported test AUC is about 0.76; Routy has not re-measured it. Calibration (ECE) has not been
  measured. The latency fits come from one profiling run.
* **Routing latency** for long prompts exceeds the 15 ms p95 target (see the table above).
* **Caches are per process.** The policy, project-settings, auth and budget-limit caches are per
  process. On multi-node deployments, changes reach other replicas within `ROUTY_AUTH_CACHE_TTL`
  (default 30 s). A Redis-backed invalidation channel is planned for 2D.
* **Feedback and the request explorer can lag.** They depend on the asynchronous telemetry collector, so
  a request may be missing for a moment after its response.
* **`nvidia/minimax-m3.1-flash` has a notional price.** There was no list price, so cost predictions
  for it are notional.
