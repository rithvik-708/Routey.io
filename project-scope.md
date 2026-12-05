# Routy: Project Scope

> **One line:** a drop-in, OpenAI-compatible LLM gateway that sends every request to the
> cheapest, fastest model that can still answer it well. It decides in milliseconds, without
> calling an LLM to decide, and shows the predicted cost, latency and accuracy behind every choice.

| | |
|---|---|
| Status | Pre-build. Scoping document |
| Origin | Research prototype in `../Orco-ai` (Fused MF + FLARE router, paper in `Orco-ai/docs/paper/`) |
| Relationship to Orco-ai | `Orco-ai` stays the **research and demo** repo. `switchyard` is the **product** repo. Code is ported on purpose, never symlinked |
| Doc owner | Founding team |
| Last updated | 2026-12-05 |

---

## 1. Problem

Startups building on LLMs face the same three problems:

1. **Cost.** Most teams send every request to a frontier model "to be safe", even though a large share of
   traffic (classification, extraction, short rewrites, simple Q&A) would be answered just as
   well by a model 10–50× cheaper.
2. **Reliability.** A single provider means a single point of failure: rate limits (429s), outages,
   regional latency spikes, deprecations.
3. **Complexity.** Multi-provider setups need SDK sprawl, key management, retry logic, cost
   tracking and model evaluation. A 3–10 person team has no time for that.

Existing tools solve only part of this:
- **Proxies/gateways** (e.g. LiteLLM, Portkey) unify providers and add fallbacks, but routing is
  rule-based: the developer still chooses the model.
- **Learned routers** exist, but many are opaque about *why* they picked a model, and some
  call an LLM as the judge, which adds latency and cost to every request.

## 2. Solution

Switchyard sits between the app and the providers:

```
App (OpenAI SDK, base_url changed)
        │  POST /v1/chat/completions  model="switchyard/balance"
        ▼
┌───────────────────────── Switchyard ─────────────────────────┐
│ auth → rate-limit/budget → ROUTER (≈ms, no LLM call)          │
│        embed query → p̂(correct), L̂(tokens) per model          │
│        → T̂ latency, Ĉ cost → τ-filter → Pareto → policy pick   │
│ → execute chosen model (stream) → on failure: next on Pareto  │
│ → meter usage, log predicted vs actual, emit headers/metrics  │
└───────────────────────────────────────────────────────────────┘
        │
        ▼
OpenAI · Anthropic · Google · Mistral · Groq · NVIDIA NIM · OpenRouter · self-hosted vLLM/Ollama
```

### Core differentiators (carried over from the research)
1. **Predictive, LLM-free routing.** A matrix-factorisation interaction model scores every
   (query, model) pair from a MiniLM embedding. Routing never calls a candidate LLM.
2. **Explainable decisions.** Every response can carry the predicted accuracy, output length,
   latency and cost for *each* candidate, plus the Pareto set and the reason for the pick.
3. **Three intuitive policies.** `acc` (best quality above a threshold), `efficient` (cheapest
   and fastest that passes), `balance` (weighted trade-off), each tunable per request.
4. **Interpretable latency and cost.** FLARE-style per-model latency regression `T̂ = k·L̂ + b`
   and token-price cost `Ĉ = (π_in·in + π_out·L̂)/1e6`. Both are easy to audit and recalibrate.
5. **Cold start for new models.** Add a model, profile it on a small set, fine-tune only its
   embedding row, and it becomes routable without retraining everything.
6. **Pareto-ordered fallback.** The router already ranks the candidates. When the first choice
   fails, the next best option is already known.

## 3. Target users and use cases

### Primary ICP
- Seed to Series B startups, 2–50 engineers, spending **$2k–$100k/month** on LLM APIs.
- Already on the OpenAI SDK (or an OpenAI-compatible one), using 1–3 providers.
- Pain: an LLM bill growing faster than revenue, plus provider outages hurting their product.

### Secondary
- Agencies and dev shops running many client apps.
- Platform teams in larger companies that want an internal gateway (self-hosted).

### Use cases we optimise for
| Use case | Typical traffic | Expected routing behaviour |
|---|---|---|
| Customer support bot | Many short, repetitive questions plus a few hard ones | Mostly small models, escalate hard ones |
| RAG / doc Q&A | Long input, short output | Cost dominated by input; pick models with cheap input tokens |
| Extraction / classification / JSON | High volume, structured | Small, fast models with JSON mode |
| Coding assistant | Mixed difficulty | Strong models for generation, cheap ones for explanation |
| Agents / tool calling | Multi-turn, tools | Route per step; pin the model within a tool loop when needed |

### Not in scope (v1)
- Image, audio or video generation routing.
- Fine-tuning as a service.
- Prompt management / prompt IDE (integrate with others instead).
- Embedding-model routing (pass-through only).

## 4. Product principles
1. **Zero-friction adoption:** one line changed (`base_url`), or one `docker run`.
2. **Never worse than the baseline:** if unsure, escalate to the customer's strongest model.
   Quality regressions lose customers faster than savings win them.
3. **Show the savings:** every response and the dashboard show money saved vs the customer's
   chosen baseline model.
4. **Transparent by default:** routing reasons are visible, and no decision is hidden.
5. **Customer keys, customer data:** bring-your-own-key (BYOK) first, with optional prompt logging that is off by
   default in hosted mode.
6. **Measured claims only:** a carry-over from the research. Marketing numbers come from
   measured runs on real traffic, never from benchmarks alone.

---

## 5. Developer experience (the "no complex setup" promise)

### 5.1 Hosted (SaaS)
```python
from openai import OpenAI
client = OpenAI(base_url="https://api.switchyard.dev/v1", api_key="sy-live-...")

resp = client.chat.completions.create(
    model="switchyard/balance",          # or switchyard/acc, switchyard/efficient, or a pinned model id
    messages=[{"role": "user", "content": "Summarise this ticket ..."}],
    stream=True,
    extra_body={"switchyard": {"accuracy_threshold": 0.7, "candidates": ["gpt-x-mini", "claude-y-haiku"]}},
)
```
Onboarding: sign up → paste provider keys (BYOK) → copy the gateway key → change `base_url`. Target: **under 5 minutes**.

### 5.2 Self-hosted
```bash
docker run -p 8080:8080 \
  -e OPENAI_API_KEY=... -e ANTHROPIC_API_KEY=... -e GEMINI_API_KEY=... \
  -e SWITCHYARD_MASTER_KEY=sy-admin-... \
  ghcr.io/<org>/switchyard:latest
```
- Starts with SQLite and in-memory rate limits. No Postgres or Redis needed for one node.
- The model pool is filtered automatically to providers whose keys are present.
- Optional `switchyard.yaml` for custom models, policies, budgets and keys.
- `docker compose up` profile with Postgres, Redis, Prometheus and Grafana for production self-hosting.
- Helm chart in Phase 2.

### 5.3 Response headers (every request)
| Header | Example |
|---|---|
| `x-switchyard-model` | `gemini-flash-lite` |
| `x-switchyard-policy` | `balance` |
| `x-switchyard-predicted-cost-usd` | `0.000412` |
| `x-switchyard-baseline-cost-usd` | `0.006100` |
| `x-switchyard-predicted-latency-ms` | `840` |
| `x-switchyard-route-ms` | `6.2` |
| `x-switchyard-fallback` | `0` or `1:rate_limit` |
| `x-switchyard-request-id` | `req_01J...` |

Full candidate details are available with `extra_body.switchyard.explain=true` (returned in a
`switchyard` field on the response) or via `GET /v1/requests/{id}`.

---

## 6. Functional scope

### 6.1 Public API (OpenAI-compatible)
| Endpoint | Phase | Notes |
|---|---|---|
| `POST /v1/chat/completions` | 1 | Streaming (SSE) and non-streaming. `messages`, `tools`, `tool_choice`, `response_format` (JSON), `temperature`, `max_tokens`, `stop`, `seed` passed through |
| `GET /v1/models` | 1 | Real models in the pool plus virtual `switchyard/*` policy models |
| `POST /v1/route` | 1 | Routing decision only (dry run, no LLM call). Same as Orco-ai `/route`, but takes `messages` |
| `GET /v1/requests/{id}` | 2 | Full routing explanation and actuals for one request |
| `POST /v1/feedback` | 2 | `{request_id, score ∈ [0,1] \| thumbs, comment}` feeds online learning |
| `POST /v1/embeddings` | 2 | Pass-through to the configured embedding model (no routing) |
| `POST /v1/completions` (legacy) | 3 | Only if customers ask |
| Anthropic Messages-compatible `/v1/messages` | 3 | For teams on the Anthropic SDK |

**Model field semantics**
- `switchyard/acc | switchyard/balance | switchyard/efficient` → routed.
- `switchyard/auto` → the tenant's default policy.
- `<provider>/<model>` or a registry `model_id` → pinned (no routing, but still metered, with fallback if configured).
- Tenant-defined aliases (e.g. `support-bot` → policy plus candidate set plus threshold).

**Request extension: `extra_body.switchyard`**
```jsonc
{
  "policy": "balance",              // overrides the model field policy
  "accuracy_threshold": 0.6,        // τ
  "candidates": ["..."],            // restrict the pool
  "exclude": ["..."],
  "max_cost_usd": 0.01,             // hard per-request ceiling (predicted)
  "max_latency_ms": 3000,           // hard ceiling (predicted)
  "fallback": "pareto" | "escalate" | "none",
  "explain": false,
  "sticky_key": "conversation-123", // keep the same model for a conversation/agent loop
  "tags": {"feature": "support"}    // for analytics breakdowns
}
```

### 6.2 Admin / management API
| Endpoint | Phase |
|---|---|
| `POST/GET/DELETE /admin/keys` (gateway API keys, scopes, budgets, rate limits) | 1 (static YAML), 2 (API) |
| `GET/PUT /admin/providers` (BYOK credentials, encrypted at rest) | 2 |
| `GET/POST /admin/models` (register custom model, price, context window, capabilities) | 2 |
| `POST /admin/models/{id}/cold-start` (async job) | 2 |
| `GET /admin/policies`, `PUT /admin/policies/{alias}` | 2 |
| `GET /admin/usage?group_by=key,model,tag,day` | 2 |
| `GET /admin/jobs/{id}` | 2 |
| `GET /health/live`, `/health/ready` | 1 |
| `GET /metrics` (Prometheus) | 1 |

### 6.3 Routing engine
Ported from `Orco-ai/src/fused_flare/routing` and `models/fused_router.py`, then extended:

1. **Input building:** turn `messages` into router text. v1 uses the last user turn plus a
   truncated system prompt plus a summary of the turn count. Tool definitions add features
   (`has_tools`, `n_tools`, `json_mode`). Input token count comes from a tokenizer estimate.
2. **Embedding:** `all-MiniLM-L6-v2` (384-d) exported to **ONNX** and run with onnxruntime on CPU.
   Target ≤ 5 ms p50 for 512 tokens on one vCPU. LRU-cached by hash.
3. **Predictor:** FusedRouter `h(x) ⊙ v'(m)` heads for `p̂(correct)` and `L̂(tokens)`. Weights exported
   to `.npz` and run with **numpy**, so serving needs no torch.
4. **Resource model:** per-model latency regression (raw, log or isotonic variants, as in Orco-ai) and cost
   estimator using live prices.
5. **Selection:** τ-filter → Pareto(T̂, Ĉ[, 1−p̂]) → policy. Add hard constraints
   (`max_cost_usd`, `max_latency_ms`, context window ≥ input + max_tokens, capability
   match: tools, JSON mode, vision).
6. **Uncertainty guard (new):** if max p̂ < τ, or the query embedding is out of distribution
   (distance to the training set > threshold), or the router has too little data for this tenant,
   escalate to the tenant's `escalation_model`. Log `fallback_reason`.
7. **Stickiness (new):** `sticky_key` pins the model for N minutes, so multi-turn and agent loops
   stay on one model unless it fails.
8. **Output:** a ranked candidate list (selected first, then the rest of the Pareto set, then the remaining eligible models),
   used by the executor for fallback.

**Router quality plan (the biggest product risk)**
The research router was trained on about 200 benchmark queries (GSM8K, MMLU, ARC-Easy, MBPP) × 7 models.
Real startup traffic (chat, RAG, extraction) differs. Mitigation in layers:
| Layer | Phase | Description |
|---|---|---|
| L0: safe default | 1 | Uncertainty guard plus escalation. Launch "efficient" mode first, because latency and cost predictions transfer better than accuracy predictions |
| L1: general pre-training | 1–2 | Re-train on public preference or quality data (e.g. Chatbot-Arena-style pairwise data, open routing datasets) plus our own multi-domain profiling across the v1 model pool. Target ≥ 5k prompts across ≥ 8 task types |
| L2: per-tenant calibration | 2 | Recalibrate latency coefficients from the tenant's real `/execute` actuals (cheap, high value) |
| L3: per-tenant adaptation | 3 | Learn from feedback, implicit signals (retry or regenerate rates) and LLM-judge sampling on about 1% of traffic. Fine-tune tenant-specific query-tower offsets or model rows. Bandit-style exploration with a capped budget |
| L4: shadow evaluation | 2 | "Shadow mode": route as usual but also predict, then report what Switchyard *would* have saved. This is the main sales tool before a customer trusts routing |

### 6.4 Execution layer
- **Recommended:** use **LiteLLM (Python SDK)** as the provider-call library inside our
  executor. It already handles 100+ providers, streaming formats, tool calls and token usage.
  We own everything around it (routing, fallback order, metering, auth).
  - Alternative: port Orco-ai's own adapters (`inference/openai_compatible.py`, `gemini.py`, …).
    This gives more control, but much more maintenance. **Decision needed (see §15).**
- Fully **async** (httpx/asyncio). No sync handlers in the hot path.
- Per-attempt timeout (connect 5 s, first-token 30 s by default, total configurable).
- **Retry policy:** at most one retry on the same model for network errors or 5xx with jitter, then **fall
  back to the next ranked candidate**. 429 goes straight to fallback and honours `retry-after` for the
  circuit breaker.
- **Circuit breaker** per (provider, model): open after N failures in a window, half-open probe.
  Open models are removed from the candidate set before routing.
- **Streaming fallback:** fallback is only possible **before the first token is sent**.
  After the first byte, an error is returned to the client inside the stream (documented).
- Token accounting: provider-reported usage first, tokenizer estimate as backup (flagged).
- Actual cost is computed from real usage and the current price table.

### 6.5 Model registry and pricing
- Ship a curated default registry for v1 (see §6.6) with prices, context windows and
  capabilities (tools, JSON, vision, reasoning).
- Price sync job: daily refresh from provider price pages or catalogs (e.g. the OpenRouter models
  API) with `price_source` and `price_date` tracked, as in Orco-ai. Manual override per tenant
  (negotiated or enterprise prices).
- Custom models: any OpenAI-compatible endpoint (vLLM, TGI, Ollama, Together, Fireworks…)
  registered with a price (or a $/hr cost model for self-hosted) and then cold-started.

### 6.6 v1 model pool (initial target, final list decided at build time)
Two or three tiers per major provider, so routing has real choice:
| Tier | Purpose | Example candidates (current-generation equivalents) |
|---|---|---|
| Frontier | Hardest queries, escalation target | OpenAI flagship, Anthropic Opus/Sonnet class, Gemini Pro |
| Mid | Most quality-sensitive traffic | GPT mini class, Claude Haiku/Sonnet class, Gemini Flash, Mistral Medium/Large |
| Small/fast | High-volume simple traffic | Gemini Flash-Lite, Groq-hosted open models, small Mistral, Llama-class 8B |
| Open/self-host | Data-sensitive or cost floor | Llama / Qwen / Mistral via vLLM or Ollama |

Each model in the default pool must be **profiled** (accuracy and length labels on the
multi-domain set) before it ships as routable. Unprofiled models can only be pinned.

### 6.7 Auth, tenancy, limits and budgets
- **Gateway API keys:** `sy-live-…` / `sy-test-…`. Stored as hashes (argon2/sha256 with a pepper), shown once.
- Scopes: `inference`, `route_only`, `admin`.
- **Tenancy model:** Organisation → Projects → API keys. Usage rolls up at each level.
- **Rate limits:** requests/min and tokens/min per key (token bucket, Redis in multi-node mode,
  in-memory on a single node).
- **Budgets:** monthly USD cap per key or project. Soft limit (alert at 80%) and hard limit (reject with
  402 or downgrade to `efficient`, as configured).
- **BYOK:** provider keys encrypted at rest (AES-GCM with a KMS-managed or env master key), never logged,
  never returned by the API.
- **Managed keys (hosted only, Phase 3):** we hold the provider accounts and bill the
  pass-through cost plus margin.

### 6.8 Observability and analytics
- **Prometheus metrics:** request count by model, policy and status; route latency histogram; upstream
  latency and TTFT; fallback rate by reason; circuit breaker state; tokens in/out; cost actual vs
  predicted; savings vs baseline.
- **OpenTelemetry tracing:** spans for auth → route → each upstream attempt → stream.
- **Request log** (Postgres): one row per request (schema in §8). Prompt and response bodies are
  **opt-in** (off by default in hosted mode, configurable when self-hosted).
- **Dashboard** (Next.js, built from Orco-ai's `frontend/` pages):
  - Overview: spend, savings vs baseline, requests, p50/p95 latency, error and fallback rate.
  - Routing: model mix over time, per-policy breakdown, top tags.
  - Request explorer: search a request and see the candidate table, Pareto scatter (reuse the
    Orco-ai inspector) and predicted vs actual values.
  - Prediction health: calibration of p̂, latency MAE, cost MAE per model (drift detection).
  - Keys, budgets, providers, models (admin).
- **Alerts** (Phase 2): budget thresholds, provider outage (circuit open), prediction drift.

### 6.9 Caching (Phase 2)
- Exact-match response cache (hash of model-agnostic request plus policy) with TTL, opt-in per key.
- Semantic cache (embedding similarity, reusing the router's MiniLM embedding) in Phase 3, opt-in.

### 6.10 Guardrails (Phase 3, optional)
- PII redaction before forwarding (regex plus a small NER model), per-project toggle.
- Request size limits, max_tokens ceilings per key.

---

## 7. Architecture

### 7.1 Services
| Component | Tech | Responsibility |
|---|---|---|
| `gateway` | Python 3.12, FastAPI, uvicorn (or granian), async | Public and admin API, auth, limits, routing, execution, streaming |
| `router-core` (library) | numpy, onnxruntime, tokenizers | Embedding, predictor, latency/cost, Pareto selection. **No torch** |
| `executor` (library) | LiteLLM SDK (or ported adapters), httpx | Provider calls, retries, breaker, usage |
| `worker` | Python, arq/RQ/Celery (decide), torch | Profiling, cold start, re-training, price sync, calibration, judge sampling |
| `trainer` (offline CLI) | torch, the Orco-ai training pipeline | Builds `router.npz` and calibration artifacts, versioned |
| `db` | Postgres (SQLite for single-node) | Tenants, keys, providers, models, request log, usage ledger, jobs |
| `cache` | Redis (optional) | Rate limits, breaker state, sticky routes, response cache |
| `dashboard` | Next.js + TS + Tailwind (from Orco-ai `frontend/`) | Customer UI |
| `artifact store` | Local disk / S3-compatible | Versioned router artifacts per global or tenant model |

### 7.2 Request lifecycle (hot path)
1. Parse the OpenAI request and validate it (pydantic).
2. Auth: key hash lookup (cached) → tenant, project, scopes.
3. Rate limit and budget pre-check (predicted cost is checked after routing).
4. Build the candidate set: tenant pool ∩ providers with keys ∩ breaker-closed ∩ capability and context match.
5. Route (target **p95 ≤ 15 ms** including embedding) → ranked list plus predictions.
6. Execute the first candidate. Stream chunks straight through (no buffering), with fallback rules from §6.4.
7. Write the request log row and usage ledger entry asynchronously (fire-and-forget queue, never
   blocks the response).
8. Emit metrics and trace.

### 7.3 Artifact versioning
- `router-artifacts/<version>/` contains `encoder.onnx`, `router.npz`, `preprocessor.json`,
  `latency.json`, `normalizer.json`, `routing_params.json`, `model_index.json`, `manifest.json`
  (training data hash, git sha, metrics).
- The gateway loads by version and hot-swaps on a SIGHUP or admin call. Tenants can pin a version.
- Every request log row records `router_version`.

### 7.4 Deployment targets
- **Self-host single node:** one container, SQLite, in-memory everything.
- **Self-host production:** docker-compose / Helm with Postgres, Redis, gateway ×N, worker ×1,
  Prometheus/Grafana.
- **Hosted SaaS:** Fly.io / Railway / AWS ECS to start (decide). Multi-region later. Gateway is
  stateless and scales horizontally.

---

## 8. Data model (initial)

```text
organizations(id, name, plan, created_at)
projects(id, org_id, name, default_policy, escalation_model, baseline_model, log_bodies bool)
api_keys(id, project_id, prefix, hash, scopes[], rpm, tpm, monthly_budget_usd, budget_action,
         created_at, revoked_at, last_used_at)
provider_credentials(id, org_id, provider, encrypted_secret, base_url, created_at)
models(id, org_id NULL=global, model_id, provider, provider_model, price_in, price_out,
       price_source, price_date, context_window, capabilities[], routable bool,
       registry_index, router_version, created_at)
policies(id, project_id, alias, policy, accuracy_threshold, candidates[], exclude[],
         max_cost_usd, max_latency_ms, fallback)
requests(id, project_id, api_key_id, created_at, policy, requested_model, selected_model,
         router_version, route_ms, predicted_accuracy, predicted_output_tokens,
         predicted_latency_ms, predicted_cost_usd, baseline_cost_usd,
         actual_input_tokens, actual_output_tokens, actual_latency_ms, ttft_ms,
         actual_cost_usd, status, error_type, fallback_chain jsonb, tags jsonb,
         candidates jsonb NULL (only if explain/logging), stream bool)
request_bodies(request_id, prompt jsonb, response jsonb)   -- opt-in only, TTL-pruned
feedback(id, request_id, score, source: user|judge|implicit, comment, created_at)
usage_daily(project_id, api_key_id, model_id, day, requests, tokens_in, tokens_out,
            cost_usd, baseline_cost_usd)
jobs(id, kind, status, payload jsonb, result jsonb, error, created_at, finished_at)
```

---

## 9. What we port from Orco-ai (and what we leave)

| Orco-ai path | Action | Notes |
|---|---|---|
| `src/fused_flare/routing/{router,strategies,pareto}.py` | **Port**, then refactor to numpy-only | Core IP. Keep `Decision`, `Normalizer`, `RoutingParams` semantics |
| `src/fused_flare/models/fused_router.py` | Port to **training** side; add numpy inference export | `predict_all` → `.npz` matmuls |
| `src/fused_flare/resource/{latency_predictor,cost_estimator}.py` | **Port** | Add input-token (prefill) term to latency as an option |
| `src/fused_flare/features/{embeddings,preprocessing,query_features,model_features}.py` | **Port**, swap to ONNX encoder | Keep the hash cache |
| `src/fused_flare/training/*` | Port to `trainer/` | Not imported by the gateway |
| `src/fused_flare/profiling/*` | Port to `worker/` | Evaluators reused for multi-domain profiling; the MBPP sandbox needs a container before running untrusted code |
| `src/fused_flare/evaluation/*` | Keep in Orco-ai; port `metrics.py` only | Used for offline router regression tests |
| `src/fused_flare/inference/*` | Reference only (if using LiteLLM) or port | `FailureType` / `classify_http` ideas reused |
| `src/fused_flare/api/*` | **Rewrite** | Research endpoints (`/experiments`, `/training/report`, mock flag) do not ship |
| `src/fused_flare/core/{registry,schema,ratelimit,config}.py` | Port and extend | Registry grows into a DB-backed model table |
| `frontend/app/inspector` | Port to the dashboard request explorer | Pareto scatter and candidate table |
| `frontend/app/{research,routellm}` | Leave | Research only |
| `legacy/`, `notebooks/`, `docs/paper/`, `mlruns/` | Leave | |
| `artifacts/` | Do **not** ship as-is | Re-train on the multi-domain set first |

---

## 10. Non-functional requirements

| Category | Target |
|---|---|
| Routing overhead | p50 ≤ 8 ms, p95 ≤ 15 ms (embedding + predict + select) on 1 vCPU |
| Gateway overhead (excl. upstream) | p95 ≤ 30 ms non-streaming, TTFT overhead ≤ 20 ms streaming |
| Throughput | ≥ 300 RPS per 2-vCPU instance (routing plus proxy, upstream mocked) |
| Availability (hosted) | 99.9% monthly for the gateway itself |
| Memory | ≤ 600 MB RSS per gateway process |
| Image size | ≤ 500 MB (no torch, CUDA or mlflow in the serve image) |
| Cold start | Container ready in ≤ 10 s |
| Data retention | Request metadata 90 days (configurable). Bodies opt-in, default 7 days |
| Security | All admin endpoints authenticated. Secrets encrypted at rest. TLS-only hosted. No prompts in logs by default |
| Compatibility | Passes the OpenAI Python and JS SDK test matrix for chat, stream, tools and JSON mode |

---

## 11. Security and compliance
- Threat model covers: key leakage, tenant isolation (row-level `org_id` checks everywhere, with tests),
  SSRF via custom `base_url` (allowlist schemes, block private IPs in hosted mode), prompt
  injection does not affect routing (the router is a classifier, not an LLM agent), log scrubbing.
- Dependency scanning (pip-audit, npm audit) and container scanning in CI.
- Hosted: SOC 2 readiness in Phase 3 (audit logs, access reviews). DPA template. EU data
  residency option later.
- Open-source license decision for the self-host edition (see §15).

---

## 12. Phased roadmap

### Phase 0: Foundations (week 0–1)
- [ ] Repo scaffold: `gateway/`, `router_core/`, `executor/`, `worker/`, `trainer/`, `dashboard/`, `deploy/`
- [ ] Python tooling: uv, ruff, mypy, pytest. CI (GitHub Actions): lint, type check, test, image build
- [ ] Port router core from Orco-ai with its unit tests (`test_pareto`, `test_routing`, `test_cost`, `test_latency`)
- [ ] ONNX export of MiniLM, numpy predictor, **parity test** vs torch outputs (max abs diff < 1e-4)
- [ ] Benchmark harness for routing overhead

**Exit criteria:** `router_core.route(messages, policy)` returns identical decisions to Orco-ai
on the existing test split, runs without torch, p95 ≤ 15 ms.

### Phase 1: Drop-in gateway MVP (week 1–3)
- [ ] `POST /v1/chat/completions` (stream and non-stream), `GET /v1/models`, `POST /v1/route`
- [ ] Virtual policy models `switchyard/{acc,balance,efficient,auto}` plus pinned models
- [ ] `extra_body.switchyard` options (policy, τ, candidates, exclude, explain, fallback)
- [ ] Executor via LiteLLM (or adapters) with timeouts, retry, Pareto fallback, circuit breaker
- [ ] Capability and context-window filtering
- [ ] Uncertainty guard plus escalation model
- [ ] Static auth from `switchyard.yaml` / env (`SWITCHYARD_MASTER_KEY`, key list with rpm and budget)
- [ ] In-memory rate limiting. SQLite request log. Prometheus `/metrics`. Health endpoints
- [ ] Response headers (§5.3)
- [ ] Dockerfile (slim) plus `docker-compose.yml`. Pool auto-filtered by present provider keys
- [ ] Quickstart README: hosted and self-host in under 5 minutes, with Python and JS examples
- [ ] OpenAI SDK compatibility test suite (recorded or mocked upstreams)
- [ ] First re-trained router on a broader prompt set (L1 start), shipped as artifact `v0.1`

**Exit criteria:** a fresh user runs `docker run` with two provider keys, points the OpenAI SDK
at it, streams responses, sees routing headers, and a killed provider triggers fallback
with no client error.

### Phase 2: Production for real customers (week 4–8)
- [ ] Postgres schema (§8), migrations (Alembic), multi-node with Redis (limits, breaker, sticky)
- [ ] Orgs, projects and keys admin API. BYOK encrypted provider credentials
- [ ] Budgets (soft/hard, downgrade action). Usage ledger and `usage_daily` rollups
- [ ] Dashboard v1: overview and savings, routing mix, request explorer (inspector port), keys and budgets
- [ ] **Shadow mode** (predict-only savings report on pinned traffic)
- [ ] Per-tenant latency recalibration job from actuals (L2)
- [ ] `POST /v1/feedback`. `GET /v1/requests/{id}`
- [ ] Price sync job. Custom model registration plus cold-start jobs in the worker
- [ ] OpenTelemetry tracing. Grafana dashboard JSON. Alerting hooks (email or webhook)
- [ ] Exact-match response cache (opt-in)
- [ ] Helm chart. Load test to NFR targets. Security review of tenant isolation
- [ ] Multi-domain profiling of the v1 pool (≥ 5k prompts, ≥ 8 task types) → router `v1.0`

**Exit criteria:** 3–5 design-partner startups running real traffic. Measured savings and
quality reported from their traffic (shadow or live), with no Sev-1 incidents for 2 weeks.

### Phase 3: Moat and scale (month 3–6)
- [ ] Per-tenant adaptation (L3): feedback, implicit signals, LLM-judge sampling, bandit exploration
- [ ] Semantic cache. PII redaction guardrail
- [ ] Anthropic Messages-compatible endpoint
- [ ] Managed keys plus usage-based billing (Stripe) for hosted
- [ ] Multi-region hosted. SOC 2 readiness
- [ ] Router marketplace idea: community-contributed model profiles

---

## 13. Success metrics

### Product
| Metric | Target (Phase 2 exit) |
|---|---|
| Time to first routed request | < 5 min (median, new signups) |
| Cost reduction vs customer baseline | ≥ 30% at ≤ 1 pt quality drop (measured on their traffic) |
| Fallback success rate (provider error → successful response) | ≥ 99% |
| Routing overhead p95 | ≤ 15 ms |
| p̂ calibration (ECE) on tenant traffic | ≤ 0.08 |
| Latency prediction MAE | Reported per model; improves after L2 calibration |

### Business
- 5 design partners by the end of Phase 2. 3 converting to paid.
- Gateway-processed spend (GMV through the gateway) as the north-star volume metric.
- Net savings delivered to customers ($) as the headline marketing number.

---

## 14. Business model (draft)
| Plan | Price idea | Includes |
|---|---|---|
| Self-host OSS | Free | Gateway, routing with the default router, single node, community support |
| Hosted Starter | Free up to N requests/month | BYOK, dashboard, 7-day logs |
| Hosted Pro | % of savings delivered **or** flat fee plus per-1M-requests fee | Per-tenant calibration, budgets, alerts, 90-day logs |
| Enterprise | Annual | SSO, SLA, VPC deploy, custom routers, data residency |

"Pay a share of what we save you" is a strong wedge, but it needs trusted baseline accounting
(shadow mode and baseline_cost_usd are built for exactly this).

---

## 15. Open decisions
| # | Decision | Options | Recommendation |
|---|---|---|---|
| D1 | Execution layer | LiteLLM SDK vs ported Orco-ai adapters | **LiteLLM**: focus engineering on routing |
| D2 | Background jobs | arq (asyncio + Redis) vs Celery vs RQ | arq (lightweight, async-native) |
| D3 | Hosting provider for SaaS | Fly.io, Railway, AWS ECS, GCP Cloud Run | Fly.io or Cloud Run for speed. Revisit at scale |
| D4 | License for self-host | Apache-2.0, AGPL, BSL / open-core | Apache-2.0 core plus proprietary hosted features |
| D5 | Router training data | Public preference data vs own profiling vs both | Both. Own profiling is required for every shipped model |
| D6 | Pricing model | % savings vs flat plus usage | Test both with design partners |
| D7 | Product name and domain | "Switchyard" (working name) | Check trademark and domain before launch |
| D8 | Router text from multi-turn | Last user turn vs summarised context vs full truncated | Last user turn plus features for v1, then evaluate |

## 16. Risks and mitigations
| Risk | Impact | Likelihood | Mitigation |
|---|---|---|---|
| Router doesn't generalise beyond benchmarks | Quality drops, churn | High | Uncertainty guard, escalation, shadow mode, multi-domain training, per-tenant adaptation |
| Providers ship their own auto-routing | Commoditisation | Medium | Cross-provider neutrality, transparency, self-host, savings accounting |
| Price and model churn (new models monthly) | Stale router | High | Cold start pipeline, price sync, quick profiling jobs |
| Streaming fallback limits | Errors mid-stream | Medium | Fallback before first token. Breakers remove flaky models early |
| Trust and data concerns (prompts pass through us) | Slow sales | Medium | BYOK, no body logging by default, self-host option |
| Gateway becomes the SPOF | Outage blast radius | Medium | Stateless horizontal scaling, multi-region, client-side fallback guide |
| Latency overhead perceived as a cost | Adoption friction | Low | ≤ 15 ms routing, published benchmarks, headers show route_ms |

## 17. Testing strategy
- **Unit:** router core (ported Orco-ai tests), selection constraints, breaker, budgets, auth.
- **Parity:** ONNX/numpy vs torch predictions. Decisions identical on reference splits.
- **Contract:** OpenAI SDK (Python and JS) against the gateway with mocked upstreams (chat, stream,
  tools, JSON mode, errors).
- **Fault injection:** upstream 429, 500, timeout, mid-stream disconnect → expected fallback
  behaviour.
- **Router regression:** each new router artifact is evaluated on a frozen multi-domain test set
  (accuracy-at-cost curves, IGD, calibration). Ship only if it is no worse than the current one beyond the CI threshold.
- **Load:** k6/Locust to the NFR targets with mocked upstreams.
- **Tenant isolation:** automated tests that every query is scoped by `org_id`.

## 18. Proposed repository layout
```
switchyard/
├── project-scope.md          ← this file
├── README.md
├── pyproject.toml            (uv workspace)
├── gateway/                  FastAPI app: public + admin API, auth, limits, streaming
├── router_core/              numpy/onnx routing library (no torch)
├── executor/                 provider calls, retries, breaker, usage
├── worker/                   jobs: profiling, cold start, calibration, price sync, judge
├── trainer/                  offline training → versioned artifacts
├── dashboard/                Next.js customer UI
├── deploy/                   Dockerfile, docker-compose.yml, helm/, grafana/
├── configs/                  default registry, policies, switchyard.example.yaml
├── artifacts/                (gitignored) router artifact versions
└── tests/                    unit, contract, fault, load, router-regression
```

## 19. Immediate next steps
1. Confirm D1 (LiteLLM) and D7 (name).
2. Phase 0 scaffold plus router-core port with parity tests.
3. Define the multi-domain profiling set and v1 model pool. Start profiling (it is the longest
   lead-time item).
4. Recruit 3–5 design partners for shadow-mode trials.
