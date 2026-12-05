# Routy

**An OpenAI-compatible inference gateway for many LLM providers.** Point any OpenAI SDK at Routy
and call models from OpenAI, NVIDIA NIM, Google Gemini, Anthropic, Groq or any OpenAI-compatible
endpoint (vLLM, TGI, Together, Fireworks, Ollama and others) through one API with one key.
Routy adds retries, fallback, deadlines, authentication, rate limits and telemetry persisted to a
database (latency, time to first token, provider-reported tokens, and cost estimated from
versioned pricing), and ships a dashboard that reads that telemetry.

This is **Phase 1**: static routing (you choose the model, or an alias, plus fallbacks). The routing
layer is an interface built so Phase 2 can drop in the learned Fused MF + FLARE router from
`../Orco-ai` without changing the API (see [docs/architecture.md](docs/architecture.md)).

> Status: every provider integration is implemented and covered by mocked integration tests.
> **NVIDIA NIM, Gemini and Groq are verified against their live APIs**. OpenAI and Anthropic are
> mock-verified only (no keys were available). Run `pytest -m live` to check them. Details are in
> the [Phase 1 report](docs/phase-1-report.md).

---

## 1. What Routy does

| | |
|---|---|
| API | `POST /v1/chat/completions` (incl. SSE streaming), `POST /v1/completions`, `GET /v1/models` |
| Providers | `openai`, `nvidia_nim`, `gemini` (native API), `anthropic` (native Messages API), `groq`, `openai_compatible` (custom) |
| Reliability | per-attempt timeouts, request deadline, retries with exponential backoff + full jitter, `Retry-After` honoured, retry budget, fallback chain without loops, total-attempt cap |
| Honesty | unknown or unsupported parameters return a 400 (never silently ignored); token counts come only from the provider; cost only from configured, sourced, versioned prices; otherwise reported as *unavailable* |
| Security | gateway API keys (SHA-256, constant-time), separate admin key, per-key rate limits, request-size limit, SSRF protection for custom endpoints, secrets redacted from errors and logs, prompt logging off by default |
| Observability | structured JSON logs with request IDs, Prometheus `/metrics`, telemetry in SQLite/Postgres via Alembic migrations, `/admin/telemetry/*`, Next.js dashboard |

## 2. Architecture overview

```
client (OpenAI SDK)                                   dashboard (Next.js)
   │  Bearer ROUTY_API_KEY                               │ server-side proxy, admin key
   ▼                                                     ▼
┌──────────────────────────── FastAPI app ─────────────────────────────┐
│ RequestId → BodySizeLimit → auth + rate limit → request validation    │
│        │                                                              │
│        ▼                                                              │
│  Gateway.infer ──► Router (StaticRouter; Phase 2: FLARE) ──► decision │
│        │              primary + fallbacks + reason + skipped          │
│        ▼                                                              │
│  Executor: deadline · retries/backoff · retry budget · fallback       │
│        │                                                              │
│        ▼                                                              │
│  Provider adapters (one HTTP attempt each, translate to/from OpenAI)  │
│   openai · nvidia_nim · groq · openai_compatible · gemini · anthropic │
│        │                                                              │
│  normalize response / SSE ──► client                                  │
│  TelemetryCollector (async queue, batched) ──► DB  ·  Prometheus      │
└───────────────────────────────────────────────────────────────────────┘
```

Details: [docs/architecture.md](docs/architecture.md) · API reference: [docs/api.md](docs/api.md).

## 3. Installation

Requirements: Python 3.11+ (3.12 recommended), [uv](https://docs.astral.sh/uv/) (or pip), and
Node 20+ for the dashboard.

```bash
uv sync                      # creates .venv with runtime + dev dependencies
# or: python -m venv .venv && .venv/bin/pip install -e ".[postgres]"
```

Docker: `docker compose up --build` (see [Docker](#docker)).

## 4. Environment setup

```bash
cp .env.example .env
```

Set at least the two gateway keys and one provider key:

```env
ROUTY_API_KEY=a-long-random-inference-key
ROUTY_ADMIN_API_KEY=a-different-long-random-admin-key
NVIDIA_NIM_API_KEY=nvapi-...
GEMINI_API_KEY=...
```

Every variable is documented in [docs/configuration.md](docs/configuration.md). A model is served
only if its provider has a key, so providers without keys are simply unavailable.

## 5. Starting the gateway

```bash
uv run routy check-config          # validate settings + configs/routy.yaml
uv run routy serve --port 8000     # migrations run automatically (ROUTY_AUTO_MIGRATE=true)
curl localhost:8000/health         # {"status":"ok"}
curl localhost:8000/ready          # 200 when DB is up and >=1 model is available
```

`uv run routy migrate` applies migrations explicitly (use it with `ROUTY_AUTO_MIGRATE=false`).

## 6. Registering providers

Providers live in `configs/routy.yaml`. Secrets never do: each provider names the env var that
holds its key.

```yaml
providers:
  - id: nvidia_nim
    type: nvidia_nim                    # default base URL + NVIDIA_NIM_API_KEY
  - id: my-vllm
    type: openai_compatible
    base_url: https://vllm.internal.example.com/v1
    api_key_env: MY_VLLM_KEY            # optional; omit for keyless endpoints
    timeout: 60
    unsupported_params: reject          # or "drop" (dropped params are reported in a header)
```

At runtime an admin can add an OpenAI-compatible endpoint (public HTTPS only, SSRF-checked):

```bash
curl -X POST localhost:8000/admin/providers -H "Authorization: Bearer $ROUTY_ADMIN_API_KEY" \
  -H "content-type: application/json" \
  -d '{"id":"together","base_url":"https://api.together.xyz/v1","api_key_env":"TOGETHER_API_KEY"}'
```

See [docs/providers.md](docs/providers.md) for each provider's parameters and limitations.

## 7. Configuring models

```yaml
models:
  - id: nvidia/nemotron-3.5-lightning   # the name clients send
    provider: nvidia_nim
    provider_model_id: nvidia/nemotron-3.5-lightning-30b-a3b
    capabilities: {chat: true, streaming: true, tools: false, vision: false}
    fallbacks: [openai/gpt-4.1-mini, groq/gpt-oss-20b]
    pricing:                            # USD per 1M tokens, versioned; OMIT if you have no sourced price
      - input_per_1m_tokens: 0.00       # placeholder: copy the figure from the provider's price page
        output_per_1m_tokens: 0.00
        effective_from: 2026-11-25
        source: https://provider.example.com/pricing
        notional: false                 # true = reference/list price, not your contract price
aliases:
  fast: {model: groq/gpt-oss-20b, fallbacks: [gemini/gemini-3.1-flash-lite]}
```

Admin API: `POST /admin/models`, `PATCH /admin/models/{id}` (`{"enabled": false}`),
`POST /admin/pricing/{id}` (adds a new price version; history is append-only). Admin changes are
stored in the database and survive restarts; the YAML file is the seed.

## 8. Making inference requests

```python
from openai import OpenAI

client = OpenAI(api_key="your-routy-api-key", base_url="http://localhost:8000/v1")

response = client.chat.completions.create(
    model="nvidia/nemotron-3.5-lightning",
    messages=[{"role": "user", "content": "Explain distributed systems."}],
)
print(response.choices[0].message.content)
```

```typescript
import OpenAI from "openai";

const client = new OpenAI({ apiKey: process.env.ROUTY_API_KEY, baseURL: "http://localhost:8000/v1" });

const response = await client.chat.completions.create({
  model: "nvidia/nemotron-3.5-lightning",
  messages: [{ role: "user", content: "Explain distributed systems." }],
});
console.log(response.choices[0].message.content);
```

```bash
curl localhost:8000/v1/chat/completions -H "Authorization: Bearer $ROUTY_API_KEY" \
  -H "content-type: application/json" \
  -d '{"model":"gemini/gemini-2.5-flash","messages":[{"role":"user","content":"Hello"}]}'
```

Every response carries `x-request-id`, `x-routy-model`, `x-routy-provider`, `x-routy-fallback`
and `x-routy-retries`. The response `model` field is always the Routy model id that answered.
More: [examples/](examples/).

## 9. Streaming

```python
stream = client.chat.completions.create(
    model="anthropic/claude-sonnet-5-5",
    messages=[{"role": "user", "content": "Write a haiku about routers."}],
    stream=True,
    stream_options={"include_usage": True},   # final chunk carries provider-reported usage
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

Every provider's stream is translated to OpenAI `chat.completion.chunk` SSE ending in
`data: [DONE]`. Retries and fallback happen **only before the first token**. After that the
response is committed, and an upstream failure is sent as a final `error` event in the stream.

## 10. Configuring fallback models

Fallback candidates come from, in order of precedence: the request (`routy.fallback_models`), the
alias's `fallbacks`, then the model's `fallbacks`. They are deduplicated, unavailable or incapable
candidates are skipped (and recorded), and the list is capped by `fallback.max_fallbacks`.

```python
client.chat.completions.create(
    model="nvidia/nemotron-3.5-lightning",
    messages=[...],
    extra_body={"routy": {"fallback_models": ["groq/gpt-oss-20b"], "timeout": 20, "tags": {"team": "search"}}},
)
# disable fallback for one request: extra_body={"routy": {"fallback": False}}
```

Only transient errors trigger a fallback: rate limits, timeouts, network errors, 5xx and protocol
errors, plus model-not-found or configuration errors at the provider. Invalid requests,
authentication failures and content filtering are returned directly, never retried and never
sent to a fallback.

## 11. Viewing telemetry

* **Dashboard:** `cd dashboard && cp .env.local.example .env.local` (set `ROUTY_URL` and
  `ROUTY_ADMIN_API_KEY`), then `npm install && npm run dev` and open http://localhost:3000. It
  has four pages: Overview, Requests (with per-attempt routing traces), Models (pricing and
  provenance) and Providers (key status and health check). The admin key stays on the Next.js
  server.
* **API:** `GET /admin/telemetry/summary?window_hours=24` and `GET /admin/telemetry/requests?limit=50`.
* **Prometheus:** `GET /metrics` (admin key, or `ROUTY_METRICS_PUBLIC=true`).
* **Database:** `inference_requests`, `routing_executions` and `request_bodies` (only with
  `ROUTY_LOG_PROMPTS=true`).

Tokens are counted only when the provider reports them, and cost only when the model has a price
effective at the request time. Everything else shows as *unavailable*, never as zero.

## 12. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `404 model_not_found` "not currently available" | The model's provider has no API key (check `GET /admin/providers`, field `api_key_configured`) or the model is disabled. |
| `400 unsupported_parameter` | The parameter is unknown, or the target provider cannot honour it (e.g. `temperature` on Anthropic API version `2026-10-21`, `tools` on Gemini). Remove it, or set `unsupported_params: drop` on the provider. |
| `502 provider_authentication_failed` | The provider rejected its key. Fix the env var and restart. |
| `429` with `Retry-After` | Either Routy's per-key limit (`code: rate_limit_exceeded`) or the provider's limit after retries and fallbacks were exhausted (`code: upstream_rate_limit`). |
| `504 upstream_timeout` | Raise `ROUTY_DEFAULT_TIMEOUT` / `ROUTY_REQUEST_DEADLINE` or `routy.timeout`. |
| `503` from `/ready` | The DB is unreachable, or no model is available (no provider keys set). |
| Custom endpoint rejected (`base_url not allowed`) | Private, loopback or metadata addresses are blocked. For a trusted internal endpoint set `allow_private_network: true` on that provider **in the YAML file** (it cannot be set via the admin API). |
| Dashboard shows "ROUTY_ADMIN_API_KEY is not set" | Set it in `dashboard/.env.local`, not as `NEXT_PUBLIC_*`. |

---

## Docker

```bash
cp .env.example .env               # fill in keys; use ROUTY_ENV=production with keys >= 16 chars
docker compose up --build          # gateway on :8000, SQLite on a named volume
docker compose --profile dashboard up --build   # + dashboard on :3000
DATABASE_URL=postgresql+psycopg://routy:routy@postgres:5432/routy \
  docker compose --profile postgres up --build  # Postgres instead of SQLite
```

The image runs as a non-root user and applies migrations at startup. `configs/` is mounted
read-only, so editing the YAML only needs a restart.

## Tests

```bash
uv run pytest                 # unit + integration + e2e; no API keys or network needed
uv run pytest -m live -s      # opt-in: real provider calls (costs a few tokens; skips missing keys)
uv run ruff check src tests && uv run mypy src
```

The standard suite mocks every upstream (`httpx.MockTransport`). It also runs the official
`openai` SDK against the app and starts real uvicorn servers to check SSE flushing and
client-disconnect handling.

## Repository layout

```
src/routy/
  api/            routes (chat, models, health, admin), auth deps, streaming response
  config/         Settings (env), YAML loader
  core/           errors, validation, security (keys, rate limit, SSRF), middleware, logging, normalizer
  providers/      base + openai, nvidia_nim, groq, openai_compatible, gemini, anthropic
  registry/       config schemas, model registry
  routing/        BaseRouter, StaticRouter, Phase 2 interfaces
  resilience/     retry policy + budget, deadline, executor (retries + fallback)
  telemetry/      metrics, collector, cost, record
  db/             ORM models, engine, repository
  gateway.py      orchestration      main.py  app factory      cli.py  `routy` command
migrations/       Alembic          configs/routy.yaml          dashboard/  Next.js
tests/            unit · integration · e2e · live           docs/  examples/
```

## Documentation

[Architecture](docs/architecture.md) · [API](docs/api.md) · [Providers](docs/providers.md) ·
[Configuration](docs/configuration.md) · [Security](docs/security.md) ·
[Phase 1 report](docs/phase-1-report.md)
