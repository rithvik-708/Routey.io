# Configuration

Two layers:

1. **Environment variables** (or `.env` in the working directory) hold secrets and process
   settings, validated by `routy.config.settings.Settings` at startup.
2. **`configs/routy.yaml`** (path: `ROUTY_CONFIG`) holds providers, models, prices, aliases and the
   fallback policy, validated by `routy.registry.schemas.RoutyConfig`, including cross-references.

`uv run routy check-config` validates both and exits.

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `ROUTY_ENV` | `development` | `development`, `test` or `production`. Production requires every gateway key to be ≥ 16 characters and forbids `ROUTY_ALLOW_PRIVATE_ENDPOINTS`. |
| `ROUTY_API_KEY` | (required) | Inference key for `/v1/*`. |
| `ROUTY_API_KEYS` | | Extra inference keys, comma separated. |
| `ROUTY_ADMIN_API_KEY` | (required) | Admin key for `/admin/*` and `/metrics`. Must differ from every inference key. |
| `OPENAI_API_KEY` | | OpenAI. |
| `NVIDIA_NIM_API_KEY` | | NVIDIA NIM (aliases: `NVIDIA_API_KEY`, `NIM_API`, `NIM_API_KEY`). |
| `GEMINI_API_KEY` | | Gemini (alias: `GOOGLE_API_KEY`). |
| `ANTHROPIC_API_KEY` | | Anthropic. |
| `GROQ_API_KEY` | | Groq (alias: `GROQ_API`). |
| *custom* | | Any name referenced by a provider's `api_key_env`. |
| `ROUTY_CONFIG` | `configs/routy.yaml` | YAML config path. |
| `DATABASE_URL` | `sqlite:///./data/routy.db` | Any SQLAlchemy URL; Postgres: `postgresql+psycopg://user:pass@host/db` (install the `postgres` extra). |
| `ROUTY_AUTO_MIGRATE` | `true` | Run `alembic upgrade head` at startup. |
| `ROUTY_HOME` | (auto) | Directory containing `alembic.ini` and `migrations/` (set to `/app` in Docker). |
| `ROUTY_DEFAULT_TIMEOUT` | `30` | Seconds per upstream attempt (a provider's `timeout` overrides it). |
| `ROUTY_REQUEST_DEADLINE` | `120` | Seconds for the whole request, including retries and fallbacks. `routy.timeout` can shorten it per request. |
| `ROUTY_MAX_RETRIES` | `2` | Retries per candidate model for transient errors. |
| `ROUTY_MAX_TOTAL_ATTEMPTS` | `6` | Hard cap on upstream attempts per request across all candidates. |
| `ROUTY_RETRY_BASE_DELAY` | `0.25` | Backoff base (s): `uniform(0, min(max, base·2^n))`. |
| `ROUTY_RETRY_MAX_DELAY` | `4` | Backoff ceiling (s). |
| `ROUTY_MAX_RETRY_AFTER` | `10` | Longest upstream `Retry-After` honoured; longer → go straight to the next fallback. |
| `ROUTY_RETRY_BUDGET_RATIO` | `0.2` | Retries allowed per request in a sliding 10 s window (prevents retry storms). |
| `ROUTY_RETRY_BUDGET_MIN` | `10` | Retries always allowed per window. |
| `ROUTY_ENABLE_TELEMETRY` | `true` | Persist per-request telemetry. |
| `ROUTY_LOG_PROMPTS` | `false` | Opt-in: store request/response bodies in `request_bodies`. |
| `ROUTY_TELEMETRY_QUEUE_SIZE` | `10000` | In-memory queue; when full, records are dropped and counted (`routy_telemetry_dropped_total`). |
| `ROUTY_PERCENTILE_SAMPLE_LIMIT` | `5000` | Most recent samples used for p50/p95 in the summary. |
| `ROUTY_RATE_LIMIT_RPM` | `600` | Requests per minute per inference key (token bucket); `0` disables. |
| `ROUTY_MAX_REQUEST_BYTES` | `4194304` | Max request body (413 beyond). |
| `ROUTY_ALLOW_PRIVATE_ENDPOINTS` | `false` | Development only: allow private addresses for all custom endpoints. Prefer per-provider `allow_private_network`. |
| `ROUTY_METRICS_PUBLIC` | `false` | Serve `/metrics` without the admin key. |
| `ROUTY_CORS_ORIGINS` | | Comma-separated origins; empty = CORS disabled. |
| `ROUTY_LOG_LEVEL` | `INFO` | |
| `ROUTY_LOG_FORMAT` | `json` | `json` or `text`. |

Dashboard (`dashboard/.env.local`, server-side only): `ROUTY_URL`, `ROUTY_ADMIN_API_KEY`.
Live tests: `ROUTY_LIVE_MODEL_<PROVIDER>` overrides the model each live test uses.

## YAML reference

```yaml
providers:            # see providers.md
  - {id: groq, type: groq}

models:
  - id: groq/gpt-oss-20b            # [A-Za-z0-9._:/-], unique; this is what clients send
    provider: groq
    provider_model_id: openai/gpt-oss-20b
    enabled: true
    capabilities: {chat: true, completions: false, streaming: true, tools: false, vision: false}
    fallbacks: [gemini/gemini-3.1-flash-lite]   # must be registered models; never itself
    metadata: {context_window: 131072}          # optional: max_output_tokens, description
    pricing:                         # list of versions; a single mapping is also accepted
      - input_per_1m_tokens: 0.075
        output_per_1m_tokens: 0.30
        currency: USD
        effective_from: 2026-11-25   # the version effective at request time is used and snapshotted
        source: "groq:console.groq.com/docs/model/openai/gpt-oss-20b (via Orco-ai registry)"
        notional: false

aliases:                             # names clients can send instead of a model id
  fast: {model: groq/gpt-oss-20b, fallbacks: [gemini/gemini-3.1-flash-lite]}
  # or shorthand: fast: groq/gpt-oss-20b

fallback:
  enabled: true                      # global switch
  max_fallbacks: 3
  allow_request_override: true       # permit routy.fallback_models in requests
```

Validation at load and startup: unknown provider references, unknown fallbacks, alias collisions
with model ids, fallback cycles, self-fallback, `openai_compatible` without `base_url`,
`completions` capability on a provider that doesn't support it, and `tools` on Gemini.

### Pricing policy

Prices are never hard-coded in Python. Every shipped price in `configs/routy.yaml` carries its
`source` and `effective_from`. Prices taken from a reseller catalog instead of the provider are
marked `notional: true`. Models without a sourced price have no `pricing`, and their cost is
reported as unavailable. Add prices with `POST /admin/pricing/{model}` as a new version.
Existing versions are never edited, so historical cost stays reproducible, and each telemetry
row also stores the exact price it used.
