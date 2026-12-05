# API reference

Base URL: `http://<host>:8000`. Every response carries `x-request-id`. Errors always use the
OpenAI envelope:

```json
{"error": {"message": "…", "type": "invalid_request_error", "param": "temperature", "code": "unsupported_parameter"}}
```

## Authentication

| Endpoints | Header |
|---|---|
| `/v1/*` | `Authorization: Bearer <ROUTY_API_KEY or one of ROUTY_API_KEYS>` |
| `/admin/*`, `/metrics` | `Authorization: Bearer <ROUTY_ADMIN_API_KEY>` (`/metrics` is public if `ROUTY_METRICS_PUBLIC=true`) |
| `/health`, `/ready` | none |

The admin key is not accepted on `/v1/*` and the inference keys are not accepted on `/admin/*`.

## POST /v1/chat/completions

OpenAI Chat Completions request body. Accepted fields:

`model, messages, temperature, top_p, n, stream, stream_options, stop, max_tokens,
max_completion_tokens, presence_penalty, frequency_penalty, logit_bias, logprobs, top_logprobs,
seed, response_format, tools, tool_choice, parallel_tool_calls, functions, function_call, user,
metadata, store, service_tier, reasoning_effort, verbosity, modalities, audio, prediction,
web_search_options`, plus Routy's own `routy` object:

```json
"routy": {
  "fallback": true,                         // false disables fallback for this request
  "fallback_models": ["groq/gpt-oss-20b"],  // overrides alias/model fallbacks (if policy allows)
  "timeout": 20,                            // request deadline in seconds (≤ server deadline)
  "tags": {"team": "search"}                // stored with telemetry
}
```

Rules:

* An unknown field returns **400 `unsupported_parameter`**.
* A field the target provider cannot honour returns **400** (or is dropped and listed in
  `x-routy-ignored-params` if the provider uses `unsupported_params: drop`). During fallback, a
  candidate that cannot honour the request is skipped and recorded.
* `user`, `metadata`, `store` and `service_tier` are bookkeeping fields. If a provider has no
  equivalent they are dropped and listed in `x-routy-ignored-params`.
* `model` may be a model id (`provider/name`) or an alias from `GET /v1/models`.

Response: an OpenAI `chat.completion` with `id = "chatcmpl-<request id>"` and `model` set to the
Routy model id that answered (the fallback model if a fallback was used). `usage` is present only
when the provider reported it.

Response headers:

| Header | Meaning |
|---|---|
| `x-routy-model` / `x-routy-provider` | the model/provider that answered |
| `x-routy-routing-strategy` | `static` in Phase 1 |
| `x-routy-fallback` | `1` if a fallback answered |
| `x-routy-retries` | number of retries performed |
| `x-routy-ignored-params` | params dropped (no-op or `drop` policy) |
| `x-routy-request-id` | same as `x-request-id` |

### Streaming

With `"stream": true` the response is `text/event-stream`: `data: {chat.completion.chunk}` events
ending with `data: [DONE]`. With `stream_options.include_usage` a final chunk with `choices: []`
carries `usage`, if the provider reported it. The response is committed after the first upstream
event. A later failure is delivered as:

```
data: {"error": {"message": "…", "type": "server_error", "code": "upstream_network"}}
data: [DONE]
```

## POST /v1/completions

Legacy text completions (`prompt`, `suffix`, `echo`, `best_of`, … plus `routy`). Only models whose
provider supports it (`openai`, `openai_compatible`) and whose config has
`capabilities.completions: true`. Other models return 400 `unsupported_operation`.

## GET /v1/models · GET /v1/models/{id}

Lists models that are enabled **and** whose provider is configured, plus aliases that resolve to
one of them:

```json
{"object": "list", "data": [
  {"id": "nvidia/nemotron-3.5-lightning", "object": "model", "created": 0, "owned_by": "nvidia_nim",
   "routy": {"provider": "nvidia_nim", "capabilities": {...}, "context_window": null, "max_output_tokens": null}},
  {"id": "fast", "object": "model", "created": 0, "owned_by": "routy", "routy": {"alias_for": "groq/gpt-oss-20b"}}
]}
```

## GET /health · GET /ready · GET /metrics

* `/health` → `{"status": "ok", "version": "0.1.0"}` (liveness).
* `/ready` → 200 or 503 with `{"ready", "checks": {"started", "database", "available_models"}, "available_models"}`.
* `/metrics` → Prometheus text, with these series: `routy_requests_total`, `routy_requests_failed_total`,
  `routy_request_duration_seconds`, `routy_time_to_first_token_seconds`, `routy_provider_errors_total`,
  `routy_tokens_total`, `routy_estimated_cost_usd_total`, `routy_fallback_total`, `routy_retry_total`,
  `routy_telemetry_dropped_total`, `routy_telemetry_persist_failures_total`.

## Admin API

| Method & path | Body / query | Notes |
|---|---|---|
| `GET /admin/providers` | `?check=true` | Lists providers with `api_key_configured` (bool, never the key), `usable`, models; `check` probes each with `GET /models`. |
| `POST /admin/providers` | `{id, base_url, api_key_env?, timeout?, stream_usage?, unsupported_params?}` | `openai_compatible` only. Public HTTPS required (SSRF-checked including DNS). Raw keys are not accepted; name an env var. 201 / 400 / 409. |
| `GET /admin/models` | | All models with `available`, `current_price`, all price versions, aliases. |
| `POST /admin/models` | `{id, provider, provider_model_id, enabled?, capabilities?, pricing?, fallbacks?, metadata?}` | Validates provider, fallbacks and provider capability. 201 / 400 / 409. |
| `PATCH /admin/models/{id}` | `{"enabled": bool}` | Persists across restarts. |
| `POST /admin/pricing/{id}` | `{input_per_1m_tokens, output_per_1m_tokens, effective_from, currency?, source?, notional?}` | Adds a price version; an existing `effective_from` returns 409 (history is never edited). |
| `GET /admin/telemetry/summary` | `?window_hours=24` (≤ 2160) | Request counts and success rate, errors by type, tokens (provider-reported only), cost and coverage, latency mean/p50/p95 (successful requests), TTFT (streaming), retries, fallback rate, distribution by provider/model/requested model, per-model table. |
| `GET /admin/telemetry/requests` | `?limit=50` (≤ 500) | Recent requests with routing decision, attempts and skipped candidates. |

Requests rejected before routing (401, 413, 429 from Routy's own limiter, schema 400s) appear only
in the access log. They are not in `inference_requests` or the `routy_*` Prometheus series, which
are derived from telemetry records.

## Error codes

| Status | `code` | When |
|---|---|---|
| 400 | `unsupported_parameter`, `invalid_request`, `invalid_json`, `unsupported_operation`, `content_filter` | client errors |
| 401 | `invalid_api_key` | missing or wrong gateway key |
| 404 | `model_not_found` | unknown, disabled or unavailable model |
| 409 | `conflict` | duplicate admin resource |
| 413 | `request_too_large` | body exceeds `ROUTY_MAX_REQUEST_BYTES` |
| 429 | `rate_limit_exceeded` (Routy) · `upstream_rate_limit` (provider) | with `Retry-After` |
| 502 | `upstream_server`, `upstream_network`, `upstream_protocol`, `provider_authentication_failed` | provider failures after retries and fallbacks |
| 503 | `provider_not_configured` | provider has no key, or its endpoint failed the SSRF check at request time |
| 504 | `upstream_timeout` | attempt timeout or deadline exceeded |
