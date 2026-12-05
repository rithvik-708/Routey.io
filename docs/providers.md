# Provider guide

Each provider entry in `configs/routy.yaml`:

```yaml
- id: my-id                 # referenced by models[].provider
  type: openai | nvidia_nim | gemini | anthropic | groq | openai_compatible
  base_url: …               # optional for built-ins, required for openai_compatible
  api_key_env: ENV_NAME     # optional for built-ins (defaults below); omit for keyless custom endpoints
  enabled: true
  timeout: 30               # seconds per attempt (default ROUTY_DEFAULT_TIMEOUT)
  stream_usage: true        # ask for usage in streams (stream_options.include_usage)
  unsupported_params: reject   # or drop
  allow_private_network: false # custom endpoints only; YAML only, never via the admin API
  options: {}               # provider-specific (see below)
```

A model is **available** only when it is enabled and its provider is enabled and has its key.
Status for every provider: implemented and covered by mocked integration tests
(`tests/integration/`). For live verification, see the [Phase 1 report](phase-1-report.md).

## OpenAI (`openai`)

* Default URL `https://api.openai.com/v1`, key `OPENAI_API_KEY`.
* Passthrough of all OpenAI fields; `/v1/completions` supported.
* Streaming forces `stream_options.include_usage` (when `stream_usage`) so usage is recorded. The
  usage chunk is forwarded to the client only if the client asked for it.

## NVIDIA NIM (`nvidia_nim`)

* Default URL `https://integrate.api.nvidia.com/v1`, key `NVIDIA_NIM_API_KEY` (also accepts
  `NVIDIA_API_KEY`, `NIM_API`, `NIM_API_KEY`).
* OpenAI-compatible passthrough, chat only. Hosted NIM does not serve legacy completions, so
  `capabilities.completions: true` is refused at startup.
* `provider_model_id` is the NIM catalog id, e.g. `nvidia/nemotron-3.5-lightning-30b-a3b`. NIM retires
  models (it answers 410 Gone, which Routy treats as `not_found`, so fallback applies). Check
  `GET /admin/providers?check=true` and the NIM catalog when a model stops working.

## Groq (`groq`)

* Default URL `https://api.groq.com/openai/v1`, key `GROQ_API_KEY` (also `GROQ_API`).
* OpenAI-compatible passthrough, chat only.

## OpenRouter (`openrouter`)

* Default URL `https://openrouter.ai/api/v1`, key `OPENROUTER_API_KEY` (also `OPEN_ROUTER`).
* OpenAI-compatible, chat only. Upstream model ids are namespaced (`openai/gpt-oss-20b`).
* Live-verified on 2026-12-05: usage is returned in the response and in the final streamed chunk.

## Mistral (`mistral`)

* Default URL `https://api.mistral.ai/v1`, key `MISTRAL_API_KEY`. OpenAI-compatible, chat only.
* Not live-verified: no key was available. The shipped config defines the provider but no models.

## Custom OpenAI-compatible (`openai_compatible`)

* For vLLM, TGI, Ollama, LM Studio, Together, Fireworks, OpenRouter and similar. `base_url` is
  required (include `/v1`), `api_key_env` is optional (sent as `Authorization: Bearer`).
* Chat and legacy completions are supported (enable `capabilities.completions` per model if the
  server implements `/v1/completions`).
* Set `stream_usage: false` for servers that reject `stream_options`.
* Endpoints must be public `https://` URLs. Private, loopback, link-local, CGNAT and
  cloud-metadata addresses are refused, and the hostname is re-resolved before every request
  (DNS-rebinding defence). For an internal server you trust, set `allow_private_network: true` in
  the YAML. Metadata addresses stay blocked even then. See [security.md](security.md).

## Google Gemini (`gemini`), native API

* Default URL `https://generativelanguage.googleapis.com/v1beta`, key `GEMINI_API_KEY` (also
  `GOOGLE_API_KEY`), sent as the `x-goog-api-key` header.
* `:generateContent` and `:streamGenerateContent?alt=sse`, translated to and from the OpenAI format.
* Supported: system/developer instructions, multi-turn history, images as `data:` URLs,
  `temperature`, `top_p`, `max_tokens`/`max_completion_tokens`, `stop`, `n` (non-streaming),
  `seed`, `presence_penalty`, `frequency_penalty`, `response_format: json_object`.
* **Not supported (400):** `tools`/tool messages, `json_schema`, `logprobs`, `logit_bias`, remote
  image URLs, `n>1` with streaming. A Gemini model cannot be configured with `capabilities.tools`.
* Usage: `completion_tokens = candidatesTokenCount + thoughtsTokenCount`. Thinking tokens are
  reported in `completion_tokens_details.reasoning_tokens`, and thought parts are excluded from
  the text.
* A blocked prompt is returned as a 400 `content_filter` error; a `SAFETY`/`RECITATION` finish is
  returned as `finish_reason: "content_filter"`. `RetryInfo.retryDelay` is
  honoured as Retry-After.

## Anthropic (`anthropic`), native Messages API

* Default URL `https://api.anthropic.com`, key `ANTHROPIC_API_KEY` (`x-api-key` header).
* `options.anthropic_version` (default `2026-10-21`) and `options.default_max_tokens` (default
  4096, used when the request sets no `max_tokens` and the model has no
  `metadata.max_output_tokens`; Anthropic requires one).
* Translation: system/developer messages → `system`; `tool_calls` ↔ `tool_use`; `tool` messages →
  `tool_result` (merged into one user turn); images (`data:` → base64, `https` → url); `tools`,
  `tool_choice` (`required` → `any`, `none` → `none`), `parallel_tool_calls: false` →
  `disable_parallel_tool_use`; `stop` → `stop_sequences`; `user` → `metadata.user_id`.
* Streaming: `message_start`, `content_block_*` (text and `input_json_delta` → tool call
  argument deltas), `message_delta`, `error` and `message_stop` are converted to OpenAI chunks.
* **API version `2026-10-21` rejects `temperature`/`top_p`**, so Routy reports them as
  unsupported. To use them, set `anthropic_version: "2023-06-01"` (temperature ≤ 1).
* Not supported (400): `n>1`, `seed`, `logprobs`, `logit_bias`, `response_format`, penalties.
* Usage: `prompt_tokens = input + cache_creation + cache_read`; cached tokens are reported in
  `prompt_tokens_details.cached_tokens`. HTTP 529 (overloaded) is treated as a retryable 5xx.

## Streaming limitations (all providers)

* Retry and fallback happen only before the first upstream event.
* Usage in streams depends on the provider sending it. If it doesn't, telemetry records
  `usage_source = unavailable` and no cost.
* `n>1` streaming is supported for OpenAI-compatible providers only.

## Adding a provider type

Subclass `BaseLLMProvider` (or `OpenAICompatibleProvider`), implement `generate`,
`generate_stream` and `health_check`, and map failures with `_error_from_response` /
`_transport_error`. Then call `register_provider_type("name", Class)`. Add mocked integration
tests in the style of `tests/integration/test_gemini.py`.
