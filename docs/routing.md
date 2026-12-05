# Learned routing (router v0.1)

Routy chooses a model in one of two ways:

* **Pinned.** `"model": "nvidia/nemotron-3-ultra"` or a config alias such as `"fast"`. This goes through
  `StaticRouter` and works exactly as it did in Phase 1, fallbacks included.
* **Learned.** `"model": "routy/balance" | "routy/efficient" | "routy/acc" | "routy/auto"`, or one of the
  project's policy aliases. This goes through `LearnedRouter`, which uses numeric predictions and never
  calls an LLM to decide.

## How a decision is made

1. **Candidates.** The models the active router artifact was trained on. A candidate is dropped (and
   recorded in `skipped`) if it is outside the policy's `candidates`, is in `excluded_models`, has no
   usable provider for the tenant (BYOK view), or lacks a capability the request needs (tools, vision,
   JSON mode, context window).
2. **Predictions.** For each candidate:
   * p̂ (probability of a correct answer)
   * expected output tokens
   * latency, from per-model fits
   * cost, from registry prices; if the registry has no price, the training snapshot is used, and
     `estimates[].source` says which one was used

   Inputs: a MiniLM-L6-v2 embedding (ONNX Runtime, 256 tokens, cached per prompt) of the last user
   message, plus the token count, task probabilities and difficulty.
3. **Hard limits.** Candidates predicted to exceed the policy's `max_cost_usd` or `max_latency_ms` are
   removed. If none are left, the request gets `400 no_routable_candidate`.
4. **FLARE selection.** The choice depends on the mode:

   | Mode | Selection |
   |---|---|
   | `acc` | argmax p̂ |
   | `efficient` | keep p̂ ≥ τ, take the Pareto front over (latency, cost), then minimise 0.55·latency + 0.45·cost (normalised) |
   | `balance` | keep p̂ ≥ τ, take the Pareto front over (latency, cost, 1−p̂), then minimise 0.40·latency + 0.25·cost + 0.35·(1−p̂) |

   Ties go to the higher p̂, then the lower cost.
5. **Low-confidence guard.** If no candidate reaches τ (default 0.5, or the policy's
   `accuracy_threshold`):
   * `relax` picks the best p̂.
   * `escalate` routes to the policy's or project's `escalation_model`.

   Either way, `fallback_reason` is recorded and the `routy_routing_low_confidence_total` metric is
   incremented.
6. **Fallbacks.** If the primary fails, Routy tries the remaining eligible candidates by score, then the
   rest by p̂, within `fallback_policy.max_fallbacks`. Phase 1 semantics apply.

What gets recorded for each request:

* On the request: `policy`, and `predicted_{p_correct,output_tokens,latency_ms,cost_usd}` for the model
  that actually answered.
* On the routing execution: `candidates` (all estimates), `pareto_set`, `routing_ms` and
  `fallback_reason`.

Predicted cost is stored separately and is never used as actual cost.

## Policies

* `routy/auto` uses the project's `default_policy` (`balance` if unset).
* The virtual models use the project's `escalation_model`.
* Project policies are named aliases managed through the org-admin API:

| Method | Path | Notes |
|---|---|---|
| GET | `/admin/policies?project_id=` | list |
| POST | `/admin/policies` | `{project_id, alias, mode, accuracy_threshold?, candidates?, excluded_models?, max_cost_usd?, max_latency_ms?, fallback?, escalation_model?}` |
| GET | `/admin/policies/{id}` | |
| PATCH | `/admin/policies/{id}[?dry_run=true]` | returns the `diff`; `dry_run` previews without applying |
| DELETE | `/admin/policies/{id}` | |

A policy is validated when it is created or changed, and is never silently coerced:

* The alias must match `^[a-z0-9][a-z0-9._-]{0,99}$`. It must not start with `routy` and must not
  collide with a model id or a config alias.
* `candidates` must be models the active router has profiled. An unprofiled model is never routable.
* `fallback: escalate` requires an `escalation_model`.

Every create, update and delete writes an audit entry, and updates include the from/to diff. On the
node that served the change, it takes effect immediately, because that node's cache is invalidated.
Other gateway replicas pick it up within `ROUTY_AUTH_CACHE_TTL` seconds (default 30), because the
policy and project caches are per process.

## Route without executing

`POST /v1/route` takes a chat-completions body and returns the decision without calling any model or
billing anything. The decision includes the primary, fallbacks, every candidate's estimates, the Pareto
set, `routing_ms` and `fallback_reason`. It needs a project key with the `route_only` or `inference`
scope.

## The artifact

`artifacts/router-v0.1/` contains:

* `encoder.onnx` and `tokenizer.json`
* `router.npz`, with the factorised predictor weights and precomputed model vectors
* `preprocessor.json`, `latency.json`, `cost.json`, `normalizer.json`, `routing_params.json`,
  `model_index.json`
* `manifest.json`

The manifest holds the SHA-256 of every file, and every checksum is verified before the router is
enabled. Nothing in the artifact is unpickled.

v0.1 is an inference-only port of the Orco-ai Fused MF + FLARE research router. The weights are
unchanged, and the parity tests in `tests/router/` reproduce Orco's predictions and decisions on 16 fixed
prompts. The exporter, `scripts/export_orco_router.py`, reads Orco's artifacts read-only from Orco's own
environment. Routy never imports Orco.

`encoder.onnx` (87 MB) is not committed. Regenerate it with the exporter, or point
`ROUTY_ROUTER_ARTIFACT` at a directory that has it. Without it:

* the learned router stays disabled, with a warning at startup
* virtual models return `503 router_unavailable`
* pinned models are unaffected
* the router tests are skipped

Settings: `ROUTY_LEARNED_ROUTING` (default `true`), `ROUTY_ROUTER_ARTIFACT`, `ROUTY_ROUTER_THREADS`.

### Known limitations of v0.1 (honest)

* Only 5 candidate models; it was trained on 200 prompts (GSM8K, MMLU, ARC, MBPP, open-ended).
* Orco reported a test AUC of about 0.76 and an output-length MAE of about 197 tokens. Routy has not
  re-measured these.
* No calibration (ECE) has been measured, so p̂ should be read as a ranking signal, not a probability.
* The latency fits come from one profiling run on one network. Recalibration from production telemetry
  is planned, not done.
* The MiniLM encoder runs on the CPU. Measured on the development machine with 2 threads:
  * short prompts: about 4.5 ms p50, uncached
  * 256-token prompts: up to about 55 ms p95

  Embeddings are cached per prompt (LRU of 4096).
* `nvidia/minimax-m3.1-flash` has a notional price in `configs/routy.yaml` because no list price was
  available.

## Request explorer, feedback and shadow mode

* **`GET /v1/requests/{id}`** returns the stored request record: routing (candidates with estimates,
  Pareto set, `routing_ms`, `fallback_reason`), the predicted values for the model that answered, usage,
  cost, attempts and feedback.
  * Project keys see their own project's requests. Admin keys see their organization's.
  * Anything else gets `404`.
  * Prompt/response bodies are included only for admin keys, and only if the project opted in
    (`log_bodies: true`, which overrides the `ROUTY_LOG_PROMPTS` default).
  * Records are written by the asynchronous telemetry collector, so a request can be missing for a
    moment after its response.
* **`POST /v1/feedback`** takes `{request_id, score?: 0..1, thumbs?: "up"|"down", label?}`.
  * The request must belong to the caller's project, or the response is `404`.
  * Each key gets one entry per request: a second submission replaces the first.
* **Shadow mode** is turned on per project (`shadow_mode: true`) or per key, and the key setting wins.
  * After a *pinned* request succeeds, a background task asks the learned router what it would have
    chosen (using the project's `default_policy`) and stores both models' predicted p̂, cost and latency
    in `shadow_results`.
  * The shadow model is never called, and the response path is unaffected.
* **`GET /admin/shadow/report?project_id=&start=&end=&days=7`** reports:
  * agreement rate and the most common (actual, shadow) pairs
  * *predicted* cost, p̂ and latency for both models, labelled as predictions and not realised savings
  * the *measured* cost and latency of the same requests, from provider-reported usage

## Jobs, price sync and latency recalibration

* **Jobs** run in-process as asyncio tasks and are tracked in the `jobs` table (status, progress,
  result, error).
  * See them with `GET /admin/jobs` and `GET /admin/jobs/{id}`. An org admin sees its own org's jobs;
    the platform admin sees all.
  * Jobs left running by a stopped process are marked `failed` at startup. They are idempotent, so they
    can be re-submitted.
  * Errors shown to users are sanitized; internal details go only to the log.
  * A distributed worker (arq/Redis) is planned for 2D.
* **Price sync** (`POST /platform/jobs/price-sync {dry_run?, stale_days?}`) reads the public OpenRouter
  catalogue.
  * It updates only models served through an `openrouter` provider, so the synced price is the price
    actually paid.
  * A change becomes a new price version (`origin=sync`) effective today, and history is kept.
  * A model whose current price was set through the admin API is never overwritten; it is listed as
    `skipped_admin_price`.
  * The result also lists `missing_in_catalogue`, `unpriced` models, and `stale` prices (older than
    `stale_days`, default 90).
* **Latency recalibration** (`POST /admin/latency/recalibrate {model_id?, min_samples=50, days=30,
  dry_run?}`) refits each router model's `T = max(floor, k·x + b)`.
  * It uses only clean requests from the caller's org: successful, provider-reported usage, first
    attempt, no fallback. The platform admin without an org header fits platform-wide.
  * The fit is Huber-robust. The newest 20% of samples are a holdout.
  * A fit is **activated only if** its holdout MAE beats the fit currently in use and the slope is ≥ 0.
    Otherwise it is stored inactive with the reason.
  * Fits are versioned per (org, model) and applied at prediction time: the org's fit, else the
    platform-wide fit, else the artifact's. The artifact is never modified.
  * `POST /admin/latency/calibrations/{id}/activate` rolls back or forward. `POST /admin/latency/reset
    {model_id}` goes back to the artifact fit. Both are audited.
