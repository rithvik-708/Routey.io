# Budgets, ledger and usage (Phase 2B)

## Money rules

| Quantity | Source | Where |
|---|---|---|
| **Actual cost** (`cost_usd`) | provider-reported usage × the model price effective at request time | `usage_ledger`, `/admin/usage`, `routy_cost_usd_total` |
| Estimated cost | used only when the provider reported no usage: input/output characters ÷ 4, with `usage_source=estimated` | same columns, counted in `estimated_usage_requests` |
| Reservation | conservative upper bound (UTF-8 bytes ÷ 2 for input; `max_tokens` or the model cap or `ROUTY_BUDGET_DEFAULT_OUTPUT_CAP` for output) | `budget_periods.reserved_usd` only; never reported as spend |
| Baseline cost | the project's `baseline_model` price × the *same* provider-reported tokens | `baseline_cost_usd` |
| Savings | baseline − actual (can be negative), only from provider-reported usage with a priced baseline | `savings_usd`; `null` otherwise |
| Failed requests | cost 0 (no successful upstream response) | ledger row with `status=error` |

Telemetry (`inference_requests`) keeps its Phase 1 contract: it shows provider-reported usage only.
The ledger is the financial record. It is append-only: one row per request, never updated.

## Budgets

* Three scopes take a monthly limit, each in USD per calendar month (UTC):
  - an API key: `monthly_budget_usd` on `POST/PATCH /admin/keys`
  - a project: `PATCH /admin/projects/{id}`
  - an organization: `PATCH /admin/organization` (org admin) or `PATCH /platform/orgs/{id}`
* `budget_action` decides what happens at the limit:
  - `reject` (the default) returns **402** `budget_exceeded` (`type: insufficient_quota`).
  - `downgrade` serves the request with the cheapest available model that has the required
    capabilities (tools, vision, streaming…) and whose bound still fits. The response carries
    `x-routy-budget-downgraded: 1` and the strategy `…+budget_downgrade`. If no such model exists,
    the response is a 402.
* **No overspend.** Before execution, a single transaction reserves the request's upper bound
  against every applicable scope with a conditional `UPDATE … WHERE spent + reserved + x <= limit`.
  If any scope lacks room, every hold rolls back. After the request, the hold is released and the
  actual cost is added in the same transaction that appends the ledger row.
  - Postgres serialises the holds with row locks.
  - SQLite uses a dedicated engine whose transactions start with `BEGIN IMMEDIATE`.
  - Verified by `tests/unit/test_finance_repo.py::test_concurrent_reservations_never_exceed_the_limit`:
    40 concurrent holds against a limit with room for 10, on both SQLite and Postgres.
* A model without a price cannot be bounded:
  - As the primary model under a budget, it gets 402 `budget_unpriced_model`.
  - As a fallback, it is skipped and recorded in `skipped`.
  - Without a budget, unpriced models work as in Phase 1.
* A budget set mid-month starts from that month's spend already in the ledger.
* **Soft limit.** When `spent` first reaches 80% of the limit, Routy logs a warning, increments
  `routy_budget_soft_limit_total` and writes an audit entry (`budget.soft_limit`). Alert delivery
  comes in 2D.
* **Stale holds.** If a request never settles (crash, lost task), a sweeper that runs every 60s
  charges the full hold once it is older than `ROUTY_BUDGET_RESERVATION_TTL` (default 900s). A late
  settlement corrects the charge to the actual cost. The error is conservative: a budget can be
  over-counted, never under-counted.

## APIs

| Method | Path | Notes |
|---|---|---|
| GET | `/admin/budgets?period=YYYY-MM` | per scope: `limit_usd`, `spent_usd`, `reserved_usd`, `remaining_usd`, `soft_limit_reached` |
| GET | `/admin/usage?start&end&group_by=day\|model\|project\|key\|provider&project_id=` | live from the ledger, with `total` |
| GET | `/admin/usage/daily?start&end` | pre-aggregated rollup (`usage_daily`) |
| POST | `/platform/usage/aggregate` `{"days": 2}` | rebuilds the rollup (idempotent); a cron job runs it once the worker exists (2D) |
| GET/PATCH | `/admin/organization` | an org admin's own organization (name, budget) |

All of these are scoped to the caller's organization. A bare platform admin sees every
organization.

## Metrics

`routy_cost_usd_total{model,usage_source}`, `routy_savings_usd_total`,
`routy_budget_rejections_total{scope}`, `routy_budget_downgrades_total{scope}`,
`routy_budget_soft_limit_total{scope}`, `routy_ledger_failures_total`. Organization ids are
deliberately not labels, to keep cardinality bounded.

## Limitations

* Settlement runs as an in-process background task after the response. If the process dies before
  it runs, the stale-hold sweeper charges the full reservation.
* Prices are whatever the registry holds: configured, admin-added, or flagged `notional`. Price
  sync is 2C.
* Cache hits do not exist yet (2D). The `cached` column is reserved for them and they will cost 0.
