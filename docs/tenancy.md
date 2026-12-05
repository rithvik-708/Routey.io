# Multi-tenancy, API keys and audit (Phase 2A)

## Model

```
organization ──< project ──< API key (inference / route_only)
      └──< API key (admin, organization-wide)
      └──< provider credential (BYOK)        └── audit log (append-only)
```

* **Organization**: `status` (`active` | `suspended`) and `allow_platform_keys`, which decides
  whether the organization may use the gateway's own provider keys from the environment.
* **Project**: holds routing and privacy settings used by later modules (`default_policy`,
  `escalation_model`, `baseline_model`, `log_bodies`, `shadow_mode`, `cache_enabled`, `cache_ttl_s`).
* **Default tenant**: migration `0002` creates `org_default` / `prj_default` (with
  `allow_platform_keys=true`) and moves every Phase 1 telemetry row into it.

## Principals

| Credential | Scopes | Can do |
|---|---|---|
| `ROUTY_ADMIN_API_KEY` (platform admin) | `admin`, `platform` | `/platform/*`, the global registry (`/admin/providers`, `/admin/models`, `/admin/pricing`), any organization through `X-Routy-Organization` |
| organization admin key | `admin` | `/admin/projects`, `/admin/keys`, `/admin/audit`, `/admin/telemetry/*` for its own organization |
| project key | `inference` and/or `route_only` | `/v1/*` (`inference`); `route_only` is reserved for the routing-decision endpoint |
| `ROUTY_API_KEY(S)` (legacy) | `inference` | `/v1/*` as the default organization and project |

Without the header, the platform admin acts on the default organization for writes. For telemetry
reads it sees all organizations. An organization admin that sends another organization's id in the
header gets a 404.

## Keys

* Format `rty-live-<43 base62>` or `rty-test-<…>`, generated from 32 bytes of `secrets`.
* Stored as `prefix` (first 8 random characters, unique, used for lookup) plus
  `HMAC-SHA256(pepper, key)`. The plaintext is returned once, at creation or rotation.
* The pepper comes from `ROUTY_KEY_PEPPER`. When it is unset, it is derived from
  `ROUTY_ADMIN_API_KEY` and a warning is logged.
* Per-key fields:
  - `rpm`, which is enforced by the gateway.
  - `tpm`, `monthly_budget_usd`, `budget_action`, `cache_enabled` and `shadow_mode`, which later
    modules consume.
  - `expires_at`.
* Keys are revoked with `DELETE /admin/keys/{id}`, which is soft: the row stays for audit.
  `POST /admin/keys/{id}/rotate` issues a replacement and revokes the old key.
* Lookups are cached in memory for `ROUTY_AUTH_CACHE_TTL` seconds, both hits and misses.
  - Revoking a key, changing a key, or suspending an organization clears the cache in the process
    that handled it. Other worker processes see the change within the TTL.
  - `last_used_at` is written once per cache refresh, not on every request.

## Endpoints

| Method | Path | Who |
|---|---|---|
| POST/GET | `/platform/orgs` | platform admin. POST returns `admin_key.key` once |
| GET/PATCH | `/platform/orgs/{id}` | platform admin (`status`, `allow_platform_keys`, `name`) |
| GET/POST | `/admin/projects` | org admin |
| GET/PATCH | `/admin/projects/{id}` | org admin |
| GET/POST | `/admin/keys` | org admin (`?project_id=`, `?include_revoked=`) |
| GET/PATCH/DELETE | `/admin/keys/{id}` | org admin |
| POST | `/admin/keys/{id}/rotate` | org admin |
| GET | `/admin/audit` | org admin |
| GET | `/admin/telemetry/summary`, `/admin/telemetry/requests` | org admin (scoped) |

The CLI `routy bootstrap --org "Acme" [--allow-platform-keys]` creates an organization and prints
its first admin key.

## BYOK provider credentials

| Method | Path | Body |
|---|---|---|
| GET | `/admin/providers` | the organization's view: provider, `credential` metadata, `key_source` (`byok`, `platform` or null), `usable` |
| POST | `/admin/providers` | `{"provider": "groq", "api_key": "...", "base_url": null}` |
| PUT | `/admin/providers/{provider}` | `{"api_key": "..."}` and/or `{"base_url": "..."}` (create or update) |
| DELETE | `/admin/providers/{provider}` | removes the credential |
| POST | `/admin/providers/{provider}/test` | connectivity test with the organization's key; updates `status` |
| POST | `/platform/credentials/reencrypt` | platform admin, after a master-key rotation |

How a credential resolves:

* A credential for provider P replaces the platform's instance of P for that organization only. It
  keeps the same models and options and uses the organization's key.
* Without a credential, P is usable only if the organization has `allow_platform_keys`.
* `/v1/models` and routing availability use the same per-organization view.
* A bare platform admin (no `X-Routy-Organization` header) still gets the Phase 1 global provider
  API on `/admin/providers`.
* BYOK requires `ROUTY_MASTER_KEYS`. Without it these endpoints return 501 `byok_disabled`.

## Isolation guarantees and tests

* Every `TenancyRepository` method on org-owned rows takes a `TenantScope` and filters on
  `organization_id` in SQL. A unit test fails if a new method skips the scope.
* Another organization's resource returns the same 404 as a missing one.
* Telemetry rows carry `organization_id`, `project_id` and `api_key_id`. Summary and request
  listings filter on them.
* `tests/e2e/test_tenancy.py::test_cross_tenant_isolation_matrix` runs every id-addressed
  endpoint with organization B's key against organization A's ids.

## Limitations

* The provider and model registry (`/admin/providers|models|pricing`) is still global and only the
  platform admin can change it. Organization-owned custom models arrive with the model registry
  in 2C.
* `test` keys are labelled (`environment`) but are not yet restricted to non-billable providers.
* Provider instances built from BYOK credentials are cached per organization for
  `ROUTY_AUTH_CACHE_TTL` seconds. A credential change made in one worker reaches the other workers
  within that TTL.
