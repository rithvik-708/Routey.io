# Security

## Authentication and authorisation

* Gateway keys come from `ROUTY_API_KEY`/`ROUTY_API_KEYS` (inference) and `ROUTY_ADMIN_API_KEY`
  (admin). They are held in memory only as SHA-256 digests and compared with
  `hmac.compare_digest` against every digest, so comparisons take constant time.
* The roles are disjoint: the admin key cannot call `/v1/*` and inference keys cannot call
  `/admin/*` or `/metrics`. The settings validator refuses identical keys. In production every
  key must be at least 16 characters.
* Telemetry stores `api_key_id = "key_" + sha256(key)[:12]`, never the key itself.
* Per-key token-bucket rate limiting (`ROUTY_RATE_LIMIT_RPM`) returns 429 with `Retry-After`. It
  is in-process: with several replicas the limit applies per replica (shared limits are Phase 2).

## Provider secrets

* Provider keys are read only from environment variables, named in the config by
  `api_key_env`. They are never written to the database, returned by the API (`/admin/providers`
  shows only `api_key_configured: true/false`) or logged.
* The admin API does not accept raw keys at all (`extra="forbid"`; a body with `api_key` is a 400).
  Encrypted bring-your-own-key storage is a Phase 2 item.
* Upstream error messages are passed through `redact()` before they reach clients or logs. It
  removes `sk-…`, `sk-ant-…`, `AIza…`, `nvapi-…`, `gsk_…` and bearer/`api_key=` values. The
  integration tests assert that a key echoed by an upstream does not reach the client.
* An upstream authentication failure is reported to clients as a generic
  `provider_authentication_failed` (502), without the provider's message.

## SSRF protection (custom endpoints)

Applies to every non-default `base_url` (custom providers and overridden built-in URLs):

1. **Static validation** at registration: scheme must be `https` (plain `http` only for trusted
   private endpoints), no userinfo, host required. IP literals and hostnames are checked against
   blocked ranges: loopback, RFC 1918, link-local (169.254/16, fe80::/10), CGNAT (100.64/10),
   unique-local (fc00::/7), unspecified, multicast and reserved addresses, IPv4-mapped IPv6 forms
   of all of these, `localhost`/`*.localhost`, and cloud metadata hosts (`169.254.169.254`,
   `fd00:ec2::254`, `metadata.google.internal`).
2. **DNS validation** at registration and again **before every request**: every resolved
   address must be public, otherwise the request fails with 503 `provider_not_configured` and
   nothing is sent. This blocks DNS rebinding to internal addresses after registration.
3. **No redirects**: the HTTP client uses `follow_redirects=False`, so a public endpoint cannot
   redirect Routy to an internal one.
4. **Opt-in for internal endpoints**: `allow_private_network: true` can be set only in the
   YAML file (operator-controlled). The admin API always forces it to `false`. Metadata addresses
   stay blocked even when it is set. `ROUTY_ALLOW_PRIVATE_ENDPOINTS` is a development-wide switch
   and is refused in production.

**Known residual risk:** the DNS check and httpx's own resolution are separate lookups, which
leaves a TOCTOU window an attacker controlling a hostname's DNS with very short TTLs could try to
race. Closing it fully means pinning the connection to the validated IP (a custom transport) or
an egress proxy/firewall. Recommended for multi-tenant deployments: run Routy with network
egress restricted to provider endpoints.

## Request limits and validation

* `ROUTY_MAX_REQUEST_BYTES` is enforced in ASGI middleware on both `Content-Length` and the bytes
  actually received (chunked uploads cannot bypass it).
* Request schemas use `extra="forbid"`; numeric ranges, the `stop` list size and
  `tool_choice`/`tools` consistency are validated before routing.
* `routy.timeout` can only shorten the server's request deadline, never extend it.

## Privacy

* Prompts and completions are **not stored by default**. `ROUTY_LOG_PROMPTS=true` writes them to
  `request_bodies`. Treat that table as sensitive.
* The telemetry features stored for every request are content-free: counts, character totals and
  boolean flags. No text.
* Logs contain request IDs, model and provider IDs, statuses and redacted error details, never
  bodies.

## Dashboard

The dashboard calls `/api/routy/*` on its own Next.js server. That proxy allows only GET, only a
fixed list of read-only admin paths and query parameters, and adds `ROUTY_ADMIN_API_KEY` on the
server side. The key is never sent to the browser and must not be given a `NEXT_PUBLIC_*` name.
Put the dashboard behind your own authentication (SSO or a reverse proxy) before exposing it: in
Phase 1 anyone who can reach it can read telemetry.

## Container

The image runs as an unprivileged `routy` user. Only `/app/data` is writable and the config is
mounted read-only. `.env` files are excluded from the build context.
