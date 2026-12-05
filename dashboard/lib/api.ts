// Typed client for the Routy admin API, reached only through the server-side proxy at
// /api/routy/* (see app/api/routy/[...path]/route.ts). Nothing here is mocked or hard-coded:
// a value the gateway does not have is shown as unavailable.

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

export async function api<T>(path: string): Promise<T> {
  const res = await fetch(`/api/routy${path}`, { cache: "no-store" });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = body?.error?.message ?? JSON.stringify(body);
    } catch {
      /* non-JSON error */
    }
    throw new ApiError(res.status, `${res.status}: ${detail}`);
  }
  return res.json() as Promise<T>;
}

export interface Readiness {
  ready: boolean;
  checks: Record<string, boolean>;
  available_models: number;
}

export interface Percentiles {
  mean: number | null;
  p50: number | null;
  p95: number | null;
  sample_size: number;
}

export interface Summary {
  window_hours: number;
  since: string;
  generated_at: string;
  requests: {
    total: number;
    successful: number;
    failed: number;
    success_rate: number | null;
    by_status: Record<string, number>;
    errors_by_type: Record<string, number>;
  };
  tokens: { input: number | null; output: number | null; total: number | null; requests_with_provider_usage: number; note: string };
  cost: {
    estimated_usd: number | null;
    requests_with_cost: number;
    coverage: number | null;
    requests_priced_with_notional_prices: number;
    note: string;
  };
  latency_ms: Percentiles & { sample_limit: number };
  time_to_first_token_ms: Percentiles;
  retries: { total: number };
  fallbacks: { count: number; rate: number | null };
  distribution: { provider: Record<string, number>; model: Record<string, number>; requested_model: Record<string, number> };
  per_model: {
    model: string;
    requests: number;
    success: number;
    avg_latency_ms: number | null;
    total_tokens: number | null;
    estimated_cost_usd: number | null;
  }[];
}

export interface Attempt {
  model_id: string;
  provider?: string;
  attempt?: number;
  status: string;
  error_kind?: string | null;
  upstream_status?: number | null;
  latency_ms?: number | null;
  detail?: string | null;
}

export interface RequestRow {
  request_id: string;
  timestamp: string;
  endpoint: string;
  requested_model: string;
  routed_model: string | null;
  selected_model: string | null;
  provider: string | null;
  streaming: boolean;
  status: string;
  http_status: number | null;
  error_type: string | null;
  finish_reason: string | null;
  input_tokens: number | null;
  output_tokens: number | null;
  total_tokens: number | null;
  usage_source: string | null;
  estimated_cost: number | null;
  price_notional: boolean | null;
  latency_ms: number | null;
  time_to_first_token_ms: number | null;
  retry_count: number;
  fallback_used: boolean;
  tags: Record<string, string> | null;
  routing: { strategy: string; reason: string; attempts: Attempt[]; skipped: { model_id: string; reason: string }[] } | null;
}

export interface Price {
  input_per_1m_tokens: number | null;
  output_per_1m_tokens: number | null;
  currency: string;
  effective_from: string;
  source: string | null;
  notional: boolean;
}

export interface ModelRow {
  id: string;
  provider: string;
  provider_model_id: string;
  enabled: boolean;
  available: boolean;
  capabilities: Record<string, boolean>;
  pricing: Price[];
  current_price: Price | null;
  fallbacks: string[];
  source: string;
}

export interface ProviderRow {
  id: string;
  type: string;
  base_url: string;
  enabled: boolean;
  api_key_env: string | null;
  api_key_configured: boolean;
  configured: boolean;
  usable: boolean;
  supports_completions: boolean;
  source: string;
  models: string[];
  health?: { ok: boolean; latency_ms?: number | null; detail?: string | null } | null;
}

export interface List<T> {
  data: T[];
}

const NA = "unavailable";
export const fmt = {
  pct: (x?: number | null, d = 1) => (x == null || Number.isNaN(x) ? NA : `${(x * 100).toFixed(d)}%`),
  int: (x?: number | null) => (x == null ? NA : x.toLocaleString()),
  ms: (x?: number | null) => (x == null ? NA : x >= 1000 ? `${(x / 1000).toFixed(2)} s` : `${Math.round(x)} ms`),
  usd: (x?: number | null) =>
    x == null || Number.isNaN(x) ? NA : x === 0 ? "$0" : x < 0.01 ? `$${x.toExponential(2)}` : `$${x.toFixed(4)}`,
  price: (x?: number | null) => (x == null ? NA : `$${x}`),
  time: (iso: string) => new Date(iso).toLocaleString(),
};
