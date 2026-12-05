"use client";

import { Badge, Card, Empty, ErrorBox, Loading } from "@/components/ui";
import { useApi } from "@/components/useApi";
import { fmt, type List, type ModelRow } from "@/lib/api";

const CAPS = ["chat", "completions", "streaming", "tools", "vision"];

export default function Models() {
  const { data, error, loading } = useApi<List<ModelRow> & { aliases: Record<string, { model: string; fallbacks: string[] }> }>(
    "/admin/models", 15000);

  return (
    <>
      <h1 className="text-xl font-semibold">Models</h1>
      <p className="text-sm muted">
        Prices are per 1M tokens, versioned by effective date. A model without a price shows no cost: Routy never invents pricing.
        Notional prices come from a third-party listing rather than the provider and are marked.
      </p>
      {error && <ErrorBox error={error} />}
      {loading && !data && <Loading />}
      {data && data.data.length === 0 && <Empty title="No models registered" />}
      {data && data.data.length > 0 && (
        <Card>
          <div className="overflow-x-auto">
            <table className="tbl">
              <thead>
                <tr><th>Model</th><th>Provider model</th><th>State</th><th>Capabilities</th><th>Input / output price</th><th>Price source</th><th>Fallbacks</th></tr>
              </thead>
              <tbody>
                {data.data.map((m) => {
                  const p = m.current_price;
                  return (
                    <tr key={m.id}>
                      <td className="font-mono text-xs">{m.id}{m.source === "admin" && <span className="muted"> · admin</span>}</td>
                      <td className="font-mono text-xs muted">{m.provider_model_id}</td>
                      <td>
                        {m.available ? <Badge tone="good">available</Badge>
                          : !m.enabled ? <Badge tone="neutral">disabled</Badge>
                          : <Badge tone="warn" title="provider not configured or disabled">provider unavailable</Badge>}
                      </td>
                      <td className="text-xs">{CAPS.filter((c) => m.capabilities[c]).join(", ")}</td>
                      <td className="whitespace-nowrap">
                        {p && p.input_per_1m_tokens != null
                          ? <>{fmt.price(p.input_per_1m_tokens)} / {fmt.price(p.output_per_1m_tokens)}{p.notional && <> <Badge tone="warn">notional</Badge></>}</>
                          : <span className="muted">unavailable</span>}
                      </td>
                      <td className="max-w-xs truncate text-xs" title={p?.source ?? ""}>
                        {p ? <>{p.source ?? <span className="muted">no source</span>} <span className="muted">(from {p.effective_from})</span></> : ""}
                      </td>
                      <td className="font-mono text-xs">{m.fallbacks.join(", ")}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </Card>
      )}
      {data && Object.keys(data.aliases ?? {}).length > 0 && (
        <Card title="Aliases">
          <table className="tbl">
            <thead><tr><th>Alias</th><th>Model</th><th>Fallbacks</th></tr></thead>
            <tbody>
              {Object.entries(data.aliases).map(([k, a]) => (
                <tr key={k}><td className="font-mono text-xs">{k}</td><td className="font-mono text-xs">{a.model}</td><td className="font-mono text-xs">{a.fallbacks.join(", ")}</td></tr>
              ))}
            </tbody>
          </table>
        </Card>
      )}
    </>
  );
}
