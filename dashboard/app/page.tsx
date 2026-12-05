"use client";

import { useState } from "react";
import { Activity, CheckCircle2, Clock, Coins, DollarSign, GitBranch, RotateCcw, Timer } from "lucide-react";
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Badge, Card, Empty, ErrorBox, Loading, Stat, colorFor } from "@/components/ui";
import { useApi } from "@/components/useApi";
import { fmt, type Readiness, type Summary } from "@/lib/api";

const WINDOWS = [
  { label: "1h", hours: 1 },
  { label: "24h", hours: 24 },
  { label: "7d", hours: 168 },
  { label: "30d", hours: 720 },
];

function DistChart({ data }: { data: Record<string, number> }) {
  const ids = Object.keys(data);
  const rows = ids.map((name) => ({ name, value: data[name] }));
  if (!rows.length) return <div className="text-sm muted">No data in this window.</div>;
  return (
    <div style={{ height: Math.max(120, rows.length * 34) }}>
      <ResponsiveContainer>
        <BarChart data={rows} layout="vertical" margin={{ left: 24, right: 16 }}>
          <CartesianGrid strokeDasharray="3 3" horizontal={false} opacity={0.3} />
          <XAxis type="number" allowDecimals={false} fontSize={12} />
          <YAxis type="category" dataKey="name" width={170} fontSize={12} />
          <Tooltip />
          <Bar dataKey="value" name="requests">
            {rows.map((r) => <Cell key={r.name} fill={colorFor(ids, r.name)} />)}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export default function Overview() {
  const [hours, setHours] = useState(24);
  const ready = useApi<Readiness>("/ready", 10000);
  const summary = useApi<Summary>(`/admin/telemetry/summary?window_hours=${hours}`, 5000);
  const s = summary.data;

  return (
    <>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-3">
          <h1 className="text-xl font-semibold">Overview</h1>
          {ready.data && (
            <Badge tone={ready.data.ready ? "good" : "warn"}>
              {ready.data.ready ? `Ready · ${ready.data.available_models} models available` : "Not ready"}
            </Badge>
          )}
        </div>
        <div className="flex gap-1">
          {WINDOWS.map((w) => (
            <button key={w.hours} onClick={() => setHours(w.hours)}
              className={`rounded-lg px-2.5 py-1 text-sm ${hours === w.hours ? "bg-indigo-600 text-white" : "hover:bg-slate-100 dark:hover:bg-slate-800"}`}>
              {w.label}
            </button>
          ))}
        </div>
      </div>
      {ready.error && <ErrorBox error={`Gateway unreachable: ${ready.error}`} />}
      {ready.data && !ready.data.ready && (
        <ErrorBox error={`Readiness checks failing: ${Object.entries(ready.data.checks).filter(([, v]) => !v).map(([k]) => k).join(", ")}`} />
      )}
      {summary.error && <ErrorBox error={summary.error} />}
      {summary.loading && !s && <Loading />}
      {s && (
        <>
          <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
            <Stat label="Requests" value={fmt.int(s.requests.total)} hint={`${s.requests.failed} failed`} icon={<Activity className="h-4 w-4" />} />
            <Stat label="Success rate" value={fmt.pct(s.requests.success_rate)} icon={<CheckCircle2 className="h-4 w-4" />} />
            <Stat label="Latency p50 / p95" value={s.latency_ms.p50 == null ? "unavailable" : `${fmt.ms(s.latency_ms.p50)} / ${fmt.ms(s.latency_ms.p95)}`}
              hint={`successful requests · n=${s.latency_ms.sample_size}`} icon={<Clock className="h-4 w-4" />} />
            <Stat label="Time to first token p50" value={fmt.ms(s.time_to_first_token_ms.p50)}
              hint={`streaming only · n=${s.time_to_first_token_ms.sample_size}`} icon={<Timer className="h-4 w-4" />} />
            <Stat label="Tokens (in / out)" value={s.tokens.total == null ? "unavailable" : `${fmt.int(s.tokens.input)} / ${fmt.int(s.tokens.output)}`}
              hint={`provider-reported on ${s.tokens.requests_with_provider_usage} requests`} icon={<Coins className="h-4 w-4" />} />
            <Stat label="Estimated cost" value={fmt.usd(s.cost.estimated_usd)}
              hint={`${fmt.pct(s.cost.coverage, 0)} of requests priced${s.cost.requests_priced_with_notional_prices ? ` · ${s.cost.requests_priced_with_notional_prices} notional` : ""}`}
              icon={<DollarSign className="h-4 w-4" />} />
            <Stat label="Fallback rate" value={fmt.pct(s.fallbacks.rate)} hint={`${s.fallbacks.count} requests`} icon={<GitBranch className="h-4 w-4" />} />
            <Stat label="Retries" value={fmt.int(s.retries.total)} icon={<RotateCcw className="h-4 w-4" />} />
          </div>
          {s.requests.total === 0 ? (
            <Empty title="No requests in this window">Send a request to POST /v1/chat/completions; telemetry appears here.</Empty>
          ) : (
            <>
              <div className="grid gap-3 lg:grid-cols-2">
                <Card title="Requests by provider"><DistChart data={s.distribution.provider} /></Card>
                <Card title="Requests by served model"><DistChart data={s.distribution.model} /></Card>
              </div>
              <div className="grid gap-3 lg:grid-cols-3">
                <Card title="Per model">
                  <div className="overflow-x-auto lg:col-span-2">
                    <table className="tbl">
                      <thead><tr><th>Model</th><th>Requests</th><th>Success</th><th>Avg latency</th><th>Tokens</th><th>Est. cost</th></tr></thead>
                      <tbody>
                        {s.per_model.map((m) => (
                          <tr key={m.model}>
                            <td className="font-mono text-xs">{m.model}</td>
                            <td>{m.requests}</td>
                            <td>{fmt.pct(m.requests ? m.success / m.requests : null)}</td>
                            <td>{fmt.ms(m.avg_latency_ms)}</td>
                            <td>{fmt.int(m.total_tokens)}</td>
                            <td>{fmt.usd(m.estimated_cost_usd)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </Card>
                <Card title="Errors by type">
                  {Object.keys(s.requests.errors_by_type).length === 0 ? (
                    <div className="text-sm muted">No errors in this window.</div>
                  ) : (
                    <table className="tbl">
                      <tbody>
                        {Object.entries(s.requests.errors_by_type).map(([k, v]) => (
                          <tr key={k}><td className="font-mono text-xs">{k}</td><td className="text-right">{v}</td></tr>
                        ))}
                      </tbody>
                    </table>
                  )}
                </Card>
                <Card title="Requested model">
                  <table className="tbl">
                    <tbody>
                      {Object.entries(s.distribution.requested_model).map(([k, v]) => (
                        <tr key={k}><td className="font-mono text-xs">{k}</td><td className="text-right">{v}</td></tr>
                      ))}
                    </tbody>
                  </table>
                </Card>
              </div>
              <p className="text-xs muted">{s.tokens.note} {s.cost.note} Generated {fmt.time(s.generated_at)}.</p>
            </>
          )}
        </>
      )}
    </>
  );
}
