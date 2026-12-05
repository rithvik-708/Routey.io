"use client";

import { Fragment, useState } from "react";
import { ChevronDown, ChevronRight } from "lucide-react";
import { Badge, Card, Empty, ErrorBox, Loading, statusTone } from "@/components/ui";
import { useApi } from "@/components/useApi";
import { fmt, type List, type RequestRow } from "@/lib/api";

export default function Requests() {
  const [limit, setLimit] = useState(100);
  const [open, setOpen] = useState<string | null>(null);
  const { data, error, loading } = useApi<List<RequestRow>>(`/admin/telemetry/requests?limit=${limit}`, 5000);

  return (
    <>
      <div className="flex items-center justify-between">
        <h1 className="text-xl font-semibold">Recent requests</h1>
        <select className="input w-auto" value={limit} onChange={(e) => setLimit(Number(e.target.value))}>
          {[50, 100, 250, 500].map((n) => <option key={n} value={n}>last {n}</option>)}
        </select>
      </div>
      {error && <ErrorBox error={error} />}
      {loading && !data && <Loading />}
      {data && data.data.length === 0 && <Empty title="No requests recorded yet" />}
      {data && data.data.length > 0 && (
        <Card>
          <div className="overflow-x-auto">
            <table className="tbl">
              <thead>
                <tr>
                  <th />
                  <th>Time</th><th>Requested</th><th>Served by</th><th>Status</th><th>Latency</th><th>TTFT</th>
                  <th>Tokens in/out</th><th>Est. cost</th><th>Retries</th><th>Fallback</th>
                </tr>
              </thead>
              <tbody>
                {data.data.map((r) => (
                  <Fragment key={r.request_id}>
                    <tr className="cursor-pointer hover:bg-slate-50 dark:hover:bg-slate-800/40"
                      onClick={() => setOpen(open === r.request_id ? null : r.request_id)}>
                      <td>{open === r.request_id ? <ChevronDown className="h-4 w-4" /> : <ChevronRight className="h-4 w-4" />}</td>
                      <td className="whitespace-nowrap text-xs">{fmt.time(r.timestamp)}</td>
                      <td className="font-mono text-xs">{r.requested_model}{r.streaming && <span className="muted"> · stream</span>}</td>
                      <td className="font-mono text-xs">{r.selected_model ?? <span className="muted">–</span>}</td>
                      <td><Badge tone={statusTone(r.status)} title={r.error_type ?? undefined}>{r.status}{r.http_status ? ` ${r.http_status}` : ""}</Badge></td>
                      <td>{fmt.ms(r.latency_ms)}</td>
                      <td>{r.streaming ? fmt.ms(r.time_to_first_token_ms) : <span className="muted">n/a</span>}</td>
                      <td>{r.input_tokens == null ? <span className="muted" title="provider did not report usage">unavailable</span> : `${r.input_tokens} / ${r.output_tokens ?? "?"}`}</td>
                      <td>{r.estimated_cost == null ? <span className="muted">unavailable</span> : <>{fmt.usd(r.estimated_cost)}{r.price_notional && <span className="muted" title="notional price"> *</span>}</>}</td>
                      <td>{r.retry_count}</td>
                      <td>{r.fallback_used ? <Badge tone="warn">yes</Badge> : "no"}</td>
                    </tr>
                    {open === r.request_id && (
                      <tr>
                        <td />
                        <td colSpan={10} className="bg-slate-50 dark:bg-slate-900/60">
                          <div className="space-y-2 py-2 text-xs">
                            <div><span className="muted">Request ID:</span> <span className="font-mono">{r.request_id}</span> · <span className="muted">endpoint:</span> {r.endpoint}
                              {r.finish_reason && <> · <span className="muted">finish:</span> {r.finish_reason}</>}
                              {r.error_type && <> · <span className="muted">error:</span> {r.error_type}</>}
                              {r.tags && Object.keys(r.tags).length > 0 && <> · <span className="muted">tags:</span> {JSON.stringify(r.tags)}</>}
                            </div>
                            {r.routing && (
                              <>
                                <div><span className="muted">Routing ({r.routing.strategy}):</span> {r.routing.reason}</div>
                                <table className="tbl">
                                  <thead><tr><th>#</th><th>Model</th><th>Status</th><th>Error</th><th>Upstream</th><th>Latency</th><th>Detail</th></tr></thead>
                                  <tbody>
                                    {r.routing.attempts.map((a, i) => (
                                      <tr key={i}>
                                        <td>{i + 1}</td>
                                        <td className="font-mono">{a.model_id}</td>
                                        <td>{a.status}</td>
                                        <td>{a.error_kind ?? ""}</td>
                                        <td>{a.upstream_status ?? ""}</td>
                                        <td>{a.latency_ms != null ? fmt.ms(a.latency_ms) : ""}</td>
                                        <td className="max-w-md truncate" title={a.detail ?? ""}>{a.detail ?? ""}</td>
                                      </tr>
                                    ))}
                                  </tbody>
                                </table>
                                {r.routing.skipped?.length > 0 && (
                                  <div><span className="muted">Skipped candidates:</span> {r.routing.skipped.map((x) => `${x.model_id} (${x.reason})`).join(", ")}</div>
                                )}
                              </>
                            )}
                          </div>
                        </td>
                      </tr>
                    )}
                  </Fragment>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}
    </>
  );
}
