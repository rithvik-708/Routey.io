"use client";

import { useState } from "react";
import { Loader2, Stethoscope } from "lucide-react";
import { Badge, Card, ErrorBox, Loading } from "@/components/ui";
import { useApi } from "@/components/useApi";
import { api, fmt, type List, type ProviderRow } from "@/lib/api";

export default function Providers() {
  const { data, error, loading } = useApi<List<ProviderRow>>("/admin/providers", 15000);
  const [checked, setChecked] = useState<List<ProviderRow> | null>(null);
  const [checking, setChecking] = useState(false);
  const [checkError, setCheckError] = useState<string | null>(null);

  async function runCheck() {
    setChecking(true);
    setCheckError(null);
    try {
      setChecked(await api<List<ProviderRow>>("/admin/providers?check=true"));
    } catch (e) {
      setCheckError(e instanceof Error ? e.message : String(e));
    } finally {
      setChecking(false);
    }
  }

  const health = new Map((checked?.data ?? []).map((p) => [p.id, p.health]));

  return (
    <>
      <div className="flex items-center justify-between">
        <h1 className="text-xl font-semibold">Providers</h1>
        <button className="btn" onClick={runCheck} disabled={checking}>
          {checking ? <Loader2 className="h-4 w-4 animate-spin" /> : <Stethoscope className="h-4 w-4" />}
          Run health check
        </button>
      </div>
      <p className="text-sm muted">
        API keys are read from environment variables on the gateway. Only whether a key is set is shown, never its value.
        The health check makes one lightweight call (list models) to each configured provider.
      </p>
      {error && <ErrorBox error={error} />}
      {checkError && <ErrorBox error={checkError} />}
      {loading && !data && <Loading />}
      {data && (
        <Card>
          <div className="overflow-x-auto">
            <table className="tbl">
              <thead>
                <tr><th>Provider</th><th>Type</th><th>Endpoint</th><th>Key</th><th>State</th><th>Models</th><th>Health</th></tr>
              </thead>
              <tbody>
                {data.data.map((p) => {
                  const h = health.get(p.id);
                  return (
                    <tr key={p.id}>
                      <td className="font-mono text-xs">{p.id}{p.source === "admin" && <span className="muted"> · admin</span>}</td>
                      <td className="text-xs">{p.type}</td>
                      <td className="max-w-xs truncate font-mono text-xs" title={p.base_url}>{p.base_url}</td>
                      <td className="text-xs">
                        {p.api_key_env
                          ? <>{p.api_key_configured ? <Badge tone="good">set</Badge> : <Badge tone="bad">missing</Badge>} <span className="font-mono muted">{p.api_key_env}</span></>
                          : <span className="muted">none required</span>}
                      </td>
                      <td>{p.usable ? <Badge tone="good">usable</Badge> : !p.enabled ? <Badge>disabled</Badge> : <Badge tone="warn">not configured</Badge>}</td>
                      <td className="text-xs">{p.models.length}</td>
                      <td className="text-xs">
                        {h === undefined ? <span className="muted">not checked</span>
                          : h === null ? <span className="muted">unavailable</span>
                          : h.ok ? <Badge tone="good">ok · {fmt.ms(h.latency_ms)}</Badge>
                          : <Badge tone="bad" title={h.detail ?? ""}>failed{h.detail ? `: ${h.detail.slice(0, 60)}` : ""}</Badge>}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </Card>
      )}
    </>
  );
}
