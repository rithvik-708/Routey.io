// Server-side proxy from the dashboard to the Routy admin API.
//  - Only GET, only an explicit allowlist of read-only paths and query parameters.
//  - ROUTY_ADMIN_API_KEY is read on the server and never reaches the browser.
import { NextRequest, NextResponse } from "next/server";

export const dynamic = "force-dynamic";

const ALLOWED: Record<string, string[]> = {
  "health": [],
  "ready": [],
  "admin/providers": ["check"],
  "admin/models": [],
  "admin/telemetry/summary": ["window_hours"],
  "admin/telemetry/requests": ["limit"],
};

export async function GET(req: NextRequest, { params }: { params: Promise<{ path: string[] }> }) {
  const { path } = await params;
  const key = path.join("/");
  const allowedParams = ALLOWED[key];
  if (allowedParams === undefined) {
    return NextResponse.json({ error: { message: "not allowed", type: "invalid_request_error" } }, { status: 404 });
  }
  const base = process.env.ROUTY_URL ?? "http://localhost:8000";
  const adminKey = process.env.ROUTY_ADMIN_API_KEY;
  if (!adminKey) {
    return NextResponse.json(
      { error: { message: "ROUTY_ADMIN_API_KEY is not set on the dashboard server", type: "configuration_error" } },
      { status: 500 },
    );
  }
  const qs = new URLSearchParams();
  for (const p of allowedParams) {
    const v = req.nextUrl.searchParams.get(p);
    if (v !== null) qs.set(p, v);
  }
  const url = `${base.replace(/\/$/, "")}/${key}${qs.size ? `?${qs}` : ""}`;
  try {
    const res = await fetch(url, {
      headers: { Authorization: `Bearer ${adminKey}` },
      cache: "no-store",
      signal: AbortSignal.timeout(30_000),
    });
    const body = await res.text();
    return new NextResponse(body, {
      status: res.status,
      headers: { "content-type": res.headers.get("content-type") ?? "application/json" },
    });
  } catch (e) {
    return NextResponse.json(
      { error: { message: `Routy unreachable at ${base}: ${e instanceof Error ? e.message : String(e)}`, type: "upstream_unreachable" } },
      { status: 502 },
    );
  }
}
