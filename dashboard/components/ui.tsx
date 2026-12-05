"use client";

import { AlertTriangle, Inbox, Loader2 } from "lucide-react";
import type { ReactNode } from "react";

export function Card({ title, icon, children, right }: { title?: string; icon?: ReactNode; children: ReactNode; right?: ReactNode }) {
  return (
    <section className="card">
      {title && (
        <div className="mb-3 flex items-center justify-between">
          <h2 className="flex items-center gap-2 text-sm font-semibold">
            {icon}
            {title}
          </h2>
          {right}
        </div>
      )}
      {children}
    </section>
  );
}

export function Stat({ label, value, hint, icon }: { label: string; value: ReactNode; hint?: string; icon?: ReactNode }) {
  const unavailable = value === "unavailable";
  return (
    <div className="card">
      <div className="flex items-center justify-between text-xs muted">
        <span>{label}</span>
        {icon}
      </div>
      <div className={`mt-1 font-semibold tabular-nums ${unavailable ? "text-base muted" : "text-2xl"}`}>{value}</div>
      {hint && <div className="mt-0.5 text-xs muted">{hint}</div>}
    </div>
  );
}

export function Empty({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="flex flex-col items-center justify-center gap-2 rounded-xl border border-dashed border-slate-300 p-8 text-center dark:border-slate-700">
      <Inbox className="h-6 w-6 muted" />
      <div className="text-sm font-medium">{title}</div>
      {children && <div className="max-w-md text-xs muted">{children}</div>}
    </div>
  );
}

export function ErrorBox({ error }: { error: string }) {
  return (
    <div className="flex items-start gap-2 rounded-lg border border-amber-300 bg-amber-50 p-3 text-sm text-amber-900 dark:border-amber-800 dark:bg-amber-950 dark:text-amber-200">
      <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
      <span>{error}</span>
    </div>
  );
}

export function Loading() {
  return (
    <div className="flex items-center gap-2 text-sm muted">
      <Loader2 className="h-4 w-4 animate-spin" /> Loading…
    </div>
  );
}

const TONES = {
  good: "bg-emerald-100 text-emerald-800 dark:bg-emerald-950 dark:text-emerald-300",
  warn: "bg-amber-100 text-amber-800 dark:bg-amber-950 dark:text-amber-300",
  bad: "bg-rose-100 text-rose-800 dark:bg-rose-950 dark:text-rose-300",
  neutral: "bg-slate-100 text-slate-700 dark:bg-slate-800 dark:text-slate-300",
};

export function Badge({ tone = "neutral", children, title }: { tone?: keyof typeof TONES; children: ReactNode; title?: string }) {
  return (
    <span title={title} className={`inline-flex items-center rounded-full px-2 py-0.5 text-xs font-medium ${TONES[tone]}`}>
      {children}
    </span>
  );
}

export function statusTone(status: string): keyof typeof TONES {
  if (status === "success") return "good";
  if (status === "client_disconnected") return "warn";
  return "bad";
}

// Shared categorical palette (colour-blind-friendly order), reused from the Orco-ai dashboard.
export const PALETTE = ["#4f46e5", "#0891b2", "#16a34a", "#ca8a04", "#dc2626", "#9333ea", "#db2777", "#475569"];
export const colorFor = (ids: string[], id: string) => PALETTE[Math.max(0, ids.indexOf(id)) % PALETTE.length];
