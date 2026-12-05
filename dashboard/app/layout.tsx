import type { Metadata } from "next";
import Link from "next/link";
import { Activity, LayoutDashboard, List, Plug, Server } from "lucide-react";
import "./globals.css";

export const metadata: Metadata = {
  title: "Routy",
  description: "Multi-provider inference gateway: live telemetry",
};

const NAV = [
  { href: "/", label: "Overview", icon: LayoutDashboard },
  { href: "/requests", label: "Requests", icon: List },
  { href: "/models", label: "Models", icon: Server },
  { href: "/providers", label: "Providers", icon: Plug },
];

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="min-h-screen font-sans antialiased">
        <div className="flex min-h-screen flex-col md:flex-row">
          <aside className="border-b border-slate-200 bg-white px-4 py-3 dark:border-slate-800 dark:bg-slate-900 md:w-56 md:border-b-0 md:border-r md:py-6">
            <div className="mb-4 flex items-center gap-2 font-semibold">
              <Activity className="h-5 w-5 text-indigo-600" />
              Routy
            </div>
            <nav className="flex gap-1 overflow-x-auto md:flex-col">
              {NAV.map(({ href, label, icon: Icon }) => (
                <Link key={href} href={href}
                  className="flex shrink-0 items-center gap-2 rounded-lg px-2.5 py-1.5 text-sm text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800">
                  <Icon className="h-4 w-4" />
                  {label}
                </Link>
              ))}
            </nav>
          </aside>
          <main className="mx-auto w-full max-w-7xl flex-1 space-y-4 p-4 md:p-6">{children}</main>
        </div>
      </body>
    </html>
  );
}
