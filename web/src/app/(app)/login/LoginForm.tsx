"use client";

import { useRouter, useSearchParams } from "next/navigation";
import { type FormEvent, useState } from "react";

import { ApiError } from "@/lib/api/client";
import { useAuth } from "@/lib/auth";

/** Only same-site paths: "/edits/1" yes, "//evil.com" or "https://..." no. */
export function safeNext(next: string | null): string {
  return next && next.startsWith("/") && !next.startsWith("//") && !next.startsWith("/\\") ? next : "/";
}

export function LoginForm() {
  const { login } = useAuth();
  const router = useRouter();
  const next = safeNext(useSearchParams().get("next"));
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function onSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    setBusy(true);
    setError(null);
    try {
      await login(String(form.get("email") ?? ""), String(form.get("password") ?? ""));
      router.replace(next);
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "Log in failed.");
      setBusy(false);
    }
  }

  const input = "mt-1 w-full rounded-md bg-console-raised px-3 py-2 text-ink ring-1 ring-line focus:ring-sev-info";
  return (
    <form onSubmit={onSubmit} className="mt-6 space-y-4 rounded-lg border border-line bg-console-surface p-5">
      <label className="block text-sm">
        <span className="text-ink-muted">Email</span>
        <input name="email" type="email" autoComplete="username" required className={input} />
      </label>
      <label className="block text-sm">
        <span className="text-ink-muted">Password</span>
        <input name="password" type="password" autoComplete="current-password" required className={input} />
      </label>
      {error && (
        <p role="alert" className="text-sm text-sev-high">
          {error}
        </p>
      )}
      <button
        type="submit"
        disabled={busy}
        className="w-full rounded-md bg-sev-info px-3 py-2 text-sm font-semibold text-console-bg hover:brightness-110 disabled:opacity-60"
      >
        {busy ? "Logging in…" : "Log in"}
      </button>
    </form>
  );
}
