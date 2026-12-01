"use client";

import Link from "next/link";
import { useState } from "react";

import { ApiError, api, type LabelValue } from "@/lib/api/client";
import { useAuth } from "@/lib/auth";

const OPTIONS: { label: LabelValue; text: string; tone: string }[] = [
  { label: "VANDALISM", text: "Vandalism", tone: "var(--color-sev-high)" },
  { label: "OK", text: "OK", tone: "var(--color-sev-low)" },
  { label: "UNSURE", text: "Unsure", tone: "var(--color-ink-muted)" },
];

/** Reviewer verdict buttons; a login link when nobody is logged in. */
export function ReviewButtons({
  revId,
  current,
  onReviewed,
}: {
  revId: number;
  current: LabelValue | null;
  onReviewed: () => void;
}) {
  const { session, logout } = useAuth();
  const [busy, setBusy] = useState<LabelValue | null>(null);
  const [error, setError] = useState<string | null>(null);

  if (!session) {
    return (
      <p className="text-sm text-ink-muted">
        <Link href={`/login?next=/edits/${revId}`} className="text-ink underline underline-offset-2">
          Log in
        </Link>{" "}
        as a reviewer to label this edit.
      </p>
    );
  }

  async function review(label: LabelValue) {
    if (!session) return;
    setBusy(label);
    setError(null);
    try {
      await api.review(revId, label, session.token);
      onReviewed();
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) {
        logout();
        setError("Your session expired. Log in again to review.");
      } else {
        setError(err instanceof ApiError ? err.detail : "Could not save the review.");
      }
    } finally {
      setBusy(null);
    }
  }

  return (
    <div>
      <div role="group" aria-label="Your verdict" className="flex flex-wrap gap-2">
        {OPTIONS.map((o) => {
          const selected = current === o.label;
          return (
            <button
              key={o.label}
              type="button"
              aria-pressed={selected}
              disabled={busy !== null}
              onClick={() => review(o.label)}
              className="inline-flex items-center gap-2 rounded-md px-3 py-1.5 text-sm font-medium text-ink ring-1 ring-inset transition-colors disabled:opacity-60"
              style={{
                background: selected ? `color-mix(in oklab, ${o.tone} 22%, transparent)` : "transparent",
                ["--tw-ring-color" as string]: selected ? o.tone : "var(--color-line-strong)",
              }}
            >
              {selected && <span aria-hidden="true">✓</span>}
              {busy === o.label ? "Saving…" : o.text}
            </button>
          );
        })}
      </div>
      <p className="mt-2 text-xs text-ink-muted">
        {current ? "Your verdict is saved; pick another to change it." : "Reviewer labels override automatic labels in training."}
      </p>
      {error && (
        <p role="alert" className="mt-2 text-sm text-sev-high">
          {error}
        </p>
      )}
    </div>
  );
}
