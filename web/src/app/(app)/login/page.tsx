import type { Metadata } from "next";
import { Suspense } from "react";

import { Page } from "@/components/AppShell";

import { LoginForm } from "./LoginForm";

export const metadata: Metadata = { title: "Reviewer log in" };

export default function LoginPage() {
  return (
    <Page>
    <div className="mx-auto max-w-sm pt-10">
      <h1 className="text-xl font-semibold">Reviewer log in</h1>
      <p className="mt-1 text-sm text-ink-muted">Seeded reviewer accounts only; there is no sign-up.</p>
      <Suspense fallback={null}>
        <LoginForm />
      </Suspense>
    </div>
    </Page>
  );
}
