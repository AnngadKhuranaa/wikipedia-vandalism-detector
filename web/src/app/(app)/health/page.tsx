import type { Metadata } from "next";

import { Page } from "@/components/AppShell";

import { HealthView } from "./HealthView";

export const metadata: Metadata = { title: "System health" };

export default function HealthPage() {
  return (
    <Page>
      <HealthView />
    </Page>
  );
}
