import type { Metadata } from "next";

import { Page } from "@/components/AppShell";

import { ModelView } from "./ModelView";

export const metadata: Metadata = { title: "Model" };

export default function ModelPage() {
  return (
    <Page>
      <ModelView />
    </Page>
  );
}
