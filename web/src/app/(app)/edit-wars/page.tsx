import type { Metadata } from "next";

import { Page } from "@/components/AppShell";

import { EditWarsView } from "./EditWarsView";

export const metadata: Metadata = { title: "Edit wars" };

export default function EditWarsPage() {
  return (
    <Page>
      <EditWarsView />
    </Page>
  );
}
