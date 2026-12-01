import type { Metadata } from "next";
import { Suspense } from "react";

import { Page } from "@/components/AppShell";
import { LoadingBlock } from "@/components/States";

import { EditWarDetailView } from "./EditWarDetailView";

export const metadata: Metadata = { title: "Edit war" };

export default function EditWarPage({ params }: PageProps<"/edit-wars/[warId]">) {
  return (
    <Page>
      <Suspense fallback={<LoadingBlock label="Loading edit war" />}>
        <EditWarDetailView params={params} />
      </Suspense>
    </Page>
  );
}
