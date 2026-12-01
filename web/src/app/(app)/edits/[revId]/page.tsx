import type { Metadata } from "next";
import { Suspense } from "react";

import { Page } from "@/components/AppShell";

import { EditDetailView } from "./EditDetailView";

export async function generateMetadata({ params }: PageProps<"/edits/[revId]">): Promise<Metadata> {
  const { revId } = await params;
  return { title: `Edit ${revId}` };
}

export default function EditDetailPage({ params }: PageProps<"/edits/[revId]">) {
  return (
    <Page>
      <Suspense fallback={<p className="text-sm text-ink-muted">Loading edit…</p>}>
        <EditDetailView params={params} />
      </Suspense>
    </Page>
  );
}
