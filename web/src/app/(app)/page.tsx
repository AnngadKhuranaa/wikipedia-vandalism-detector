import type { Metadata } from "next";

import { Page } from "@/components/AppShell";

import { LiveFeed } from "./LiveFeed";

export const metadata: Metadata = { title: "Live feed" };

export default function LiveFeedPage() {
  return (
    <Page>
      <LiveFeed />
    </Page>
  );
}
