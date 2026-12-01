import type { Metadata } from "next";

import { TrendingView } from "./TrendingView";

export const metadata: Metadata = { title: "Trending" };

/** Newsroom screen (SPEC §12): the whole main area is on warm paper. */
export default function TrendingPage() {
  return (
    <main className="theme-newsroom flex-1">
      <div className="mx-auto w-full max-w-6xl px-4 py-8 sm:px-8">
        <TrendingView />
      </div>
    </main>
  );
}
