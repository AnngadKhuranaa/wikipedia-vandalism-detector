import type { NextConfig } from "next";

// NEXT_PUBLIC_API_URL is inlined into the bundle at build time. A Vercel
// production build without it would quietly point at http://localhost:8000,
// and an http:// URL would be blocked as mixed content on the https site
// (REST and the wss:// live feed alike), so refuse to build instead.
if (process.env.VERCEL_ENV === "production") {
  const apiUrl = process.env.NEXT_PUBLIC_API_URL ?? "";
  if (!apiUrl.startsWith("https://")) {
    throw new Error(
      `NEXT_PUBLIC_API_URL must be the API's https:// URL in Vercel production builds (got "${apiUrl}").`,
    );
  }
}

const nextConfig: NextConfig = {
  /* config options here */
  cacheComponents: true,
  partialPrefetching: true,
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
