/**
 * Where the API lives. NEXT_PUBLIC_* values are inlined at build time, so a
 * deployed build points at the API it was built for (set it in Vercel).
 */
export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(
  /\/+$/,
  "",
);

/** ws(s):// URL of the live feed, derived from the API URL. */
export const LIVE_WS_URL = `${API_URL.replace(/^http/, "ws")}/api/ws/live`;

/** Live feed: REST poll interval for the full edit stream (WS carries flags only). */
export const FEED_POLL_MS = 3_000;
/** Rows kept in memory / on screen. */
export const FEED_MAX_ROWS = 200;
