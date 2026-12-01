/**
 * Reconnect delays: exponential with "full jitter" (a random delay in
 * [0, min(max, initial * 2^attempt)]). Jitter keeps every open dashboard from
 * reconnecting in the same instant after an API restart.
 */
export interface BackoffOptions {
  initialMs: number;
  maxMs: number;
  random?: () => number;
}

export const DEFAULT_BACKOFF: BackoffOptions = { initialMs: 500, maxMs: 30_000 };

export function backoffDelay(attempt: number, opts: BackoffOptions = DEFAULT_BACKOFF): number {
  const cap = Math.min(opts.maxMs, opts.initialMs * 2 ** Math.max(0, attempt));
  return Math.round((opts.random ?? Math.random)() * cap);
}

/** A connection that stayed open this long resets the attempt counter. */
export const STABLE_CONNECTION_MS = 10_000;
