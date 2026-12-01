/**
 * /api/health/system (and the "health" WebSocket channel). The route returns
 * a free-form dict, so this mirrors services/api/src/api/health.py by hand.
 */
export interface ServiceHealth {
  up: boolean;
  error: string | null;
  uptime_seconds: number | null;
  metrics: Record<string, number | string | null>;
}

export interface SystemHealth {
  status: "ok" | "degraded" | "down";
  checked_at: string;
  events_per_sec: number | null;
  consumer_lag: number | null;
  p95_latency_seconds: number | null;
  errors_total: number;
  last_event_time: string | null;
  services_down: string[];
  services: Record<string, ServiceHealth>;
}
