/**
 * Typed client for the Revert API. Request/response types come from
 * schema.ts, generated from FastAPI's OpenAPI schema (`npm run gen:api`), so
 * they cannot drift from the backend.
 */
import { API_URL } from "@/lib/config";
import type { SystemHealth } from "./health";
import type { components } from "./schema";

type S = components["schemas"];
export type ScoredEdit = S["ScoredEdit"];
export type LiveOut = S["LiveOut"];
export type FlagsOut = S["FlagsOut"];
export type EditDetail = S["EditDetail"];
export type ScoreOut = S["ScoreOut"];
export type LabelOut = S["LabelOut"];
export type LabelValue = S["ReviewIn"]["label"];
export type TokenOut = S["TokenOut"];
export type ReviewerOut = S["ReviewerOut"];
export type EditWarOut = S["EditWarOut"];
export type EditWarDetail = S["EditWarDetail"];
export type TimelineEdit = S["TimelineEdit"];
export type TrendingOut = S["TrendingOut"];
export type SpikeOut = S["SpikeOut"];
export type TopPage = S["TopPage"];
export type HourlyOut = S["HourlyOut"];
export type HourlyBucket = S["HourlyBucket"];
export type ModelOut = S["ModelOut"];
export type TrainingOut = S["TrainingOut"];
export type WarStatus = EditWarOut["status"];

export class ApiError extends Error {
  constructor(
    readonly status: number,
    readonly detail: string,
  ) {
    super(`${status}: ${detail}`);
    this.name = "ApiError";
  }
}

type Query = Record<string, string | number | boolean | undefined | null>;

interface RequestOptions {
  method?: "GET" | "POST";
  query?: Query;
  body?: unknown;
  token?: string | null;
  signal?: AbortSignal;
}

function detailOf(payload: unknown, fallback: string): string {
  const detail = (payload as { detail?: unknown } | null)?.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) return detail.map((d) => d?.msg ?? String(d)).join("; ");
  return fallback;
}

async function request<T>(path: string, opts: RequestOptions = {}): Promise<T> {
  const url = new URL(`${API_URL}${path}`);
  for (const [k, v] of Object.entries(opts.query ?? {})) {
    if (v !== undefined && v !== null && v !== "") url.searchParams.set(k, String(v));
  }
  const headers: Record<string, string> = { Accept: "application/json" };
  if (opts.body !== undefined) headers["Content-Type"] = "application/json";
  if (opts.token) headers.Authorization = `Bearer ${opts.token}`;

  let response: Response;
  try {
    response = await fetch(url, {
      method: opts.method ?? "GET",
      headers,
      body: opts.body === undefined ? undefined : JSON.stringify(opts.body),
      signal: opts.signal,
      cache: "no-store",
    });
  } catch (err) {
    if ((err as Error).name === "AbortError") throw err;
    throw new ApiError(0, "API unreachable");
  }
  const payload: unknown = await response.json().catch(() => null);
  if (!response.ok) throw new ApiError(response.status, detailOf(payload, response.statusText));
  return payload as T;
}

export interface LiveFilters {
  flaggedOnly: boolean;
  anonOnly: boolean;
  minScore: number;
}

export const api = {
  liveEdits(filters: LiveFilters, limit: number, signal?: AbortSignal) {
    return request<LiveOut>("/api/edits/live", {
      query: {
        limit,
        flagged_only: filters.flaggedOnly || undefined,
        anon_only: filters.anonOnly || undefined,
        min_score: filters.minScore || undefined,
      },
      signal,
    });
  },
  edit(revId: number, signal?: AbortSignal) {
    return request<EditDetail>(`/api/edits/${revId}`, { signal });
  },
  review(revId: number, label: LabelValue, token: string) {
    return request<LabelOut>(`/api/edits/${revId}/review`, {
      method: "POST",
      body: { label },
      token,
    });
  },
  login(email: string, password: string) {
    return request<TokenOut>("/api/auth/login", { method: "POST", body: { email, password } });
  },
  me(token: string, signal?: AbortSignal) {
    return request<ReviewerOut>("/api/auth/me", { token, signal });
  },
  editWars(status: WarStatus | null, signal?: AbortSignal) {
    return request<EditWarOut[]>("/api/edit-wars", { query: { status, limit: 200 }, signal });
  },
  editWar(id: number, signal?: AbortSignal) {
    return request<EditWarDetail>(`/api/edit-wars/${id}`, { signal });
  },
  trending(signal?: AbortSignal) {
    return request<TrendingOut>("/api/trending", { signal });
  },
  hourly(days: number, signal?: AbortSignal) {
    return request<HourlyOut>("/api/analytics/hourly", { query: { days }, signal });
  },
  models(signal?: AbortSignal) {
    return request<ModelOut[]>("/api/models", { signal });
  },
  trainingStatus(signal?: AbortSignal) {
    return request<TrainingOut>("/api/models/train", { signal });
  },
  startTraining(token: string) {
    return request<TrainingOut>("/api/models/train", { method: "POST", token });
  },
  health(signal?: AbortSignal) {
    return request<SystemHealth>("/api/health/system", { signal });
  },
};
