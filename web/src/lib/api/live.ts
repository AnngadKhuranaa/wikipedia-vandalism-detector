/**
 * /api/ws/live message shapes. These travel over Kafka, not REST, so they are
 * not in the OpenAPI schema: they mirror revert_core/models.py (FlaggedEdit,
 * EditWarEvent, SpikeEvent) by hand. Keep them in sync with that file.
 */

export type Channel = "flagged" | "edit_wars" | "spikes" | "health";

export interface FeatureContribution {
  feature: string;
  value: number;
  contribution: number; // signed; > 0 pushes towards vandalism
  reason?: string | null; // rule score: which rule fired
}

export interface FlaggedEditMessage {
  schema_version: 1;
  rev_id: number;
  page_id: number;
  page_title: string;
  ts: string;
  user_name: string | null;
  user_is_anon: boolean;
  byte_delta: number;
  comment: string;
  model_version: string;
  stage1_score: number;
  stage2_score: number | null;
  final_score: number;
  top_features: FeatureContribution[];
}

export interface EditWarMessage {
  schema_version: 1;
  change: "new" | "updated" | "cooled";
  id: number;
  page_id: number;
  page_title: string;
  users: string[];
  revert_count: number;
  started_at: string;
  last_activity_at: string;
  status: "ACTIVE" | "COOLED";
}

export interface SpikeMessage {
  schema_version: 1;
  change: "new" | "updated";
  id: number;
  page_id: number;
  page_title: string;
  window_start: string;
  edit_count: number;
  baseline_mean: number;
  z_score: number;
  detected_at: string;
}

export type LiveMessage =
  | { channel: "flagged"; data: FlaggedEditMessage }
  | { channel: "edit_wars"; data: EditWarMessage }
  | { channel: "spikes"; data: SpikeMessage }
  | { channel: "health"; data: Record<string, unknown> };

const CHANNELS = new Set<string>(["flagged", "edit_wars", "spikes", "health"]);

/** Parse one frame; null for the hello frame or anything unexpected. */
export function parseLiveMessage(raw: string): LiveMessage | null {
  let msg: unknown;
  try {
    msg = JSON.parse(raw);
  } catch {
    return null;
  }
  if (typeof msg !== "object" || msg === null) return null;
  const { channel, data } = msg as { channel?: unknown; data?: unknown };
  if (typeof channel !== "string" || !CHANNELS.has(channel)) return null;
  if (typeof data !== "object" || data === null) return null;
  return msg as LiveMessage;
}
