/**
 * Human labels for the Stage 1 features (revert_core/features.py, Stage1Features)
 * and how to show their values.
 */
type Kind = "bool" | "bytes" | "count" | "fraction" | "hour" | "chars";

const FEATURES: Record<string, { label: string; kind: Kind }> = {
  byte_delta: { label: "Size change", kind: "bytes" },
  abs_delta: { label: "Bytes changed", kind: "bytes" },
  relative_change: { label: "Relative size change", kind: "fraction" },
  user_is_anon: { label: "Anonymous editor", kind: "bool" },
  user_is_bot: { label: "Bot account", kind: "bool" },
  is_minor: { label: "Marked minor", kind: "bool" },
  comment_empty: { label: "No edit summary", kind: "bool" },
  comment_length: { label: "Summary length", kind: "chars" },
  hour_of_day: { label: "Hour of day (UTC)", kind: "hour" },
  page_edits_short: { label: "Page edits, last 15 min", kind: "count" },
  page_edits_long: { label: "Page edits, last 24 h", kind: "count" },
  user_edits_recent: { label: "Editor's edits, last hour", kind: "count" },
  user_previously_reverted: { label: "Editor reverted before", kind: "bool" },
  is_new_page: { label: "New page", kind: "bool" },
};

export function featureLabel(name: string): string {
  return FEATURES[name]?.label ?? name.replaceAll("_", " ");
}

export function featureValue(name: string, value: number): string {
  switch (FEATURES[name]?.kind) {
    case "bool":
      return value ? "yes" : "no";
    case "bytes":
      return `${value > 0 && name === "byte_delta" ? "+" : ""}${Math.round(value).toLocaleString("en-US")} B`;
    case "fraction":
      return `${value >= 0 ? "+" : ""}${Math.round(value * 100)}%`;
    case "hour":
      return `${String(Math.round(value)).padStart(2, "0")}:00`;
    case "chars":
      return `${Math.round(value)} chars`;
    case "count":
      return Math.round(value).toLocaleString("en-US");
    default:
      return Number.isInteger(value) ? String(value) : value.toFixed(3);
  }
}
