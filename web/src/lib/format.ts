const timeFmt = new Intl.DateTimeFormat(undefined, {
  hour: "2-digit",
  minute: "2-digit",
  second: "2-digit",
  hour12: false,
});
const dateTimeFmt = new Intl.DateTimeFormat(undefined, {
  day: "numeric",
  month: "short",
  year: "numeric",
  hour: "2-digit",
  minute: "2-digit",
  second: "2-digit",
  hour12: false,
  timeZoneName: "short",
});

export const formatTime = (iso: string) => timeFmt.format(new Date(iso));
export const formatDateTime = (iso: string) => dateTimeFmt.format(new Date(iso));

/** +1,234 / −56 (true minus sign), bytes. */
export function formatDelta(bytes: number): string {
  const n = Math.abs(bytes).toLocaleString("en-US");
  return bytes > 0 ? `+${n}` : bytes < 0 ? `−${n}` : "0";
}

export const formatScore = (score: number) => score.toFixed(2);

/** Signed contribution, e.g. +0.42 / −0.10. */
export function formatSigned(x: number, digits = 2): string {
  const s = Math.abs(x).toFixed(digits);
  return x >= 0 ? `+${s}` : `−${s}`;
}

export function wikipediaPageUrl(title: string): string {
  return `https://en.wikipedia.org/wiki/${encodeURIComponent(title.replaceAll(" ", "_"))}`;
}
