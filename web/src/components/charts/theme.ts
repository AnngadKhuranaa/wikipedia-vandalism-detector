/**
 * Chart parameters (dataviz method): categorical slots in fixed order,
 * validated with the skill's validator on the console surface #11151C
 * (CVD dE >= 12.8, contrast >= 3:1); paper variants validated on #FFFDF9
 * (contrast WARN -> every chart has a legend + table view).
 */
export const SERIES_DARK = ["#338ced", "#e76624", "#00a888"] as const;
export const SERIES_PAPER = ["#257de0", "#f47230", "#00b894"] as const;

export const INK = "#e6e9ef";
export const INK_MUTED = "#9aa3b2";
export const GRID = "#232a36"; // hairline, solid
export const AXIS = "#474d59";

export const PAPER_INK = "#1d1b17";
export const PAPER_MUTED = "#5f5a50";
export const PAPER_GRID = "#e3ddd2";

export const axisTick = { fill: INK_MUTED, fontSize: 11 };
export const compact = new Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: 1 });
export const pct = (v: number, digits = 1) => `${(v * 100).toFixed(digits)}%`;

/** Round tick values from 0 up to at least `max` (steps of 1, 2 or 5 x 10^n). */
export function niceTicks(max: number, count = 4): number[] {
  if (!(max > 0)) return [0, 1];
  const raw = max / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? raw;
  const top = Math.ceil(max / step) * step;
  return Array.from({ length: Math.round(top / step) + 1 }, (_, i) => Number((i * step).toPrecision(6)));
}
