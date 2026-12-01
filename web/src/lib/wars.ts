/**
 * Swim lanes for an edit war's timeline: one lane per war participant in the
 * war's own (stable) user order, coloured by categorical slot; everyone else
 * (and participants past the validated slots) share a gray "Others" lane.
 * Colour follows the user, never their rank in the current data.
 */
export const OTHERS = "Others";

export interface Lane {
  name: string;
  color: string;
}

export function assignLanes(warUsers: string[], palette: readonly string[], othersColor: string): Lane[] {
  const lanes = warUsers.slice(0, palette.length).map((name, i) => ({ name, color: palette[i] }));
  return [...lanes, { name: OTHERS, color: othersColor }];
}

export function laneOf(user: string | null, lanes: Lane[]): number {
  const i = lanes.findIndex((l) => l.name === user && l.name !== OTHERS);
  return i >= 0 ? i : lanes.length - 1;
}

export function wikipediaHistoryUrl(title: string): string {
  return `https://en.wikipedia.org/w/index.php?title=${encodeURIComponent(title.replaceAll(" ", "_"))}&action=history`;
}
