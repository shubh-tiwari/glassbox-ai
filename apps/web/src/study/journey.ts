import type { JourneyLeg, Point } from "./types";

/** The point a share `f` of the way along a path, by distance. */
export function along(pts: readonly Point[], f: number): Point {
  const lengths = pts.slice(1).map(([x, y], i) => Math.hypot(x - pts[i]![0], y - pts[i]![1]));
  let left = f * lengths.reduce((a, b) => a + b, 0);
  for (const [i, length] of lengths.entries()) {
    if (left <= length && length > 0) {
      const [[x1, y1], [x2, y2]] = [pts[i]!, pts[i + 1]!];
      return [x1 + ((x2 - x1) * left) / length, y1 + ((y2 - y1) * left) / length];
    }
    left -= length;
  }
  return pts.at(-1)!;
}

export interface Traveller {
  readonly at: Point;
  readonly chip?: string;
}

export const journeySeconds = <C,>(legs: readonly JourneyLeg<C>[]) => legs.reduce((sum, leg) => sum + leg.seconds, 0);

/** What is moving, and what is happening, at time `t` from 0 to 1. Nothing moves once it is over. */
export function journeyAt<C>(legs: readonly JourneyLeg<C>[], ctx: C, t: number): { travellers: readonly Traveller[]; say: string } | null {
  if (t >= 1) return null;
  let left = t * journeySeconds(legs);
  for (const leg of legs) {
    if (left < leg.seconds) {
      const f = left / leg.seconds;
      return { travellers: [...(leg.also ?? []).map((path) => ({ at: along(path, f) })), { at: along(leg.path, f), chip: leg.chip(ctx, f) }], say: leg.say(ctx) };
    }
    left -= leg.seconds;
  }
  return null;
}
