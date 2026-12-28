/**
 * How attention learns where a word stands.
 *
 * A query and a key are lists of numbers, taken here in pairs. A pair is an arrow on a dial:
 *   RoPE          turns the arrow of pair i by position × speed_i, just before query · key is taken
 *   added         adds a second arrow of length 1 at that angle to the word itself (the sinusoids of 2017)
 *   none          leaves the arrow alone
 * To see position alone, both words are the same word: every arrow starts straight up with length 1.
 * Scores are divided by the largest possible value, so the same word in the same place scores 1.
 */
export type PositionMethod = "none" | "added" | "rope";
/** What is slowed down when a text is longer than those seen in training. */
export type RopeStretch = "none" | "all" | "slow";

export interface PositionDesign {
  readonly method: PositionMethod;
  readonly base: number;
  readonly stretch: RopeStretch;
}

export const ROPE = {
  /** Pairs in one vector. Llama 3 has 64 per head. */
  pairs: 8,
  /** Longest text in training, and the longest one to read afterwards, in tokens. */
  trained: 2048,
  reads: 8192,
  /** How strongly the example head turns a difference in score into a preference. */
  sharpness: 12,
} as const;

const TURN = 2 * Math.PI;

/** Radians per position for each pair: 1 for the first, then falling evenly in ratio toward 1 / base. */
export const ropeSpeeds = (pairs: number, base: number): readonly number[] => Array.from({ length: pairs }, (_, i) => base ** (-i / pairs));

/** True if this pair went all the way round in training, so that no angle is new to it. */
export const ropeFullTurn = (speed: number, trained: number): boolean => speed * trained >= TURN;

/**
 * Speeds for reading `factor` times further than in training. "all" slows every pair, so the longest text
 * ends at the angles training ended at. "slow" does that only for pairs that never made a full turn.
 */
export const ropeStretched = (speeds: readonly number[], trained: number, factor: number, stretch: RopeStretch): readonly number[] =>
  speeds.map((w) => (stretch === "all" || (stretch === "slow" && !ropeFullTurn(w, trained)) ? w / factor : w));

/** The speeds a design uses for the long text. */
export const positionSpeeds = (design: PositionDesign): readonly number[] => ropeStretched(ropeSpeeds(ROPE.pairs, design.base), ROPE.trained, ROPE.reads / ROPE.trained, design.stretch);

/** Turn every pair (v[0], v[1]), (v[2], v[3]), … of a vector by position × its speed. Lengths stay the same. */
export function ropeTurn(vector: readonly number[], position: number, speeds: readonly number[]): readonly number[] {
  return speeds.flatMap((w, i) => {
    const [x, y, c, s] = [vector[2 * i]!, vector[2 * i + 1]!, Math.cos(position * w), Math.sin(position * w)];
    return [x * c - y * s, x * s + y * c];
  });
}

/** The arrow of one pair for the example word at a position, as [along the start direction, across it]. */
export function positionArrow(method: PositionMethod, speed: number, position: number): readonly [number, number] {
  if (method === "none") return [1, 0];
  const [c, s] = [Math.cos(position * speed), Math.sin(position * speed)];
  return method === "rope" ? [c, s] : [1 + c, s];
}

/** What each pair adds to the score of the same word at two positions, scaled so that the most is 1. */
export function pairScores(method: PositionMethod, speeds: readonly number[], a: number, b: number): readonly number[] {
  const most = method === "added" ? 4 : 1;
  return speeds.map((w) => {
    const [p, q] = [positionArrow(method, w, a), positionArrow(method, w, b)];
    return (p[0] * q[0] + p[1] * q[1]) / most;
  });
}

export const positionScore = (method: PositionMethod, speeds: readonly number[], a: number, b: number): number => pairScores(method, speeds, a, b).reduce((sum, x) => sum + x, 0) / speeds.length;

/**
 * "dog bites man": the head at "bites" (position 1) looks for a noun one place back, at position 0.
 * Returns how its attention splits between the noun before it and the noun after it.
 */
export function nounBefore(design: PositionDesign): readonly [number, number] {
  const speeds = positionSpeeds(design);
  const [before, after] = [0, 2].map((at) => Math.exp(ROPE.sharpness * positionScore(design.method, speeds, 0, at))) as [number, number];
  return [before / (before + after), after / (before + after)];
}

export interface PositionReport {
  /** How much the score falls when the other word is one place further away. */
  readonly step: number;
  /** Largest change in score when both words move together, by up to 64 places, 3 apart. */
  readonly drift: number;
  /** Turns the slowest pair makes over the long text. */
  readonly slowestTurns: number;
  /** Pairs that reach angles in the long text which never came up in training. */
  readonly unseen: number;
}

export function positionReport(design: PositionDesign): PositionReport {
  const speeds = positionSpeeds(design);
  const score = (a: number, b: number) => positionScore(design.method, speeds, a, b);
  const together = Array.from({ length: 65 }, (_, a) => score(a, a + 3));
  const turning = design.method !== "none";
  const trained = ropeSpeeds(ROPE.pairs, design.base);
  return {
    step: score(0, 0) - score(0, 1),
    drift: Math.max(...together) - Math.min(...together),
    slowestTurns: turning ? (speeds.at(-1)! * ROPE.reads) / TURN : 0,
    unseen: turning ? speeds.filter((w, i) => !ropeFullTurn(trained[i]!, ROPE.trained) && w * ROPE.reads > trained[i]! * ROPE.trained + 1e-9).length : 0,
  };
}
