import { seededRandom } from "../random.js";

export interface Interval {
  readonly low: number;
  readonly high: number;
}

/** Wilson score interval for a pass rate. Behaves sensibly at 0%, 100% and small n, unlike p ± z·SE. */
export function wilson(passes: number, n: number, z = 1.96): Interval {
  if (!Number.isInteger(n) || n < 1 || passes < 0 || passes > n) throw new RangeError(`need 0 ≤ passes ≤ n and n ≥ 1 (got ${passes} of ${n})`);
  const p = passes / n;
  const z2 = z * z;
  const centre = (p + z2 / (2 * n)) / (1 + z2 / n);
  const half = (z * Math.sqrt((p * (1 - p)) / n + z2 / (4 * n * n))) / (1 + z2 / n);
  return { low: Math.max(0, centre - half), high: Math.min(1, centre + half) };
}

/** Chance that a task which passes with probability p passes on all k independent attempts. */
export const passAll = (p: number, k: number): number => p ** k;

/** One simulated eval run: n independent tasks, each passing with probability p. Deterministic in the seed. */
export function simulateEval(p: number, n: number, seed: number): boolean[] {
  const random = seededRandom(seed);
  return Array.from({ length: n }, () => random() < p);
}

/**
 * Two models through `runs` simulated evals of n tasks each.
 * Returns, per run, passes(better) − passes(worse). Deterministic in the seed.
 */
export function scoreGaps(pBetter: number, pWorse: number, n: number, runs: number, seed: number): number[] {
  const random = seededRandom(seed);
  const gaps: number[] = [];
  for (let run = 0; run < runs; run++) {
    let better = 0;
    let worse = 0;
    for (let i = 0; i < n; i++) {
      if (random() < pBetter) better++;
      if (random() < pWorse) worse++;
    }
    gaps.push(better - worse);
  }
  return gaps;
}

/** The share of those runs in which the model with the lower true pass rate scores at least as high as the better one. */
export function wrongWinnerRate(pBetter: number, pWorse: number, n: number, runs: number, seed: number): number {
  return scoreGaps(pBetter, pWorse, n, runs, seed).filter((gap) => gap <= 0).length / runs;
}

/**
 * Tasks needed per model to detect the gap between two pass rates
 * (two-sided 5% significance, 80% power, unpaired normal approximation).
 */
export function tasksNeeded(pA: number, pB: number, zAlpha = 1.96, zBeta = 0.84): number {
  if (pA === pB) return Infinity;
  return Math.ceil(((zAlpha + zBeta) ** 2 * (pA * (1 - pA) + pB * (1 - pB))) / (pA - pB) ** 2);
}
