import { gaussian, seededRandom } from "../random.js";

/** Four ways to turn a gradient into a step, racing on landscapes of two weights. */
export type OptimizerId = "sgd" | "momentum" | "rmsprop" | "adam";
export type RateSchedule = "constant" | "warmup" | "cosine" | "warmupCosine";
export type SlopeId = "bowl" | "ravine" | "curved" | "saddle";

export interface Slope {
  readonly name: string;
  readonly height: (x: number, y: number) => number;
  readonly gradient: (x: number, y: number) => readonly [number, number];
  readonly start: readonly [number, number];
  /** Lowest point, for the picture. */
  readonly goal: readonly [number, number];
  /** Shown part of the plane: left, right, bottom, top. */
  readonly view: readonly [number, number, number, number];
}

const quad = (a: number, b: number) => ({ height: (x: number, y: number) => (a * x * x + b * y * y) / 2, gradient: (x: number, y: number) => [a * x, b * y] as const });

export const SLOPES: Readonly<Record<SlopeId, Slope>> = {
  bowl: { name: "Round bowl", ...quad(1, 1), start: [-2.2, 1.3], goal: [0, 0], view: [-3, 3, -2, 2] },
  /** Forty times steeper across than along. */
  ravine: { name: "Ravine", ...quad(0.45, 18), start: [-2.6, 1], goal: [0, 0], view: [-3, 3, -2, 2] },
  /** Rosenbrock's valley, scaled down: easy to enter, slow to follow. */
  curved: {
    name: "Curved valley",
    height: (x, y) => 0.25 * (1 - x) ** 2 + 5 * (y - x * x / 2) ** 2,
    gradient: (x, y) => [-0.5 * (1 - x) - 10 * x * (y - (x * x) / 2), 10 * (y - (x * x) / 2)],
    start: [-2, 0.2],
    goal: [1, 0.5],
    view: [-3, 3, -1.4, 2.6],
  },
  /** Flat in the middle, with a way down on either side. */
  saddle: {
    name: "Saddle",
    height: (x, y) => 1 + x * x - y * y / 2 + y ** 4 / 16,
    gradient: (x, y) => [2 * x, -y + y ** 3 / 4],
    start: [-2.2, 0.02],
    goal: [0, 2],
    view: [-3, 3, -2.6, 2.6],
  },
};

/** One weight in one step: what came in, what the optimizer remembers, and how far it moves. */
export interface WeightStep {
  readonly gradient: number;
  /** Running mean of the gradients (momentum: running sum). null if this optimizer keeps none. */
  readonly mean: number | null;
  /** Typical size of the gradient, by which the step is divided. null if this optimizer keeps none. */
  readonly size: number | null;
  readonly move: number;
}

export interface OptimizerRun {
  readonly steps: readonly (readonly [WeightStep, WeightStep])[];
  readonly points: readonly (readonly [number, number])[];
  readonly heights: readonly number[];
  /** Learning rate used for each step. */
  readonly rates: readonly number[];
  /** Left the picture for good: the numbers grow without end. */
  readonly blewUp: boolean;
}

export interface OptimizerDesign {
  readonly optimizer: OptimizerId;
  readonly rate: number;
  readonly schedule: RateSchedule;
  /** Standard deviation of the noise a small batch adds to each gradient. */
  readonly noise: number;
  /** The loss, and so every gradient, is multiplied by this. The lowest point stays where it is. */
  readonly scale: number;
}

export const RACE = { steps: 200, warmup: 20, beta1: 0.9, beta2: 0.99 } as const;

/** Share of the full learning rate at a step, counted from 1. */
export function rateAt(schedule: RateSchedule, step: number, steps: number, warmup: number): number {
  const warm = schedule === "warmup" || schedule === "warmupCosine" ? warmup : 0;
  if (step <= warm) return step / warm;
  if (schedule === "constant" || schedule === "warmup") return 1;
  return (1 + Math.cos((Math.PI * (step - warm)) / (steps - warm))) / 2;
}

/** One weight's memory: a running mean of its gradients and of their squares. */
export interface OptimizerMemory {
  readonly m: number;
  readonly v: number;
}

/** How far one weight moves, and what is remembered. `step` counts from 1. */
export function optimizerStep(optimizer: OptimizerId, gradient: number, { m, v }: OptimizerMemory, step: number, rate: number): OptimizerMemory & WeightStep {
  const { beta1, beta2 } = RACE;
  if (optimizer === "sgd") return { m, v, gradient, mean: null, size: null, move: -rate * gradient };
  if (optimizer === "momentum") {
    const sum = beta1 * m + gradient;
    return { m: sum, v, gradient, mean: sum, size: null, move: -rate * sum };
  }
  const square = beta2 * v + (1 - beta2) * gradient * gradient;
  // Both means start at 0 and are too small at first; dividing by 1 − βᵗ corrects them.
  const size = Math.sqrt(square / (1 - beta2 ** step));
  if (optimizer === "rmsprop") return { m, v: square, gradient, mean: null, size, move: (-rate * gradient) / (size + 1e-8) };
  const running = beta1 * m + (1 - beta1) * gradient;
  const mean = running / (1 - beta1 ** step);
  return { m: running, v: square, gradient, mean, size, move: (-rate * mean) / (size + 1e-8) };
}

export function runOptimizer(slope: Slope, design: OptimizerDesign, seed = 1, count: number = RACE.steps): OptimizerRun {
  const random = seededRandom(seed);
  const noisy = (g: number) => design.scale * (g + gaussian(random) * design.noise);
  let [x, y] = slope.start;
  let memory: [OptimizerMemory, OptimizerMemory] = [{ m: 0, v: 0 }, { m: 0, v: 0 }];
  const points: (readonly [number, number])[] = [[x, y]];
  const heights = [slope.height(x, y)];
  const rates: number[] = [];
  const steps: (readonly [WeightStep, WeightStep])[] = [];
  for (let step = 1; step <= count; step++) {
    const g = slope.gradient(x, y);
    const rate = design.rate * rateAt(design.schedule, step, count, RACE.warmup);
    const a = optimizerStep(design.optimizer, noisy(g[0]), memory[0], step, rate);
    const b = optimizerStep(design.optimizer, noisy(g[1]), memory[1], step, rate);
    memory = [a, b];
    x += a.move;
    y += b.move;
    rates.push(rate);
    steps.push([a, b]);
    points.push([x, y]);
    heights.push(slope.height(x, y));
    if (!(Math.abs(x) < 1e3 && Math.abs(y) < 1e3)) return { points, heights, rates, steps, blewUp: true };
  }
  return { points, heights, rates, steps, blewUp: false };
}

/** First step after which the run stays within `share` of its starting height above the lowest point. null if it never does. */
export function arrival(slope: Slope, run: OptimizerRun, share = 0.01): number | null {
  if (run.blewUp) return null;
  const low = slope.height(...slope.goal);
  const limit = low + share * (run.heights[0]! - low);
  let last = run.heights.length;
  while (last > 0 && run.heights[last - 1]! <= limit) last--;
  return last < run.heights.length ? last : null;
}

/** Mean height above the lowest point over the last tenth, as a share of the start. */
export function settledAt(slope: Slope, run: OptimizerRun): number {
  if (run.blewUp) return Infinity;
  const low = slope.height(...slope.goal);
  const tail = run.heights.slice(-Math.ceil(run.heights.length / 10));
  return (tail.reduce((a, b) => a + b, 0) / tail.length - low) / (run.heights[0]! - low);
}

export const RATE_STOPS: readonly number[] = [0.001, 0.002, 0.003, 0.005, 0.007, 0.01, 0.015, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1];

/** Close enough to the lowest point: within this share of the starting height. */
export const CLOSE_ENOUGH = 0.01;

export type RunFate = "there" | "bounces" | "slow" | "blewUp";

/** How a run ends. "bounces": it was close enough well before the end, but does not stay there. */
export function runFate(slope: Slope, run: OptimizerRun): RunFate {
  if (run.blewUp) return "blewUp";
  if (settledAt(slope, run) <= CLOSE_ENOUGH) return "there";
  const low = slope.height(...slope.goal);
  return run.heights.slice(0, -Math.ceil(run.heights.length / 10)).some((h) => h - low <= CLOSE_ENOUGH * (run.heights[0]! - low)) ? "bounces" : "slow";
}

export interface SlopeResult {
  readonly slope: SlopeId;
  readonly scale: number;
  readonly blewUp: boolean;
  /** Mean over the seeds of settledAt. */
  readonly settled: number;
}

export const TRIAL = { noise: 1, seeds: 8, scales: [0.1, 1, 10] } as const;

/** One design on every landscape and with a smaller and a larger loss, with noisy gradients and several draws of the noise. */
export function tryEverywhere(design: Omit<OptimizerDesign, "noise" | "scale">): SlopeResult[] {
  return (Object.keys(SLOPES) as SlopeId[]).flatMap((slope) =>
    TRIAL.scales.map((scale) => {
      const runs = Array.from({ length: TRIAL.seeds }, (_, i) => runOptimizer(SLOPES[slope], { ...design, noise: TRIAL.noise, scale }, i + 1));
      return { slope, scale, blewUp: runs.some((r) => r.blewUp), settled: runs.reduce((a, r) => a + settledAt(SLOPES[slope], r), 0) / runs.length };
    }),
  );
}
