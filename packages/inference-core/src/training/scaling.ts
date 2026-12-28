import { gaussian, seededRandom } from "../random.js";

/**
 * Scaling laws: how low the loss gets for a model of N parameters that reads D tokens.
 *
 *   loss = E + A / N^alpha + B / D^beta
 *
 * The constants are the published re-fit of the Chinchilla runs (Besiroglu et al. 2024, arXiv 2404.10102, equation 3).
 * The original paper's own constants (Hoffmann et al. 2022) advise about 70 tokens per parameter, although that paper
 * trained with 20; the re-fit agrees with the 20. Here the law plays the part of nature: test runs follow it, plus noise.
 */
export interface ScalingLaw {
  readonly floor: number;
  readonly a: number;
  readonly alpha: number;
  readonly b: number;
  readonly beta: number;
}
export const CHINCHILLA: ScalingLaw = { floor: 1.8172, a: 482.01, alpha: 0.3478, b: 2085.43, beta: 0.3658 };

/** Reading a token forwards and backwards takes about 6 operations per parameter; writing one takes 2. */
export const TRAIN_FLOP = 6;
export const WRITE_FLOP = 2;
export const tokensFor = (budget: number, size: number): number => budget / (TRAIN_FLOP * size);

export const sizePart = (law: ScalingLaw, size: number): number => law.a / size ** law.alpha;
export const dataPart = (law: ScalingLaw, tokens: number): number => law.b / tokens ** law.beta;
export const lawLoss = (law: ScalingLaw, size: number, tokens: number): number => law.floor + sizePart(law, size) + dataPart(law, tokens);

/** What repeated text is worth: the data part of the formula in Muennighoff et al. 2023 (arXiv 2305.16264). */
export const REPEAT_LIMIT = 15.4;
export function worthOf(read: number, text: number): number {
  if (read <= text) return read;
  return text * (1 + REPEAT_LIMIT * (1 - Math.exp(-(read / text - 1) / REPEAT_LIMIT)));
}
/** The other way round: how much must be read to be worth this many new tokens? Infinity if no amount will do. */
export function readFor(worth: number, text: number): number {
  if (worth <= text) return worth;
  const left = 1 - (worth / text - 1) / REPEAT_LIMIT;
  return left <= 0 ? Infinity : text * (1 - REPEAT_LIMIT * Math.log(left));
}

/** The size with the lowest loss on a budget, if there is always new text. Where both parts fall equally fast. */
export const bestSize = (law: ScalingLaw, budget: number): number => (((law.alpha * law.a) / (law.beta * law.b)) * (budget / TRAIN_FLOP) ** law.beta) ** (1 / (law.alpha + law.beta));
export const bestLoss = (law: ScalingLaw, budget: number): number => {
  const size = bestSize(law, budget);
  return lawLoss(law, size, tokensFor(budget, size));
};
/** The budget that reaches this loss with the best split and new text. */
export function budgetForLoss(law: ScalingLaw, loss: number): number {
  let [low, high] = [10, 40];
  for (let i = 0; i < 60; i++) {
    const mid = (low + high) / 2;
    if (bestLoss(law, 10 ** mid) > loss) low = mid;
    else high = mid;
  }
  return 10 ** high;
}

/* ── Test runs and the fit ───────────────────────────────────────────── */

export interface TestRun {
  readonly size: number;
  readonly tokens: number;
  readonly budget: number;
  readonly loss: number;
}
/** Two runs of the same size on the same text do not end at the same loss. */
export const RUN_NOISE = 0.005;
export const TEST_LEVELS = 4;

/** Test runs on four budgets up to the largest, a hundredfold apart, each split from 2 to 200 tokens per parameter. */
export function testRuns(count: number, largest: number, seed: number, law: ScalingLaw = CHINCHILLA): TestRun[] {
  const random = seededRandom(seed);
  const each = count / TEST_LEVELS;
  return Array.from({ length: count }, (_, i) => {
    const budget = largest * 100 ** (Math.floor(i / each) / (TEST_LEVELS - 1) - 1);
    const perParameter = 2 * 100 ** ((i % each) / (each - 1));
    const size = Math.sqrt(budget / (TRAIN_FLOP * perParameter));
    const tokens = size * perParameter;
    return { size, tokens, budget, loss: lawLoss(law, size, tokens) + RUN_NOISE * gaussian(random) };
  });
}

/** Least squares for loss = E + A·x + B·y, with A and B at least zero. Centred, so two unknowns remain. */
function linear(xs: readonly number[], ys: readonly number[], ls: readonly number[]): { floor: number; a: number; b: number; error: number } {
  const n = ls.length;
  const mean = (v: readonly number[]) => v.reduce((s, x) => s + x, 0) / n;
  const [mx, my, ml] = [mean(xs), mean(ys), mean(ls)];
  let [xx, yy, xy, xl, yl] = [0, 0, 0, 0, 0];
  for (let i = 0; i < n; i++) {
    const [x, y, l] = [xs[i]! - mx, ys[i]! - my, ls[i]! - ml];
    xx += x * x;
    yy += y * y;
    xy += x * y;
    xl += x * l;
    yl += y * l;
  }
  const det = xx * yy - xy * xy;
  let a = (xl * yy - yl * xy) / det;
  let b = (yl * xx - xl * xy) / det;
  if (a < 0) [a, b] = [0, yl / yy];
  else if (b < 0) [a, b] = [xl / xx, 0];
  const floor = ml - a * mx - b * my;
  let error = 0;
  for (let i = 0; i < n; i++) error += (ls[i]! - floor - a * xs[i]! - b * ys[i]!) ** 2;
  return { floor, a, b, error };
}

/** Fit all five numbers of the law to runs: search the two exponents, and solve the other three exactly each time. */
export function fitLaw(runs: readonly Pick<TestRun, "size" | "tokens" | "loss">[]): ScalingLaw {
  const logN = runs.map((r) => Math.log(r.size));
  const logD = runs.map((r) => Math.log(r.tokens));
  const ls = runs.map((r) => r.loss);
  const shiftN = Math.min(...logN);
  const shiftD = Math.min(...logD);
  let best = { alpha: 0.4, beta: 0.4, error: Infinity, floor: 0, a: 0, b: 0 };
  let half = 0.35;
  for (let round = 0; round < 14; round++, half *= 0.5) {
    const { alpha: midA, beta: midB } = best;
    for (let i = -6; i <= 6; i++)
      for (let j = -6; j <= 6; j++) {
        const alpha = Math.max(0.02, midA + (i / 6) * half);
        const beta = Math.max(0.02, midB + (j / 6) * half);
        const part = linear(logN.map((v) => Math.exp(-alpha * (v - shiftN))), logD.map((v) => Math.exp(-beta * (v - shiftD))), ls);
        if (part.error < best.error) best = { alpha, beta, ...part };
      }
  }
  return { floor: best.floor, a: best.a * Math.exp(best.alpha * shiftN), alpha: best.alpha, b: best.b * Math.exp(best.beta * shiftD), beta: best.beta };
}

/* ── A whole plan ────────────────────────────────────────────────────── */

/** Assumed prices: a GPU for $2 an hour that does 4·10^14 useful operations a second in training and 10^14 when it writes. */
export const GPU_HOUR = 2;
export const TRAIN_SPEED = 4e14;
export const WRITE_SPEED = 1e14;
export const trainDollars = (operations: number): number => (operations / TRAIN_SPEED / 3600) * GPU_HOUR;
export const writeDollars = (size: number, tokens: number): number => ((WRITE_FLOP * size * tokens) / WRITE_SPEED / 3600) * GPU_HOUR;

export interface ScalingPlan {
  /** Operations for the big run. */
  readonly budget: number;
  /** Parameters. */
  readonly size: number;
  /** Number of test runs and operations of the largest one. */
  readonly tests: number;
  readonly largest: number;
}
export interface ScalingWorld {
  /** Tokens of different text that exist. */
  readonly text: number;
  /** Tokens the model will write in its life. */
  readonly traffic: number;
}
export interface ScalingResult {
  readonly runs: readonly TestRun[];
  readonly law: ScalingLaw;
  readonly tokens: number;
  readonly passes: number;
  readonly loss: number;
  readonly predicted: number;
  /** The share of the big run's budget that the best split would need for the same loss, with new text. */
  readonly needed: number;
  readonly testShare: number;
  readonly dollars: { readonly tests: number; readonly training: number; readonly writing: number; readonly total: number };
}

export function runScaling(plan: ScalingPlan, world: ScalingWorld, seed: number): ScalingResult {
  const runs = testRuns(plan.tests, plan.largest, seed);
  const law = fitLaw(runs);
  const tokens = tokensFor(plan.budget, plan.size);
  const worth = worthOf(tokens, world.text);
  const loss = lawLoss(CHINCHILLA, plan.size, worth);
  const spent = runs.reduce((s, r) => s + r.budget, 0);
  const [tests, training, writing] = [trainDollars(spent), trainDollars(plan.budget), writeDollars(plan.size, world.traffic)];
  return { runs, law, tokens, passes: tokens / world.text, loss, predicted: lawLoss(law, plan.size, worth), needed: budgetForLoss(CHINCHILLA, loss) / plan.budget, testShare: spent / plan.budget, dollars: { tests, training, writing, total: tests + training + writing } };
}

/** Training a model of this size until it reaches the loss: tokens to read, or Infinity if it never gets there. */
export function tokensToReach(loss: number, size: number, text: number, law: ScalingLaw = CHINCHILLA): number {
  const left = loss - law.floor - sizePart(law, size);
  return left <= 0 ? Infinity : readFor((law.b / left) ** (1 / law.beta), text);
}

/** The loss of a run with this budget and size, when only `text` tokens of different text exist. */
export const lossOn = (budget: number, size: number, text: number, law: ScalingLaw = CHINCHILLA): number => lawLoss(law, size, worthOf(tokensFor(budget, size), text));

/* ── The challenge ───────────────────────────────────────────────────── */

/** Every design is judged in the same world, and its fit is tried on six sets of test runs. */
export const CHALLENGE_WORLD: ScalingWorld = { text: 2e12, traffic: 1e13 };
export const CHALLENGE_SEEDS = [1, 2, 3, 4, 5, 6] as const;
export const CHALLENGE = { loss: 1.975, dollars: 5.5e6, miss: 0.02, testShare: 0.01 } as const;

export interface ScalingVerdict {
  readonly loss: number;
  readonly dollars: number;
  /** The largest miss of the fitted law at the big run, over the six sets of test runs. */
  readonly miss: number;
  readonly testShare: number;
}
export function judgePlan(plan: ScalingPlan): ScalingVerdict {
  const results = CHALLENGE_SEEDS.map((seed) => runScaling(plan, CHALLENGE_WORLD, seed));
  const first = results[0]!;
  return { loss: first.loss, dollars: first.dollars.total, miss: Math.max(...results.map((r) => Math.abs(r.predicted - r.loss))), testShare: first.testShare };
}
export const planPasses = (v: ScalingVerdict): boolean => v.loss <= CHALLENGE.loss && v.dollars <= CHALLENGE.dollars && v.miss <= CHALLENGE.miss && v.testShare <= CHALLENGE.testShare;
