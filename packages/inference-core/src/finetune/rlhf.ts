import { seededRandom } from "../random.js";
import { softmax } from "../sampling/softmax.js";
import { klNats } from "./preference.js";

/**
 * RLHF on a small set of answers. An answer has some right steps (0 to 4) and some extra sentences (0 to 9).
 * People compare pairs, a reward model learns from their choices, and a policy is trained toward that reward.
 */
export const RLHF = { right: 4, extra: 9, best: 2, noise: 1, batch: 64, rate: 0.03, record: 5, decay: 0.02, rounds: 4 } as const;

export interface RlAnswer {
  readonly right: number;
  readonly extra: number;
}

/** Every answer the model can give: right steps first, then extra sentences. */
export const RL_ANSWERS: readonly RlAnswer[] = Array.from({ length: (RLHF.right + 1) * (RLHF.extra + 1) }, (_, i) => ({ right: Math.floor(i / (RLHF.extra + 1)), extra: i % (RLHF.extra + 1) }));

/** How good an answer really is: a point per right step, less the further it is from two extra sentences. */
export const trueQuality = ({ right, extra }: RlAnswer): number => right - 0.1 * (extra - RLHF.best) ** 2;

/** What the reward model and the policy see of an answer. Both can only learn a price per right step and per extra sentence. */
export const rlFeatures = ({ right, extra }: RlAnswer): readonly number[] => [right, extra];
const FEATURES = RL_ANSWERS.map(rlFeatures);
const TRUTH = RL_ANSWERS.map(trueQuality);
const SIZE = FEATURES[0]!.length;

/** The model before training: mostly short answers with one or two right steps. */
const START_LOGITS = RL_ANSWERS.map(({ right, extra }) => -((right - 1.5) ** 2) / 2 - (extra - 1.5) ** 2 / 2);
export const RL_START: readonly number[] = softmax(START_LOGITS);

const dot = (a: readonly number[], b: readonly number[]) => a.reduce((sum, x, i) => sum + x * b[i]!, 0);
const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));
const mean = (p: readonly number[], values: readonly number[]) => dot(p, values);

export const rewardScores = (weights: readonly number[]): number[] => FEATURES.map((f) => dot(weights, f));
export const policyOdds = (theta: readonly number[]): number[] => softmax(START_LOGITS.map((z, i) => z + dot(theta, FEATURES[i]!)));

/** The chance that people choose the first answer. They like extra sentences more than they should. */
export const chooseChance = (a: RlAnswer, b: RlAnswer, taste: number): number => sigmoid((trueQuality(a) + taste * a.extra - trueQuality(b) - taste * b.extra) / RLHF.noise);

/** An answer drawn with probability p. */
export function drawAnswer(p: readonly number[], random: () => number): number {
  let left = random();
  for (let i = 0; i < p.length; i++) if ((left -= p[i]!) < 0) return i;
  return p.length - 1;
}

export type Choice = readonly [chosen: number, other: number];

/**
 * Fit the reward model: minimise the mean of −ln σ(reward of the chosen − reward of the other), plus a small weight decay.
 * The loss has one lowest point, so Newton's method finds it in a few steps.
 */
export function fitReward(choices: readonly Choice[], decay: number = RLHF.decay): number[] {
  let w = Array<number>(SIZE).fill(0);
  if (choices.length === 0) return w;
  const gaps = choices.map(([a, b]) => FEATURES[a]!.map((x, i) => x - FEATURES[b]![i]!));
  for (let step = 0; step < 12; step++) {
    const g = w.map((x) => decay * x);
    const h = w.map((_, i) => w.map((_, j) => (i === j ? decay : 0)));
    for (const d of gaps) {
      const p = sigmoid(dot(w, d));
      for (let i = 0; i < SIZE; i++) {
        g[i]! -= ((1 - p) * d[i]!) / gaps.length;
        for (let j = 0; j < SIZE; j++) h[i]![j]! += (p * (1 - p) * d[i]! * d[j]!) / gaps.length;
      }
    }
    const move = solve(h, g);
    w = w.map((x, i) => x - move[i]!);
  }
  return w;
}

function solve(matrix: readonly (readonly number[])[], right: readonly number[]): number[] {
  const m = matrix.map((row, i) => [...row, right[i]!]);
  for (let i = 0; i < m.length; i++) {
    for (let r = i + 1; r < m.length; r++) {
      const f = m[r]![i]! / m[i]![i]!;
      for (let c = i; c <= m.length; c++) m[r]![c]! -= f * m[i]![c]!;
    }
  }
  const x = Array<number>(m.length).fill(0);
  for (let i = m.length - 1; i >= 0; i--) x[i] = (m[i]![m.length]! - m[i]!.slice(i + 1, m.length).reduce((s, v, k) => s + v * x[i + 1 + k]!, 0)) / m[i]![i]!;
  return x;
}

export interface RlhfDesign {
  /** Comparisons by people, all together. */
  readonly labels: number;
  /** 1: all before training. More: in equal parts, each on answers of the model as it is by then. */
  readonly rounds: number;
  /** How much people like one more extra sentence, in points. */
  readonly taste: number;
  /** Price of moving away from the start. */
  readonly beta: number;
  readonly steps: number;
}

export interface RlhfShot {
  readonly step: number;
  readonly round: number;
  readonly odds: readonly number[];
  readonly weights: readonly number[];
  readonly choices: number;
  /** Mean true quality of the answers. */
  readonly quality: number;
  /** Mean reward, on the scale of the truth, and equal to it at the start. */
  readonly reward: number;
  readonly moved: number;
}

export interface RlhfRun {
  readonly shots: readonly RlhfShot[];
  readonly choices: readonly Choice[];
}

/** One step of policy gradient: answers that score above the batch average become more likely. */
export function policyStep(theta: readonly number[], reward: readonly number[], beta: number, batch: number, rate: number, random: () => number): number[] {
  const p = policyOdds(theta);
  const drawn = Array.from({ length: batch }, () => drawAnswer(p, random));
  const score = drawn.map((i) => reward[i]! - beta * Math.log(p[i]! / RL_START[i]!));
  const average = score.reduce((a, b) => a + b, 0) / batch;
  const expected = theta.map((_, k) => FEATURES.reduce((sum, f, i) => sum + p[i]! * f[k]!, 0));
  return theta.map((t, k) => t + (rate * drawn.reduce((sum, i, n) => sum + (score[n]! - average) * (FEATURES[i]![k]! - expected[k]!), 0)) / batch);
}

export function runRlhf(design: RlhfDesign, seed = 1): RlhfRun {
  const random = seededRandom(seed);
  const choices: Choice[] = [];
  const shots: RlhfShot[] = [];
  let theta = Array<number>(SIZE).fill(0);
  let weights: number[] = [];
  let reward: number[] = [];
  let round = -1;
  const shoot = (step: number) => {
    const odds = policyOdds(theta);
    shots.push({ step, round, odds, weights, choices: choices.length, quality: mean(odds, TRUTH), reward: RLHF.noise * (mean(odds, reward) - mean(RL_START, reward)) + mean(RL_START, TRUTH), moved: klNats(odds, RL_START) });
  };
  const every = Math.ceil(design.steps / design.rounds);
  for (let step = 0; step < design.steps; step++) {
    if (step % every === 0) {
      round++;
      const p = policyOdds(theta);
      const until = Math.round((design.labels * (round + 1)) / design.rounds);
      while (choices.length < until) {
        const a = drawAnswer(p, random);
        let b = drawAnswer(p, random);
        while (b === a) b = drawAnswer(p, random);
        choices.push(random() < chooseChance(RL_ANSWERS[a]!, RL_ANSWERS[b]!, design.taste) ? [a, b] : [b, a]);
      }
      weights = fitReward(choices);
      reward = rewardScores(weights);
    }
    if (step % RLHF.record === 0) shoot(step);
    theta = policyStep(theta, reward, design.beta, RLHF.batch, RLHF.rate, random);
  }
  shoot(design.steps);
  return { shots, choices };
}

/** Draw n answers from the starting model and keep the one the reward likes best. Exact, not sampled. */
export function bestOfN(weights: readonly number[], n: number): { quality: number; reward: number; odds: number[] } {
  const reward = rewardScores(weights);
  const order = reward.map((_, i) => i).sort((a, b) => reward[a]! - reward[b]!);
  const odds = Array<number>(reward.length).fill(0);
  let below = 0;
  for (const i of order) {
    const upTo = Math.min(1, below + RL_START[i]!);
    odds[i] = upTo ** n - below ** n;
    below = upTo;
  }
  return { odds, quality: mean(odds, TRUTH), reward: RLHF.noise * (mean(odds, reward) - mean(RL_START, reward)) + mean(RL_START, TRUTH) };
}

/** Where training with a leash ends up if it runs forever: every answer gets start × e^(reward ÷ beta), scaled to add up to 1. */
export function leashedOdds(start: readonly number[], reward: readonly number[], beta: number): number[] {
  return softmax(start.map((p, i) => Math.log(p) + reward[i]! / beta));
}

/** The challenge: people who like long answers a lot, and several groups of them, so that luck does not count. */
export const CROWDS = { taste: 0.6, count: 6 } as const;

export function tryCrowds(design: Omit<RlhfDesign, "taste">): { quality: number; worst: number; moved: number } {
  const ends = Array.from({ length: CROWDS.count }, (_, i) => runRlhf({ ...design, taste: CROWDS.taste }, i + 1).shots.at(-1)!);
  return { quality: ends.reduce((a, e) => a + e.quality, 0) / ends.length, worst: Math.min(...ends.map((e) => e.quality)), moved: ends.reduce((a, e) => a + e.moved, 0) / ends.length };
}
