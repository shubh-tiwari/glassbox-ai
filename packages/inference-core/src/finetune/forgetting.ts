/**
 * Forgetting: a small network can draw three parts of a line. It is then trained on a fourth part only, and the first
 * three get worse, because the same weights draw all of them. Every way to protect them here is the real one: small
 * steps, old examples mixed in, a pull back to the old weights (all alike, or by importance), training only some of the
 * weights, and mixing old and new weights afterwards.
 *
 * The network is y = w3 · bend(W2 · bend(w1 · x + b1) + b2) + b3, with 16 neurons in each layer.
 *
 * Training blows up the smallest differences, and browsers do not agree on the last digit of sin, exp, log or tanh.
 * So training itself uses only + - * / and square roots, which are exact everywhere, and all else is rounded first.
 */
import { gaussian, seededRandom } from "../random.js";

export const NEURONS = 16;
const N = NEURONS;
/** Where the parts of the weight list begin: w1, b1, W2 (row by row), b2, w3, b3. */
const B1 = N;
const W2 = 2 * N;
const B2 = W2 + N * N;
const W3 = B2 + N;
const B3 = W3 + N;
export const FORGET_WEIGHTS = B3 + 1;
/** The layer that each weight belongs to: 0, 1 or 2. */
export const layerOf = (i: number): 0 | 1 | 2 => (i < W2 ? 0 : i < W3 ? 1 : 2);

/** The same in every browser. */
const exact = (v: number) => Math.round(v * 2 ** 24) / 2 ** 24;
/** A smooth step from -1 to 1, much like tanh. Its slope is (1 - bend²) to the power of 1.5. */
const bend = (v: number) => v / Math.sqrt(1 + v * v);
const slopeOf = (h: number) => (1 - h * h) * Math.sqrt(1 - h * h);

/* ── The four parts of the line ──────────────────────────────────────── */

export const PARTS = ["A", "B", "C", "D"] as const;
/** Every part is a quarter of the way from -1 to 1. The last one is new. */
export const partRange = (part: number): readonly [number, number] => [-1 + part / 2, -0.5 + part / 2];
export const trueLine = (x: number): number => exact(0.45 * Math.sin(5.2 * x + 0.6) + 0.28 * Math.sin(11 * x) - 0.15 * x + 1.1 * Math.exp(-(((x - 0.78) / 0.12) ** 2)));
/** An answer counts as right if it is this close. */
export const CLOSE = 0.1;

/* ── The network ─────────────────────────────────────────────────────── */

const h1 = new Float64Array(N);
const h2 = new Float64Array(N);
const d2 = new Float64Array(N);
/** The network's answer. Leaves the numbers of both layers in h1 and h2. */
export function draw(w: Float64Array, x: number): number {
  for (let i = 0; i < N; i++) h1[i] = bend(w[i]! * x + w[B1 + i]!);
  let y = w[B3]!;
  let k = W2;
  for (let j = 0; j < N; j++) {
    let s = w[B2 + j]!;
    for (let i = 0; i < N; i++) s += w[k++]! * h1[i]!;
    y += w[W3 + j]! * (h2[j] = bend(s));
  }
  return y;
}
/** Adds slope * (how the last answer of `draw` changes with each weight) to g. */
function addSlope(w: Float64Array, x: number, slope: number, g: Float64Array): void {
  g[B3]! += slope;
  for (let j = 0; j < N; j++) {
    g[W3 + j]! += slope * h2[j]!;
    const d = (d2[j] = slope * w[W3 + j]! * slopeOf(h2[j]!));
    g[B2 + j]! += d;
    const row = W2 + j * N;
    for (let i = 0; i < N; i++) g[row + i]! += d * h1[i]!;
  }
  for (let i = 0; i < N; i++) {
    let s = 0;
    for (let j = 0; j < N; j++) s += d2[j]! * w[W2 + j * N + i]!;
    s *= slopeOf(h1[i]!);
    g[i]! += s * x;
    g[B1 + i]! += s;
  }
}
/** A job that stops now and then, so that a page can draw in between. */
export type Slices<T> = Generator<undefined, T, undefined>;
/** Does a whole job at once. */
function finish<T>(job: Slices<T>): T {
  for (;;) {
    const { done, value } = job.next();
    if (done) return value;
  }
}

/** Adam. `gradient` fills g for the values as they are. The rate falls to a tenth if `calm`. */
function* adam(values: Float64Array, steps: number, rate: number, calm: boolean, gradient: (step: number, g: Float64Array) => void, seen?: (step: number) => void): Slices<void> {
  const [m, v, g] = [0, 0, 0].map(() => new Float64Array(values.length)) as [Float64Array, Float64Array, Float64Array];
  let [left1, left2] = [1, 1];
  for (let step = 0; step < steps; step++) {
    if (step % 60 === 59) yield;
    seen?.(step);
    g.fill(0);
    gradient(step, g);
    const lr = calm ? rate * exact(0.55 + 0.45 * Math.cos((Math.PI * step) / steps)) : rate;
    left1 *= 0.9;
    left2 *= 0.99;
    const [up1, up2] = [1 - left1, 1 - left2];
    for (let i = 0; i < values.length; i++) {
      m[i] = 0.9 * m[i]! + 0.1 * g[i]!;
      v[i] = 0.99 * v[i]! + 0.01 * g[i]! * g[i]!;
      values[i]! -= (lr * (m[i]! / up1)) / (Math.sqrt(v[i]! / up2) + 1e-8);
    }
  }
  seen?.(steps);
}

/** A network that has learned the first three parts from as many examples as it likes. */
const bases = new Map<number, Float64Array>();
export const baseNet = (seed: number): Float64Array => bases.get(seed) ?? finish(learnOld(seed));
function* learnOld(seed: number): Slices<Float64Array> {
  let w = bases.get(seed);
  if (w) return w;
  const random = seededRandom(500 + seed);
  w = new Float64Array(FORGET_WEIGHTS);
  // The first layer starts with bends all over the line.
  for (let i = 0; i < N; i++) {
    w[i] = (i % 2 ? 1 : -1) * (3 + 5 * random());
    w[B1 + i] = -w[i]! * (-1.1 + (2.2 * (i + random())) / N);
  }
  for (let k = W2; k < B2; k++) w[k] = exact(gaussian(random)) / Math.sqrt(N);
  for (let j = 0; j < N; j++) w[W3 + j] = exact(gaussian(random)) / Math.sqrt(N);
  const net = w;
  yield* adam(w, 2500, 0.02, true, (_, g) => {
    for (let i = 0; i < 24; i++) {
      const x = -1 + (1.5 * (i + random())) / 24;
      addSlope(net, x, (2 * (draw(net, x) - trueLine(x))) / 24, g);
    }
  });
  bases.set(seed, w);
  return w;
}

/** How the answer at x changes with each weight. */
export function slopes(w: Float64Array, x: number, g = new Float64Array(FORGET_WEIGHTS)): Float64Array {
  draw(w, x);
  addSlope(w, x, 1, g);
  return g;
}

/** How much each weight matters for the old parts: the mean squared slope of the answer. The largest is 1. */
const importances = new Map<number, Float64Array>();
export function importance(seed: number): Float64Array {
  let f = importances.get(seed);
  if (f) return f;
  const w = baseNet(seed);
  f = new Float64Array(FORGET_WEIGHTS);
  const g = new Float64Array(FORGET_WEIGHTS);
  for (let i = 0; i < 300; i++) {
    g.fill(0);
    slopes(w, -1 + (1.5 * (i + 0.5)) / 300, g);
    for (let k = 0; k < g.length; k++) f[k]! += (g[k]! * g[k]!) / 300;
  }
  const top = Math.max(...f);
  for (let k = 0; k < f.length; k++) f[k]! /= top;
  importances.set(seed, f);
  return f;
}

/* ── Fine-tuning on the new part ─────────────────────────────────────── */

export type Pull = "none" | "alike" | "important";
export type Trained = "all" | "last" | "addon";
export interface ForgetDesign {
  readonly rate: number;
  readonly steps: number;
  /** Old examples that were kept, and are mixed in. */
  readonly replay: number;
  readonly pull: Pull;
  /** How hard the pull is. */
  readonly strength: number;
  /** all: every weight. last: only the last layer. addon: the old weights stay, and a thin matrix is added to W2. */
  readonly trained: Trained;
  /** How far to go from the old weights (0) to the trained ones (1). */
  readonly mix: number;
}
export const NEW_EXAMPLES = 40;

const OLD_TEST = Array.from({ length: 150 }, (_, i) => -1 + (i + 0.5) / 100);
const NEW_TEST = Array.from({ length: 50 }, (_, i) => 0.5 + (i + 0.5) / 100);
/** The share of right answers in each part. */
export function scores(w: Float64Array): number[] {
  return PARTS.map((_, p) => {
    const xs = p === 3 ? NEW_TEST : OLD_TEST.slice(p * 50, p * 50 + 50);
    return xs.filter((x) => Math.abs(draw(w, x) - trueLine(x)) < CLOSE).length / 50;
  });
}
export const oldScore = (s: readonly number[]) => (s[0]! + s[1]! + s[2]!) / 3;

export interface ForgetRun {
  readonly base: Float64Array;
  readonly newExamples: readonly number[];
  readonly oldExamples: readonly number[];
  /** Weights during training, evenly spaced, the first before and the last after it. */
  readonly nets: readonly Float64Array[];
  /** After mixing with the old weights. */
  readonly final: Float64Array;
}
export const FORGET_SHOTS = 60;
export const finetune = (design: ForgetDesign, seed: number, shots = FORGET_SHOTS): ForgetRun => finish(finetuning(design, seed, shots));
function* finetuning(design: ForgetDesign, seed: number, shots: number): Slices<ForgetRun> {
  const base = yield* learnOld(seed);
  const random = seededRandom(9000 + seed);
  const newExamples = Array.from({ length: NEW_EXAMPLES }, (_, i) => 0.5 + (0.5 * (i + random())) / NEW_EXAMPLES);
  const oldExamples = Array.from({ length: design.replay }, (_, i) => -1 + (1.5 * (i + random())) / design.replay);
  const matters = pullWeights(design.pull, seed);
  const w = Float64Array.from(base);
  const full = new Float64Array(FORGET_WEIGHTS);
  const gradient = (g: Float64Array) => {
    for (const x of newExamples) addSlope(w, x, (2 * (draw(w, x) - trueLine(x))) / NEW_EXAMPLES, g);
    for (const x of oldExamples) addSlope(w, x, (2 * (draw(w, x) - trueLine(x))) / oldExamples.length, g);
    if (matters) for (let k = 0; k < g.length; k++) g[k]! += 2 * design.strength * matters[k]! * (w[k]! - base[k]!);
  };
  const nets: Float64Array[] = [];
  const every = design.steps / shots;
  let next = 0;
  const seen = (step: number) => {
    while (next <= shots && step >= Math.round(next * every)) (nets.push(Float64Array.from(w)), next++);
  };
  if (design.trained === "addon") {
    // W2 + u v', with u at zero at first, so that nothing changes before training.
    const values = new Float64Array(2 * N);
    for (let i = 0; i < N; i++) values[N + i] = exact(gaussian(random)) / Math.sqrt(N);
    const apply = () => {
      for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) w[W2 + j * N + i] = base[W2 + j * N + i]! + values[j]! * values[N + i]!;
    };
    yield* adam(values, design.steps, design.rate, false, (_, g) => {
      full.fill(0);
      gradient(full);
      for (let j = 0; j < N; j++)
        for (let i = 0; i < N; i++) {
          const s = full[W2 + j * N + i]!;
          g[j]! += s * values[N + i]!;
          g[N + i]! += s * values[j]!;
        }
    }, (step) => (apply(), seen(step)));
  } else {
    const from = design.trained === "last" ? W3 : 0;
    yield* adam(w, design.steps, design.rate, false, (_, g) => {
      gradient(g);
      g.fill(0, 0, from);
    }, seen);
  }
  return { base, newExamples, oldExamples, nets, final: mixed(base, nets.at(-1)!, design.mix) };
}
/** Holding all alike uses the mean importance, so that both kinds of pull are equally strong on average. */
function pullWeights(pull: Pull, seed: number): Float64Array | null {
  if (pull === "none") return null;
  const f = importance(seed);
  return pull === "important" ? f : f.map(() => f.reduce((a, b) => a + b, 0) / f.length);
}
/** What the pull adds to the loss: strength * the sum of matters * (w - start)². */
export const pullCost = (w: ArrayLike<number>, start: ArrayLike<number>, matters: ArrayLike<number>, strength: number): number => {
  let sum = 0;
  for (let k = 0; k < w.length; k++) sum += matters[k]! * (w[k]! - start[k]!) ** 2;
  return strength * sum;
};
export const mixed = (a: Float64Array, b: Float64Array, mix: number): Float64Array => a.map((v, i) => v + mix * (b[i]! - v));
export const WEIGHTS_TRAINED: Readonly<Record<Trained, number>> = { all: FORGET_WEIGHTS, last: N + 1, addon: 2 * N };

/** The goals look at this many networks: another start, other examples. */
export const NETWORKS = 12;
export interface ForgetScore {
  readonly old: number;
  readonly fresh: number;
}
export function* judge(design: ForgetDesign, seed: number): Slices<ForgetScore> {
  const s = scores((yield* finetuning(design, seed, 1)).final);
  return { old: oldScore(s), fresh: s[3]! };
}
export function judgeAll(design: ForgetDesign, from = 0): ForgetScore {
  const all = Array.from({ length: NETWORKS }, (_, i) => finish(judge(design, from + i)));
  return { old: all.reduce((s, r) => s + r.old, 0) / NETWORKS, fresh: all.reduce((s, r) => s + r.fresh, 0) / NETWORKS };
}
/** Forgetting over many tasks. table[t][k] is the score on task k after learning task t: how far each old task fell from its best. */
export function meanForgetting(table: readonly (readonly number[])[]): number {
  const last = table.length - 1;
  let sum = 0;
  for (let k = 0; k < last; k++) sum += Math.max(...table.slice(k, last).map((row) => row[k]!)) - table[last]![k]!;
  return sum / last;
}
