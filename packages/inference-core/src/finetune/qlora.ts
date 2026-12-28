import type { ModelConfig } from "@glassbox/shared-types";
import { transformerParams } from "../params/transformer.js";
import { gaussian, seededRandom } from "../random.js";
import { ADAM_FP32_BYTES, loraForModel, type LoraTarget } from "./lora.js";

/**
 * QLoRA in small form: squeeze the frozen weights into 4 bits, then train a LoRA adapter on top.
 *
 * Weights are stored block by block. A block keeps one scale, its largest absolute value, and
 * every weight becomes the nearest level × that scale. With `double`, the scales are squeezed too:
 * 8 bits each, with one 32-bit number for every 256 of them (Dettmers et al., 2023).
 */
export type BaseFormat = "float16" | "int8" | "even4" | "nf4";

export interface BaseStorage {
  readonly format: BaseFormat;
  /** Weights that share one scale. */
  readonly block: number;
  /** Store the scales in 8 bits instead of 32. */
  readonly double: boolean;
}

/** The 16 levels of NF4, as in the QLoRA paper: evenly spaced quantiles of a normal distribution, scaled to end at ±1. */
export const NF4_LEVELS: readonly number[] = [-1, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0, 0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1];

const evenly = (top: number): number[] => Array.from({ length: 2 * top + 1 }, (_, i) => (i - top) / top);

/** The values a weight can take, as a share of its block's scale. Empty for float16, which is close enough to exact here. */
export const BASE_LEVELS: Readonly<Record<BaseFormat, readonly number[]>> = { float16: [], int8: evenly(127), even4: evenly(7), nf4: NF4_LEVELS };

/** 32-bit scales are squeezed in groups of this many. */
export const SCALE_GROUP = 256;

export function nearestLevel(levels: readonly number[], x: number): number {
  let best = 0;
  for (let i = 1; i < levels.length; i++) if (Math.abs(levels[i]! - x) < Math.abs(levels[best]! - x)) best = i;
  return best;
}

/** One scale per block: the largest absolute weight, squeezed to 8 bits if `double`. */
export function blockScales(weights: readonly number[], { block, double }: BaseStorage): number[] {
  const scales = Array.from({ length: Math.ceil(weights.length / block) }, (_, b) => weights.slice(b * block, (b + 1) * block).reduce((m, w) => Math.max(m, Math.abs(w)), 0));
  if (!double) return scales;
  return scales.map((s, i) => {
    const start = i - (i % SCALE_GROUP);
    const top = Math.max(...scales.slice(start, start + SCALE_GROUP));
    return top === 0 ? 0 : (Math.round((s / top) * 255) / 255) * top;
  });
}

/** What the weights look like after a round trip through storage. */
export function storeWeights(weights: readonly number[], storage: BaseStorage): number[] {
  if (storage.format === "float16") return [...weights];
  const levels = BASE_LEVELS[storage.format];
  const scales = blockScales(weights, storage);
  return weights.map((w, i) => {
    const scale = scales[Math.floor(i / storage.block)]!;
    return scale === 0 ? 0 : levels[nearestLevel(levels, w / scale)]! * scale;
  });
}

/** Bits per weight, with its share of the scales. */
export function storedBits({ format, block, double }: BaseStorage): number {
  if (format === "float16") return 16;
  return (format === "int8" ? 8 : 4) + (double ? 8 / block + 32 / (block * SCALE_GROUP) : 32 / block);
}

const norm = (list: readonly number[]) => Math.sqrt(list.reduce((s, x) => s + x * x, 0));
/** ‖a − b‖ ÷ ‖b‖ */
export const relativeGap = (a: readonly number[], b: readonly number[]): number => norm(a.map((x, i) => x - b[i]!)) / norm(b);

/* ── A model of two layers that really trains ────────────────────────── */

export const TUNE = { size: 16, taskRank: 2, taskShare: 0.3, rate: 0.15, steps: 300, huge: 10, hugeAt: 37 } as const;

type Flat = readonly number[];
/** Row-major product of n × k and k × m. */
function times(a: Flat, b: Flat, n: number, k: number, m: number): number[] {
  const out = new Array<number>(n * m).fill(0);
  for (let i = 0; i < n; i++) for (let l = 0; l < k; l++) for (let j = 0, x = a[i * k + l]!; j < m; j++) out[i * m + j]! += x * b[l * m + j]!;
  return out;
}
const flip = (a: Flat, n: number, m: number): number[] => Array.from({ length: n * m }, (_, i) => a[(i % n) * m + Math.floor(i / n)]!);
const plus = (a: Flat, b: Flat, k = 1): number[] => a.map((x, i) => x + k * b[i]!);

export interface TuneProblem {
  /** The pretrained weights of both layers, 16 × 16 each. */
  readonly base: readonly [Flat, Flat];
  /** The weights that would solve the new task: base plus a change of rank 2. */
  readonly goal: readonly [Flat, Flat];
}

/** Bell-shaped weights, as trained layers usually have. `huge` makes one weight of layer 1 ten times the usual size. */
export function tuneProblem(seed: number, huge: boolean): TuneProblem {
  const random = seededRandom(seed);
  const { size: n } = TUNE;
  const draw = (count: number, std: number) => Array.from({ length: count }, () => gaussian(random) * std);
  const std = 1 / Math.sqrt(n);
  const base = [draw(n * n, std), draw(n * n, std)] as const;
  const change = () => {
    const raw = times(draw(n * TUNE.taskRank, 1), draw(n * TUNE.taskRank, 1), n, TUNE.taskRank, n);
    return raw.map((x) => (x * TUNE.taskShare * std * n) / norm(raw));
  };
  const deltas = [change(), change()] as const;
  if (huge) base[0][TUNE.hugeAt] = TUNE.huge * std;
  return { base, goal: [plus(base[0], deltas[0]), plus(base[1], deltas[1])] };
}

export interface TuneRun {
  /** The frozen weights as stored. */
  readonly stored: readonly [Flat, Flat];
  /** How far the answers are from the new task's, before each step and after the last: ‖got − wanted‖ ÷ ‖wanted‖. */
  readonly errors: readonly number[];
  /** B · A of both layers at some moments: `every` steps apart, starting at 0. */
  readonly adapters: readonly (readonly [Flat, Flat])[];
  readonly every: number;
  /** How far the stored model is from the original one on its old task, before any training. */
  readonly damage: number;
}

/**
 * Trains B and A of both layers with plain gradient descent; the stored weights never change.
 * The model is y = M₂ · M₁ · x with M = stored + B · A. There is no activation, so for evenly spread
 * inputs the average loss is exactly ‖M₂M₁ − goal‖² ÷ n, and its gradient can be written down
 * (constant factors are folded into the learning rate).
 */
export function tuneAdapter(problem: TuneProblem, storage: BaseStorage, rank: number, seed = 1, steps: number = TUNE.steps): TuneRun {
  const { size: n } = TUNE;
  const every = 10;
  const stored = [storeWeights(problem.base[0], storage), storeWeights(problem.base[1], storage)] as const;
  const want = times(problem.goal[1], problem.goal[0], n, n, n);
  const old = times(problem.base[1], problem.base[0], n, n, n);
  const random = seededRandom(1000 + seed);
  // A starts random and B at zero, so training starts from the stored model.
  const a = [0, 1].map(() => Array.from({ length: rank * n }, () => gaussian(random) / Math.sqrt(n)));
  const b = [0, 1].map(() => new Array<number>(n * rank).fill(0));
  const errors: number[] = [];
  const adapters: [number[], number[]][] = [];
  for (let step = 0; step <= steps; step++) {
    const change = [times(b[0]!, a[0]!, n, rank, n), times(b[1]!, a[1]!, n, rank, n)] as [number[], number[]];
    const m1 = plus(stored[0], change[0]);
    const m2 = plus(stored[1], change[1]);
    const gap = plus(times(m2, m1, n, n, n), want, -1);
    errors.push(norm(gap) / norm(want));
    if (step % every === 0) adapters.push(change);
    if (step === steps) break;
    // The blame for layer 1 has to pass through layer 2, frozen weights included.
    const blame = [times(flip(m2, n, n), gap, n, n, n), times(gap, flip(m1, n, n), n, n, n)];
    for (const l of [0, 1]) {
      const db = times(blame[l]!, flip(a[l]!, rank, n), n, n, rank);
      const da = times(flip(b[l]!, n, rank), blame[l]!, rank, n, n);
      b[l] = plus(b[l]!, db, -TUNE.rate);
      a[l] = plus(a[l]!, da, -TUNE.rate);
    }
  }
  return { stored, errors, adapters, every, damage: norm(plus(times(stored[1], stored[0], n, n, n), old, -1)) / norm(old) };
}

/* ── What it takes on a real model ───────────────────────────────────── */

export interface TuneMemory {
  readonly frozen: number;
  readonly trained: number;
  readonly total: number;
  readonly trainable: number;
}

/**
 * Bytes for the weights, gradients and Adam state. Activations come on top.
 * Only the attention and MLP matrices are squeezed; embeddings, output layer and norms stay in 16 bits.
 */
export function tuneMemory(model: ModelConfig, storage: BaseStorage, rank: number, targets: readonly LoraTarget[]): TuneMemory {
  const p = transformerParams(model);
  const matrices = model.numLayers * (p.attention.total + p.mlp);
  const { trainable } = loraForModel(model, rank, targets);
  const frozen = (matrices * storedBits(storage) + (p.total - matrices) * 16) / 8;
  const trained = trainable * ADAM_FP32_BYTES;
  return { frozen, trained, total: frozen + trained, trainable };
}
