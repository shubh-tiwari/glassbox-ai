import type { ModelConfig } from "@glassbox/shared-types";
import { transformerParams } from "../params/transformer.js";
import { gaussian, seededRandom } from "../random.js";

/**
 * Running a model whose numbers were rounded.
 *
 * A small classifier (2 inputs, two hidden layers with ReLU, 3 answers) is trained from a fixed seed.
 * Then its weights, and if wanted the values between its layers, are stored in few bits, and the
 * same questions are asked again. Biases stay in full precision, as in real engines.
 */
export const QUANT_NET = { width: 24, answers: 3, group: 8, side: 48, middle: 0.2 } as const;

export interface QuantLayer {
  readonly inputs: number;
  readonly units: number;
  /** Row by row: the weights of unit u start at u × inputs. */
  readonly weights: readonly number[];
  readonly biases: readonly number[];
}
export type QuantNet = readonly QuantLayer[];
export interface LabelledPoint {
  readonly x: readonly [number, number];
  readonly label: number;
}

export type ScaleSharing = "matrix" | "unit" | "group";
export interface QuantDesign {
  /** Bits per weight, 16 for no rounding. */
  readonly bits: number;
  /** The weights that share one scale. */
  readonly sharing: ScaleSharing;
  /** Round each weight to its nearest level, or make up for the errors so far (as GPTQ does). */
  readonly rounding: "nearest" | "answers";
  /** One layer that is stored in 8 bits, whatever `bits` says. */
  readonly keep: number | null;
  /** Bits for the values between the layers, 16 for no rounding. */
  readonly valueBits: number;
  /** Let the levels for the values start at their lowest value, instead of being the same on both sides of 0. */
  readonly shifted: boolean;
  /** The examples that set the range of the values: only from the middle of the map, or from everywhere. */
  readonly calibration: "middle" | "typical";
}

/* ── Rounding ────────────────────────────────────────────────────────── */

/** The evenly spaced levels a number can take: `step` × (code − zero), for codes from 0 to `top`. */
export interface LevelGrid {
  readonly step: number;
  readonly zero: number;
  readonly top: number;
}

/** Levels for numbers between `low` and `high`. Without a shift they reach equally far on both sides of 0, and one code stays unused. */
export function levelGrid(low: number, high: number, bits: number, shifted: boolean): LevelGrid {
  if (shifted) {
    const [from, to] = [Math.min(0, low), Math.max(0, high)]; // 0 itself must stay exact
    const top = 2 ** bits - 1;
    const step = (to - from) / top || 1;
    return { step, zero: Math.round((0 - from) / step), top };
  }
  const half = 2 ** (bits - 1) - 1;
  return { step: Math.max(Math.abs(low), Math.abs(high)) / half || 1, zero: half, top: 2 * half };
}

/** The nearest level. Numbers outside the range land on the outermost one: they are clipped. */
export const toLevel = (x: number, { step, zero, top }: LevelGrid): number => (Math.min(top, Math.max(0, Math.round(x / step) + zero)) - zero) * step;

/** How many weights of a layer share a scale. */
export const sharedBy = (layer: Pick<QuantLayer, "inputs" | "units">, sharing: ScaleSharing): number => (sharing === "matrix" ? layer.inputs * layer.units : sharing === "unit" ? layer.inputs : Math.min(QUANT_NET.group, layer.inputs));

const reach = (list: readonly number[]) => list.reduce((m, w) => Math.max(m, Math.abs(w)), 0);

/** Every weight goes to the nearest level of its matrix, unit or group. */
export function roundNearest(layer: QuantLayer, bits: number, sharing: ScaleSharing): number[] {
  if (bits >= 16) return [...layer.weights];
  const size = sharedBy(layer, sharing);
  const out: number[] = [];
  for (let start = 0; start < layer.weights.length; start += size) {
    const part = layer.weights.slice(start, start + size);
    const top = reach(part);
    const grid = levelGrid(-top, top, bits, false);
    out.push(...part.map((w) => toLevel(w, grid)));
  }
  return out;
}

/** Inverse of a symmetric positive definite matrix, by Gauss–Jordan elimination. */
export function invertMatrix(matrix: readonly (readonly number[])[]): number[][] {
  const n = matrix.length;
  const a = matrix.map((row, i) => [...row, ...row.map((_, j) => (i === j ? 1 : 0))]);
  for (let i = 0; i < n; i++) {
    const pivot = a[i]![i]!;
    for (let j = 0; j < 2 * n; j++) a[i]![j]! /= pivot;
    for (let k = 0; k < n; k++) {
      const f = a[k]![i]!;
      if (k === i || f === 0) continue;
      for (let j = 0; j < 2 * n; j++) a[k]![j]! -= f * a[i]![j]!;
    }
  }
  return a.map((row) => row.slice(n));
}

/**
 * Rounding that looks at the answers of a layer instead of its weights (GPTQ, Frantar et al., 2022).
 * Weights are rounded one input at a time. After each, the weights that are still free move a little,
 * so that the unit's sum changes as little as possible on the example inputs.
 * `watch` sees the weights after every input.
 */
export function roundForAnswers(layer: QuantLayer, bits: number, sharing: ScaleSharing, examples: readonly (readonly number[])[], watch?: (weights: readonly number[]) => void): number[] {
  if (bits >= 16) return [...layer.weights];
  const { inputs: n, units } = layer;
  // How inputs go together: products of every pair, averaged over the examples, plus a little on the diagonal.
  const together = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  for (const x of examples) for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) together[i]![j]! += (x[i]! * x[j]!) / examples.length;
  const damp = (0.01 * together.reduce((s, row, i) => s + row[i]!, 0)) / n;
  together.forEach((row, i) => (row[i]! += damp));
  const inverse = invertMatrix(together);
  const weights = [...layer.weights];
  const size = sharedBy(layer, sharing);
  const whole = sharing === "matrix" ? reach(layer.weights) : 0;
  const grids: LevelGrid[] = [];
  for (let i = 0; i < n; i++) {
    const pivot = inverse[i]![i]!;
    for (let u = 0; u < units; u++) {
      if (i % (sharing === "matrix" ? n : size) === 0) {
        const top = whole || reach(weights.slice(u * n + i, u * n + Math.min(n, i + size)));
        grids[u] = levelGrid(-top, top, bits, false);
      }
      const w = weights[u * n + i]!;
      const kept = toLevel(w, grids[u]!);
      weights[u * n + i] = kept;
      for (let j = i + 1; j < n; j++) weights[u * n + j]! -= ((w - kept) * inverse[j]![i]!) / pivot;
    }
    watch?.([...weights]);
    // Input i is settled: take it out of the inverse.
    const row = [...inverse[i]!];
    for (let j = i + 1; j < n; j++) for (let k = i + 1; k < n; k++) inverse[j]![k]! -= (row[j]! * row[k]!) / pivot;
  }
  return weights;
}

/* ── Asking the network ──────────────────────────────────────────────── */

/** What every layer puts out for one question; the last list holds the scores of the answers. Values go through their grid, if there is one. */
export function askNet(net: QuantNet, x: readonly number[], grids: readonly (LevelGrid | null)[] = []): number[][] {
  const out: number[][] = [];
  let h: readonly number[] = x;
  net.forEach(({ inputs, units, weights, biases }, l) => {
    const next = new Array<number>(units);
    const grid = grids[l];
    for (let u = 0; u < units; u++) {
      let sum = biases[u]!;
      for (let i = 0, at = u * inputs; i < inputs; i++) sum += weights[at + i]! * h[i]!;
      if (l < net.length - 1 && sum < 0) sum = 0;
      next[u] = grid ? toLevel(sum, grid) : sum;
    }
    out.push(next);
    h = next;
  });
  return out;
}

export const bestAnswer = (scores: readonly number[]): number => scores.reduce((best, s, i) => (s > scores[best]! ? i : best), 0);

/** Questions spread evenly over the map, row by row from the top. */
export const MAP_QUESTIONS: readonly (readonly [number, number])[] = Array.from({ length: QUANT_NET.side ** 2 }, (_, i) => {
  const at = (k: number) => ((k + 0.5) / QUANT_NET.side) * 2 - 1;
  return [at(i % QUANT_NET.side), -at(Math.floor(i / QUANT_NET.side))];
});

export const answerMap = (net: QuantNet, grids?: readonly (LevelGrid | null)[]): number[] => MAP_QUESTIONS.map((x) => bestAnswer(askNet(net, x, grids).at(-1)!));

/** Share of the answers that differ. */
export const changedShare = (a: readonly number[], b: readonly number[]): number => a.filter((v, i) => v !== b[i]).length / a.length;

/* ── Training it ─────────────────────────────────────────────────────── */

/** Three arms of a spiral, with some noise. */
export function spiralPoints(count: number, seed: number): LabelledPoint[] {
  const random = seededRandom(seed);
  return Array.from({ length: count }, (_, i) => {
    const label = i % QUANT_NET.answers;
    const r = 0.06 + 0.9 * Math.sqrt(random());
    const angle = (label * 2 * Math.PI) / 3 + r * 4.2 + gaussian(random) * 0.13;
    return { x: [r * Math.cos(angle), r * Math.sin(angle)], label };
  });
}

/** Adam on small batches, in full precision. Always gives the same network. */
export function trainQuantNet(points: readonly LabelledPoint[], seed = 1, steps = 1500): QuantNet {
  const random = seededRandom(seed);
  const sizes = [2, QUANT_NET.width, QUANT_NET.width, QUANT_NET.answers];
  const layers = sizes.slice(1).map((units, l) => {
    const inputs = sizes[l]!;
    const count = inputs * units + units; // biases at the end
    const p = Float64Array.from({ length: count }, (_, i) => (i < inputs * units ? gaussian(random) * Math.sqrt(2 / inputs) * (l === 2 ? 0.5 : 1) : 0));
    return { inputs, units, p, g: new Float64Array(count), m: new Float64Array(count), v: new Float64Array(count) };
  });
  const values = sizes.map((s) => new Float64Array(s));
  const batch = 48;
  for (let step = 1; step <= steps; step++) {
    for (const l of layers) l.g.fill(0);
    for (let b = 0; b < batch; b++) {
      const { x, label } = points[Math.floor(random() * points.length)]!;
      values[0]!.set(x);
      layers.forEach(({ inputs, units, p }, l) => {
        for (let u = 0; u < units; u++) {
          let sum = p[inputs * units + u]!;
          for (let i = 0; i < inputs; i++) sum += p[u * inputs + i]! * values[l]![i]!;
          values[l + 1]![u] = l < 2 ? Math.max(0, sum) : sum;
        }
      });
      const scores = values[3]!;
      const top = Math.max(...scores);
      const total = scores.reduce((s, z) => s + Math.exp(z - top), 0);
      let blame = Float64Array.from(scores, (z, k) => Math.exp(z - top) / total - (k === label ? 1 : 0));
      for (let l = 2; l >= 0; l--) {
        const { inputs, units, p, g } = layers[l]!;
        const back = new Float64Array(inputs);
        for (let u = 0; u < units; u++) {
          const d = blame[u]!;
          if (d === 0 || (l < 2 && values[l + 1]![u] === 0)) continue;
          g[inputs * units + u]! += d / batch;
          for (let i = 0; i < inputs; i++) {
            g[u * inputs + i]! += (d * values[l]![i]!) / batch;
            back[i]! += d * p[u * inputs + i]!;
          }
        }
        blame = back;
      }
    }
    const rate = 0.01 * (0.5 + 0.5 * Math.cos((Math.PI * step) / steps));
    for (const { p, g, m, v } of layers)
      for (let i = 0; i < p.length; i++) {
        m[i] = 0.9 * m[i]! + 0.1 * g[i]!;
        v[i] = 0.999 * v[i]! + 0.001 * g[i]! ** 2;
        p[i]! -= (rate * (m[i]! / (1 - 0.9 ** step))) / (Math.sqrt(v[i]! / (1 - 0.999 ** step)) + 1e-8);
      }
  }
  return layers.map(({ inputs, units, p }) => ({ inputs, units, weights: [...p.slice(0, inputs * units)], biases: [...p.slice(inputs * units)] }));
}

/* ── Storing the whole network ───────────────────────────────────────── */

const inTheMiddle = ({ x }: LabelledPoint) => Math.hypot(...x) < QUANT_NET.middle;
/** The examples that a calibration run sees. */
export const calibrationPoints = (points: readonly LabelledPoint[], from: QuantDesign["calibration"]): readonly LabelledPoint[] => (from === "typical" ? points : points.filter(inTheMiddle));

/** Bits per weight of one layer, without scales. */
export const layerBits = ({ bits, keep }: Pick<QuantDesign, "bits" | "keep">, layer: number): number => (bits < 8 && keep === layer ? 8 : bits);

/** A grid for the values of each hidden layer, wide enough for everything the original network put out during calibration. */
export function valueGrids(net: QuantNet, design: QuantDesign, points: readonly LabelledPoint[]): (LevelGrid | null)[] {
  if (design.valueBits >= 16) return net.map(() => null);
  const seen = calibrationPoints(points, design.calibration).map((p) => askNet(net, p.x));
  return net.map((_, l) => (l === net.length - 1 ? null : levelGrid(0, seen.reduce((m, out) => Math.max(m, ...out[l]!), 0), design.valueBits, design.shifted)));
}

export interface StoredNet {
  readonly net: QuantNet;
  readonly grids: readonly (LevelGrid | null)[];
  /** The network on its way: frames[k] has k inputs settled, layer by layer. */
  readonly frames: readonly { readonly net: QuantNet; readonly grids: readonly (LevelGrid | null)[]; readonly layer: number; readonly settled: number }[];
}

/**
 * Stores one layer after the other. Each layer gets its examples from the layers already stored, so it sees their errors.
 * With `only`, a single layer is stored and the rest stays as it was.
 */
export function storeNet(net: QuantNet, design: QuantDesign, points: readonly LabelledPoint[], only?: number): StoredNet {
  const grids = valueGrids(net, design, points);
  const done: QuantLayer[] = [];
  const frames: StoredNet["frames"][number][] = [{ net, grids: [], layer: 0, settled: 0 }];
  net.forEach((layer, l) => {
    const { inputs: n } = layer;
    const bits = only === undefined || only === l ? layerBits(design, l) : 16;
    const frame = (weights: readonly number[], settled: number) => frames.push({ net: [...done, { ...layer, weights }, ...net.slice(l + 1)], grids: grids.slice(0, settled === n ? l + 1 : l), layer: l, settled });
    let settled = 0;
    let weights: readonly number[];
    if (design.rounding === "answers" && bits < 16) {
      const examples = points.map(({ x }) => (l === 0 ? x : askNet(done, x, grids).at(-1)!.map((v) => Math.max(0, v))));
      weights = roundForAnswers(layer, bits, design.sharing, examples, (w) => frame(w, ++settled));
    } else {
      weights = roundNearest(layer, bits, design.sharing);
      for (settled = 1; settled <= n; settled++) frame(weights.map((w, i) => (i % n < settled ? w : layer.weights[i]!)), settled);
    }
    done.push({ ...layer, weights });
  });
  return { net: done, grids, frames };
}

/** Share of new points that the network puts on the right arm. */
export const rightShare = (stored: Pick<StoredNet, "net" | "grids">, points: readonly LabelledPoint[]): number => points.filter(({ x, label }) => bestAnswer(askNet(stored.net, x, stored.grids).at(-1)!) === label).length / points.length;

/* ── Speed on a real model ───────────────────────────────────────────── */

/** Weights per scale on a real model: rows of 4,096, and groups of 32. Scales are 16-bit numbers. */
export const REAL_SHARING: Readonly<Record<ScaleSharing, number>> = { matrix: Infinity, unit: 4096, group: 32 };

/** Bits per weight on average, with the layer that is kept in 8 bits and the scales. */
export function averageBits(net: QuantNet, design: Pick<QuantDesign, "bits" | "keep" | "sharing">): number {
  if (design.bits >= 16) return 16;
  const count = (l: QuantLayer) => l.weights.length;
  const all = net.reduce((s, l) => s + count(l), 0);
  return net.reduce((s, layer, l) => s + (count(layer) / all) * layerBits(design, l), 0) + 16 / REAL_SHARING[design.sharing];
}

/** An assumed laptop: how fast its memory can be read, and how fast it can multiply and add. */
export const LAPTOP = { bytesPerSecond: 100e9, flops: 4e12 } as const;

export interface StepTime {
  /** Seconds to read every weight once. */
  readonly read: number;
  /** Seconds to calculate one token for each answer in the batch. */
  readonly compute: number;
  /** Both run at the same time, so a step takes as long as the slower one. */
  readonly step: number;
  /** Tokens per second, all answers together. */
  readonly speed: number;
}

/** One step of generation: every weight is read once, whatever the batch, and used once per answer (a multiplication and an addition). */
export function stepTime(model: ModelConfig, bits: number, batch: number, chip: { readonly bytesPerSecond: number; readonly flops: number } = LAPTOP): StepTime {
  const { total } = transformerParams(model);
  const read = (total * bits) / 8 / chip.bytesPerSecond;
  const compute = (batch * 2 * total) / chip.flops;
  const step = Math.max(read, compute);
  return { read, compute, step, speed: batch / step };
}
