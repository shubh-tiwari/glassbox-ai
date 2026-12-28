/**
 * Distillation: a large network learns from many labels, then a small one learns from the large one.
 *
 * Both are really trained here, with Adam, on points in a plane. The animals and their measures are made up, but the
 * true chances are known, so we can say how good the best possible answer is.
 */
import { gaussian, seededRandom } from "../random.js";

export type PlanePoint = readonly [number, number];
export const ANIMALS = ["cat", "fox", "dog"] as const;
const CLASSES = ANIMALS.length;

/* ── The world ───────────────────────────────────────────────────────── */

/** Each animal is a mix of round clouds: [x, y, spread]. The plane goes from -1 to 1. */
const CLOUDS: readonly (readonly (readonly [number, number, number])[])[] = [
  [[-0.55, 0.45, 0.2], [-0.1, 0.62, 0.17], [0.5, -0.62, 0.17]],
  [[-0.5, -0.3, 0.2], [-0.02, 0.08, 0.17], [0.42, 0.42, 0.19]],
  [[-0.05, -0.55, 0.2], [0.5, -0.1, 0.19], [0.72, 0.72, 0.13]],
];
export function trueChances([x, y]: PlanePoint): number[] {
  const p = CLOUDS.map((clouds) => clouds.reduce((s, [cx, cy, r]) => s + Math.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * r * r)) / (r * r), 1e-9));
  const total = p.reduce((s, v) => s + v, 0);
  return p.map((v) => v / total);
}
export interface AnimalSample {
  readonly at: PlanePoint;
  readonly label: number;
}
export function drawAnimals(count: number, random: () => number): AnimalSample[] {
  return Array.from({ length: count }, (_, i) => {
    const label = i % CLASSES;
    for (;;) {
      const [cx, cy, r] = CLOUDS[label]![Math.floor(random() * 3)]!;
      const at: PlanePoint = [cx + r * gaussian(random), cy + r * gaussian(random)];
      if (Math.abs(at[0]) <= 1 && Math.abs(at[1]) <= 1) return { at, label };
    }
  });
}

/* ── A small network ─────────────────────────────────────────────────── */

export interface Mlp {
  readonly sizes: readonly number[];
  readonly weights: Float64Array;
}
export const mlpSize = (sizes: readonly number[]) => sizes.slice(1).reduce((s, n, i) => s + n * (sizes[i]! + 1), 0);
export function newMlp(sizes: readonly number[], random: () => number): Mlp {
  const weights = new Float64Array(mlpSize(sizes));
  let k = 0;
  for (let l = 1; l < sizes.length; l++)
    for (let j = 0; j < sizes[l]!; j++) {
      // The first layer starts with bends all over the plane.
      for (let i = 0; i < sizes[l - 1]!; i++) weights[k++] = gaussian(random) * (l === 1 ? 2 : 1 / Math.sqrt(sizes[l - 1]!));
      weights[k++] = l === 1 ? gaussian(random) : 0;
    }
  return { sizes, weights };
}
/** Room for the numbers of every layer, so that training does not ask for new memory all the time. */
const rooms = new Map<string, Float64Array[][]>();
function roomFor(sizes: readonly number[]): Float64Array[][] {
  const key = sizes.join();
  let room = rooms.get(key);
  if (!room) rooms.set(key, (room = [sizes.map((n) => new Float64Array(n)), sizes.map((n) => new Float64Array(n))]));
  return room;
}
/** The numbers of all layers. They are overwritten by the next call with a network of the same shape. */
function forward(net: Mlp, at: PlanePoint): Float64Array[] {
  const layers = roomFor(net.sizes)[0]!;
  const { weights } = net;
  const last = net.sizes.length - 1;
  layers[0]![0] = at[0];
  layers[0]![1] = at[1];
  let k = 0;
  for (let l = 1; l <= last; l++) {
    const from = layers[l - 1]!;
    const out = layers[l]!;
    for (let j = 0; j < out.length; j++) {
      let s = 0;
      for (let i = 0; i < from.length; i++) s += weights[k++]! * from[i]!;
      s += weights[k++]!;
      out[j] = l === last ? s : Math.tanh(s);
    }
  }
  return layers;
}
export const mlpLogits = (net: Mlp, at: PlanePoint): number[] => [...forward(net, at).at(-1)!];
/** Softmax with a temperature: above 1, the differences shrink and the small chances show. */
export function soften(logits: ArrayLike<number>, temperature = 1): number[] {
  let top = -Infinity;
  for (let i = 0; i < logits.length; i++) top = Math.max(top, logits[i]!);
  const e = Array.from(logits, (z) => Math.exp((z - top) / temperature));
  const total = e.reduce((s, v) => s + v, 0);
  return e.map((v) => v / total);
}
const best = (p: ArrayLike<number>) => {
  let b = 0;
  for (let i = 1; i < p.length; i++) if (p[i]! > p[b]!) b = i;
  return b;
};
export const classOf = (net: Mlp, at: PlanePoint) => best(forward(net, at).at(-1)!);

/** What to aim for at one point: chances, at a temperature, with a weight. */
interface Aim {
  readonly at: PlanePoint;
  readonly chances: readonly number[];
  readonly temperature: number;
  readonly weight: number;
}
/** Adds the gradient of weight * T² * cross-entropy(aim, softened output). */
function addGradient(net: Mlp, aim: Aim, gradient: Float64Array): void {
  const layers = forward(net, aim.at);
  const deltas = roomFor(net.sizes)[1]!;
  const { weights } = net;
  const last = net.sizes.length - 1;
  const out = layers[last]!;
  const end0 = deltas[last]!;
  let top = -Infinity;
  for (let j = 0; j < CLASSES; j++) top = Math.max(top, out[j]!);
  let total = 0;
  for (let j = 0; j < CLASSES; j++) total += end0[j] = Math.exp((out[j]! - top) / aim.temperature);
  // The slope of T² * cross-entropy is T * (p - aim).
  for (let j = 0; j < CLASSES; j++) end0[j] = aim.weight * aim.temperature * (end0[j]! / total - aim.chances[j]!);
  let end = weights.length;
  for (let l = last; l >= 1; l--) {
    const from = layers[l - 1]!;
    const delta = deltas[l]!;
    const back = deltas[l - 1]!.fill(0);
    let k = end - delta.length * (from.length + 1);
    end = k;
    for (let j = 0; j < delta.length; j++) {
      const d = delta[j]!;
      for (let i = 0; i < from.length; i++) {
        back[i]! += d * weights[k]!;
        gradient[k++]! += d * from[i]!;
      }
      gradient[k++]! += d;
    }
    for (let i = 0; i < from.length; i++) back[i]! *= 1 - from[i]! * from[i]!;
  }
}
/** Adam on batches. `aims` gives the batch of a step; `seen` is called with the net before each step and at the end. */
function train(net: Mlp, steps: number, rate: number, aims: (step: number) => readonly Aim[], seen?: (step: number, net: Mlp) => void): Mlp {
  const w = Float64Array.from(net.weights);
  const now: Mlp = { sizes: net.sizes, weights: w };
  const m = new Float64Array(w.length);
  const v = new Float64Array(w.length);
  const g = new Float64Array(w.length);
  for (let step = 0; step < steps; step++) {
    seen?.(step, now);
    g.fill(0);
    for (const aim of aims(step)) addGradient(now, aim, g);
    // The rate falls to a tenth, so that the end is calm.
    const lr = rate * (0.55 + 0.45 * Math.cos((Math.PI * step) / steps));
    const [up1, up2] = [1 - 0.9 ** (step + 1), 1 - 0.99 ** (step + 1)];
    for (let i = 0; i < w.length; i++) {
      m[i] = 0.9 * m[i]! + 0.1 * g[i]!;
      v[i] = 0.99 * v[i]! + 0.01 * g[i]! * g[i]!;
      w[i]! -= (lr * (m[i]! / up1)) / (Math.sqrt(v[i]! / up2) + 1e-8);
    }
  }
  seen?.(steps, now);
  return now;
}

/* ── Teacher and student ─────────────────────────────────────────────── */

export type TeacherKind = "careful" | "biased";
export type LearnsFrom = "labels" | "choice" | "chances";
export interface DistillDesign {
  readonly teacher: TeacherKind;
  /** labels: only the few true labels. choice: the teacher's favourite. chances: all of its chances. */
  readonly from: LearnsFrom;
  readonly temperature: number;
  /** Points without a label, which only the teacher answers. */
  readonly extra: number;
  /** Share of the loss that comes from the true labels. */
  readonly truth: number;
  /** Neurons of the student. */
  readonly neurons: number;
}
export const LABELLED = 30;
export const STUDENT_STEPS = 400;
const TEACHER_SIZES = [2, 24, 24, CLASSES] as const;
export const TEACHER_PARAMETERS = mlpSize(TEACHER_SIZES);
export const studentParameters = (neurons: number) => mlpSize([2, neurons, CLASSES]);

/** Large networks are often too sure of themselves. This one is small, so its last layer is made larger by this much. */
export const SURENESS = 3;

/** Where the biased teacher was taught wrongly: foxes up here were called dogs. */
export const BLIND_SPOT = { x: 0.42, y: 0.42, radius: 0.34 } as const;
const inBlindSpot = ([x, y]: PlanePoint) => Math.hypot(x - BLIND_SPOT.x, y - BLIND_SPOT.y) < BLIND_SPOT.radius;

const oneHot = (label: number) => Array.from({ length: CLASSES }, (_, i) => (i === label ? 1 : 0));
const teachers = new Map<TeacherKind, Mlp>();
export function teacherNet(kind: TeacherKind): Mlp {
  const known = teachers.get(kind);
  if (known) return known;
  const random = seededRandom(1);
  const data = drawAnimals(900, random).map((s) => (kind === "biased" && s.label === 1 && inBlindSpot(s.at) ? { ...s, label: 2 } : s));
  const net = train(newMlp(TEACHER_SIZES, random), 700, 0.02, (step) =>
    Array.from({ length: 30 }, (_, i) => {
      const s = data[(step * 30 + i) % data.length]!;
      return { at: s.at, chances: oneHot(s.label), temperature: 1, weight: 1 / 30 };
    }),
  );
  // Same favourites, but far too sure of them.
  const last = net.weights.length - CLASSES * (TEACHER_SIZES[2] + 1);
  const sure: Mlp = { sizes: net.sizes, weights: net.weights.map((w, i) => (i >= last ? w * SURENESS : w)) };
  teachers.set(kind, sure);
  return sure;
}

export const TEST_POINTS: readonly AnimalSample[] = drawAnimals(900, seededRandom(77));
const TEST_CHANCES = TEST_POINTS.map((s) => trueChances(s.at));
/** How often an answer is right on average. It uses the true chances and not one drawn label, so luck plays no part. */
export const shareRight = (answer: (at: PlanePoint) => number) => TEST_POINTS.reduce((sum, s, i) => sum + TEST_CHANCES[i]![answer(s.at)]!, 0) / TEST_POINTS.length;
/** Nobody can do better than this: the animals overlap. */
export const BEST_SHARE = shareRight((at) => best(trueChances(at)));

export interface DistillRun {
  readonly labelled: readonly AnimalSample[];
  readonly extra: readonly PlanePoint[];
  /** Snapshots during training, evenly spaced, the first before and the last after it. */
  readonly nets: readonly Mlp[];
  readonly right: readonly number[];
  readonly agrees: readonly number[];
}
export const SNAPSHOTS = 80;
export function distill(design: DistillDesign, seed: number, snapshots = SNAPSHOTS): DistillRun {
  const random = seededRandom(1000 + seed);
  const labelled = drawAnimals(LABELLED, random);
  const start = newMlp([2, design.neurons, CLASSES], seededRandom(2000 + seed));
  const teacher = teacherNet(design.teacher);
  const extra = design.from === "labels" ? [] : drawAnimals(design.extra, seededRandom(3000 + seed)).map((s) => s.at);
  const pool = [...labelled.map((s) => s.at), ...extra];
  const T = design.from === "chances" ? design.temperature : 1;
  const answers = pool.map((at) => {
    const z = mlpLogits(teacher, at);
    return design.from === "choice" ? oneHot(best(z)) : soften(z, T);
  });
  const truth = design.from === "labels" ? 1 : design.truth;
  const batch = 30;
  const order = seededRandom(4000 + seed);
  const fixed: Aim[] = truth > 0 ? labelled.map((s) => ({ at: s.at, chances: oneHot(s.label), temperature: 1, weight: truth / LABELLED })) : [];
  const aims = (): Aim[] => {
    const out: Aim[] = [...fixed];
    if (truth < 1)
      for (let i = 0; i < batch; i++) {
        const k = pool.length <= batch ? i : Math.floor(order() * pool.length);
        out.push({ at: pool[k]!, chances: answers[k]!, temperature: T, weight: (1 - truth) / batch });
      }
    return out;
  };
  const nets: Mlp[] = [];
  const every = STUDENT_STEPS / snapshots;
  train(start, STUDENT_STEPS, 0.12, aims, (step, net) => {
    if (step % every === 0) nets.push({ sizes: net.sizes, weights: Float64Array.from(net.weights) });
  });
  const taught = TEST_POINTS.map((s) => classOf(teacher, s.at));
  const right: number[] = [];
  const agrees: number[] = [];
  for (const net of nets) {
    let r = 0;
    let a = 0;
    TEST_POINTS.forEach((s, i) => {
      const c = classOf(net, s.at);
      r += TEST_CHANCES[i]![c]!;
      if (c === taught[i]) a++;
    });
    right.push(r / TEST_POINTS.length);
    agrees.push(a / TEST_POINTS.length);
  }
  return { labelled, extra, nets, right, agrees };
}

/** The goals look at this many students: the same design, but other labels, other points and another start. */
export const STUDENTS = 12;
export const studentScore = (design: DistillDesign, seed: number) => distill(design, seed, 1).right[1]!;

/**
 * The loss for one point, as in the exercise: truth * cross-entropy(label) + (1 - truth) * T² * KL(teacher || student),
 * both softened by T in the second part.
 */
export function distillLoss(student: readonly number[], teacher: readonly number[], label: number, temperature: number, truth: number): number {
  const p = soften(teacher, temperature);
  const q = soften(student, temperature);
  return -truth * Math.log(soften(student)[label]!) + (1 - truth) * temperature ** 2 * klDivergence(p, q);
}
/** KL(p || q): what it costs to believe q when p is true. Parts that p never uses cost nothing. */
export const klDivergence = (p: readonly number[], q: readonly number[]): number => p.reduce((s, v, i) => (v > 0 ? s + v * Math.log(v / q[i]!) : s), 0);

/* ── A student that cannot do everything ─────────────────────────────── */

/** Possible answers in a row, from "walk" to "take the bus". The teacher gives one kind or the other, never a mix. */
export const ANSWERS = 41;
const hump = (middle: number, width: number): number[] => {
  const e = Array.from({ length: ANSWERS }, (_, i) => Math.exp(-((i - middle) ** 2) / (2 * width * width)));
  const total = e.reduce((s, v) => s + v, 0);
  return e.map((v) => v / total + 1e-9);
};
const [WALK, BUS] = [hump(12, 2), hump(28, 2)];
export const TWO_KINDS: readonly number[] = WALK.map((v, i) => 0.6 * v + 0.4 * BUS[i]!);
export type KlDirection = "cover" | "pick";
/** The best single hump, tried over all middles and widths. cover: KL(teacher || student). pick: KL(student || teacher). */
export function bestHump(direction: KlDirection): { readonly middle: number; readonly width: number; readonly chances: readonly number[]; readonly between: number; readonly missed: number } {
  let least = Infinity;
  let found = { middle: 0, width: 1 };
  for (let middle = 0; middle < ANSWERS; middle += 0.25)
    for (let width = 1; width <= 24; width += 0.2) {
      const q = hump(middle, width);
      const cost = direction === "cover" ? klDivergence(TWO_KINDS, q) : klDivergence(q, TWO_KINDS);
      if (cost < least) [least, found] = [cost, { middle, width }];
    }
  const chances = hump(found.middle, found.width);
  const peak = Math.max(...TWO_KINDS);
  return {
    ...found,
    chances,
    /** Share of its answers that the teacher would hardly ever give. */
    between: chances.reduce((s, v, i) => (TWO_KINDS[i]! < peak / 50 ? s + v : s), 0),
    /** Share of the teacher's answers that it would hardly ever give. */
    missed: TWO_KINDS.reduce((s, v, i) => (chances[i]! < Math.max(...chances) / 50 ? s + v : s), 0),
  };
}
