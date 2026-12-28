/**
 * One training step on many GPUs: split the data, the matrices or the layers, and store parts only once.
 *
 * The schedule is simulated event by event and the ring sum really passes numbers. GPU, links and model shapes are
 * assumptions, given below. Computing and sending do not overlap here, although good software lets them.
 */

export type ClusterModel = "3B" | "8B" | "70B";
export type Sharding = "none" | "optimizer" | "all";
export type Neighbours = "matrix" | "data";

export const CLUSTER_MODELS: Readonly<Record<ClusterModel, { readonly params: number; readonly layers: number; readonly hidden: number }>> = {
  "3B": { params: 3e9, layers: 32, hidden: 2560 },
  "8B": { params: 8e9, layers: 32, hidden: 4096 },
  "70B": { params: 70e9, layers: 80, hidden: 8192 },
};
/** Per GPU: useful operations a second, bytes of memory, bytes a second to others, and seconds before a message starts. */
export const CLUSTER = {
  speed: 4e14,
  memory: 80e9,
  perMachine: 8,
  near: { rate: 400e9, delay: 5e-6 },
  far: { rate: 50e9, delay: 20e-6 },
  sequences: 64,
  length: 4096,
} as const;
/** Bytes per parameter: weight and gradient in 16 bits; two running means and an exact copy of the weight in 32 bits. */
export const PARAM_BYTES = { weights: 2, gradients: 2, optimizer: 12 } as const;
/** Bytes kept for the way back, per token, layer and hidden number: everything (Korthikanti et al. 2022), or only a layer's input. */
export const KEPT_BYTES = { all: 34, input: 2 } as const;

export interface ClusterDesign {
  readonly model: ClusterModel;
  /** Copies of the model, each with its own share of the data. */
  readonly copies: number;
  /** GPUs that share every matrix. */
  readonly matrix: number;
  /** Groups of layers, one after another. */
  readonly stages: number;
  /** Pieces into which each copy cuts its share of the data. */
  readonly pieces: number;
  readonly sharding: Sharding;
  /** Keep only the input of each layer, and calculate the rest again on the way back. */
  readonly recompute: boolean;
  /** Which GPUs sit in one machine first: those that share matrices, or the copies. */
  readonly neighbours: Neighbours;
}

/* ── Sums around a ring ──────────────────────────────────────────────── */

export interface RingStep {
  /** values[gpu][chunk] after this step. */
  readonly values: readonly (readonly number[])[];
  /** How many GPUs' numbers are in each value. */
  readonly parts: readonly (readonly number[])[];
  /** Chunk that each GPU sent to the next one in this step. Empty at the start. */
  readonly sent: readonly number[];
}
/** Every GPU ends with the sum of all. First n − 1 steps add up, then n − 1 steps hand the finished chunks round. */
export function ringSum(start: readonly (readonly number[])[]): RingStep[] {
  const n = start.length;
  const steps: RingStep[] = [{ values: start, parts: start.map((row) => row.map(() => 1)), sent: [] }];
  for (let step = 0; step < 2 * (n - 1); step++) {
    const { values, parts } = steps.at(-1)!;
    const adding = step < n - 1;
    const sent = start.map((_, gpu) => (((adding ? gpu - step : gpu + 1 - (step - (n - 1))) % n) + n) % n);
    const next = values.map((row) => [...row]);
    const nextParts = parts.map((row) => [...row]);
    sent.forEach((chunk, from) => {
      const to = (from + 1) % n;
      next[to]![chunk] = values[from]![chunk]! + (adding ? values[to]![chunk]! : 0);
      nextParts[to]![chunk] = parts[from]![chunk]! + (adding ? parts[to]![chunk]! : 0);
    });
    steps.push({ values: next, parts: nextParts, sent });
  }
  return steps;
}

interface Link {
  readonly rate: number;
  readonly delay: number;
}
/** Seconds to sum `bytes` over a ring of n: each GPU sends 2 (n − 1) chunks of bytes / n. */
export const ringSeconds = (bytes: number, n: number, link: Link): number => 2 * (n - 1) * (bytes / n / link.rate + link.delay);
/** Half of it: only collect the parts, or only add them up. */
const halfRing = (bytes: number, n: number, link: Link) => ringSeconds(bytes, n, link) / 2;

/* ── Where the GPUs sit ──────────────────────────────────────────────── */

/** The machine of a GPU, by its copy, stage and part of the matrices. */
export function machineOf(d: ClusterDesign, copy: number, stage: number, part: number): number {
  const rank = d.neighbours === "matrix" ? (copy * d.stages + stage) * d.matrix + part : (part * d.stages + stage) * d.copies + copy;
  return Math.floor(rank / CLUSTER.perMachine);
}
export function clusterLinks(d: ClusterDesign): { readonly matrix: Link; readonly copies: Link; readonly hops: readonly Link[] } {
  let [matrix, copies]: [Link, Link] = [CLUSTER.near, CLUSTER.near];
  const hops: Link[] = Array.from({ length: d.stages - 1 }, () => CLUSTER.near);
  for (let c = 0; c < d.copies; c++)
    for (let s = 0; s < d.stages; s++)
      for (let p = 0; p < d.matrix; p++) {
        const at = machineOf(d, c, s, p);
        if (at !== machineOf(d, c, s, 0)) matrix = CLUSTER.far;
        if (at !== machineOf(d, 0, s, p)) copies = CLUSTER.far;
        if (s + 1 < d.stages && at !== machineOf(d, c, s + 1, p)) hops[s] = CLUSTER.far;
      }
  return { matrix, copies, hops };
}

/* ── One step ────────────────────────────────────────────────────────── */

export type WorkKind = "forward" | "backward" | "matrix" | "copies" | "stages";
export interface Work {
  readonly stage: number;
  readonly piece: number;
  readonly kind: WorkKind;
  readonly from: number;
  readonly to: number;
}
export interface ClusterMemory {
  readonly weights: number;
  readonly gradients: number;
  readonly optimizer: number;
  readonly kept: number;
  readonly total: number;
}
export interface ClusterRun {
  readonly gpus: number;
  /** Pieces that are really possible: no smaller than one sequence. */
  readonly pieces: number;
  readonly work: readonly Work[];
  readonly seconds: number;
  /** Seconds for one GPU with endless memory that only computes. */
  readonly alone: number;
  readonly speedup: number;
  /** Shares of all GPU time. `again` is computing a second time. They add up to 1. */
  readonly share: { readonly useful: number; readonly again: number; readonly sending: number; readonly waiting: number };
  readonly memory: ClusterMemory;
  readonly fits: boolean;
}

export const possiblePieces = (d: ClusterDesign): number => Math.max(1, Math.min(d.pieces, Math.floor(CLUSTER.sequences / d.copies)));

export function runCluster(d: ClusterDesign): ClusterRun {
  const { params, layers, hidden } = CLUSTER_MODELS[d.model];
  const { copies: D, matrix: T, stages: P } = d;
  const pieces = possiblePieces(d);
  const tokens = (CLUSTER.sequences * CLUSTER.length) / D / pieces;
  const links = clusterLinks(d);
  const mine = params / (T * P);
  // Forward takes 2 operations per parameter and token, backward 4.
  const forward = (2 * mine * tokens) / CLUSTER.speed;
  const again = d.recompute ? forward : 0;
  // Each layer adds up its result twice over the GPUs that share its matrices, in both directions.
  const talk = T > 1 ? (layers / P) * 2 * ringSeconds(tokens * hidden * 2, T, links.matrix) : 0;
  const everything = d.sharding === "all" && D > 1;
  // With all parts stored once, weights are collected before each use, and gradients handed out after each piece.
  const collect = everything ? halfRing(mine * PARAM_BYTES.weights, D, links.copies) : 0;
  const send = links.hops.map((l) => (tokens * hidden * 2) / T / l.rate + l.delay);

  const work: Work[] = [];
  const stage = Array.from({ length: P }, () => ({ free: 0, f: 0, b: 0, most: 0 }));
  const arrived = Array.from({ length: P }, (_, s) => Array.from({ length: pieces }, () => (s === 0 ? 0 : Infinity)));
  const returned = Array.from({ length: P }, () => Array.from({ length: pieces }, () => Infinity));
  const put = (s: number, piece: number, kind: WorkKind, seconds: number) => {
    const me = stage[s]!;
    if (seconds > 0) work.push({ stage: s, piece, kind, from: me.free, to: me.free + seconds });
    me.free += seconds;
  };
  for (let left = 2 * P * pieces; left > 0; left--) {
    // Of everything that could start, take the earliest. On a tie, going back comes first, since it frees memory.
    let best = { at: Infinity, s: 0, back: false };
    stage.forEach((me, s) => {
      const b = me.b < pieces && me.b < me.f ? Math.max(me.free, returned[s]![me.b]!) : Infinity;
      const f = me.f < pieces && me.f - me.b < P - s ? Math.max(me.free, arrived[s]![me.f]!) : Infinity;
      if (b < Infinity && b <= f && b < best.at) best = { at: b, s, back: true };
      else if (f < b && f < best.at) best = { at: f, s, back: false };
    });
    const { s, back } = best;
    const me = stage[s]!;
    me.free = best.at;
    if (!back) {
      const piece = me.f++;
      me.most = Math.max(me.most, me.f - me.b);
      put(s, piece, "copies", collect);
      put(s, piece, "forward", forward);
      put(s, piece, "matrix", talk);
      if (s + 1 < P) {
        put(s, piece, "stages", send[s]!);
        arrived[s + 1]![piece] = me.free;
      } else returned[s]![piece] = me.free;
    } else {
      const piece = me.b++;
      put(s, piece, "copies", collect);
      put(s, piece, "backward", 2 * forward + again);
      put(s, piece, "matrix", talk + (d.recompute ? talk : 0));
      if (s > 0) {
        put(s, piece, "stages", send[s - 1]!);
        returned[s - 1]![piece] = me.free;
      }
      put(s, piece, "copies", collect);
    }
  }
  if (D > 1 && !everything) for (let s = 0; s < P; s++) put(s, pieces - 1, "copies", ringSeconds(mine * PARAM_BYTES.gradients, D, links.copies));

  const seconds = Math.max(...stage.map((s) => s.free));
  const alone = (6 * params * CLUSTER.sequences * CLUSTER.length) / CLUSTER.speed;
  const gpus = D * T * P;
  const sum = (kinds: readonly WorkKind[]) => work.reduce((t, w) => t + (kinds.includes(w.kind) ? w.to - w.from : 0), 0) / (P * seconds);
  const useful = alone / gpus / seconds;
  const redone = (again * pieces) / seconds;
  const sending = sum(["matrix", "copies", "stages"]);

  const share = everything ? D : 1;
  const perLayer = tokens * hidden;
  const kept = Math.max(...stage.map((s) => s.most)) * perLayer * (layers / P) * (d.recompute ? KEPT_BYTES.input : KEPT_BYTES.all / T) + (d.recompute ? (perLayer * KEPT_BYTES.all) / T : 0);
  // The weights of two layers are at hand in full while they are used.
  const atHand = everything ? (2 * PARAM_BYTES.weights * params) / layers / T : 0;
  const memory = {
    weights: (mine * PARAM_BYTES.weights) / share + atHand,
    gradients: (mine * PARAM_BYTES.gradients) / share,
    optimizer: (mine * PARAM_BYTES.optimizer) / (d.sharding === "none" ? 1 : D),
    kept,
  };
  const total = memory.weights + memory.gradients + memory.optimizer + memory.kept;
  return { gpus, pieces, work, seconds, alone, speedup: alone / seconds, share: { useful, again: redone, sending, waiting: Math.max(0, 1 - useful - redone - sending) }, memory: { ...memory, total }, fits: total <= CLUSTER.memory };
}

/* ── When something breaks ───────────────────────────────────────────── */

/** Hours until the first of n GPUs fails, on average, if one runs for `each` hours. */
export const hoursToFailure = (gpus: number, each = 50_000): number => each / gpus;
/** How often to save so that the least time is lost: √(2 × time to save × time between failures) (Young 1974). */
export const bestSaveInterval = (save: number, failure: number): number => Math.sqrt(2 * save * failure);
/** Share of time lost to saving, and to repeating what came after the last save. */
export const lostShare = (interval: number, save: number, failure: number): number => save / interval + interval / 2 / failure;

/* ── The challenge ───────────────────────────────────────────────────── */

export const CLUSTER_GOALS = { seconds: 6, gpus: 64, memory: 60e9, waiting: 0.1 } as const;
/** Always judged with the 70B model. */
export function judgeCluster(d: ClusterDesign): { readonly run: ClusterRun; readonly met: readonly boolean[] } {
  const run = runCluster({ ...d, model: "70B" });
  return { run, met: [run.seconds <= CLUSTER_GOALS.seconds, run.gpus <= CLUSTER_GOALS.gpus, run.memory.total <= CLUSTER_GOALS.memory, run.share.waiting <= CLUSTER_GOALS.waiting] };
}
