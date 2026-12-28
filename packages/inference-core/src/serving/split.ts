import { gaussian, seededRandom } from "../random.js";

/**
 * A small cluster that serves an 8B model, step by step. Reading a prompt (prefill) keeps the arithmetic of a GPU busy.
 * Writing (decode) mostly waits for memory, since every step fetches all weights and all caches once.
 */
export const SERVER = {
  /** 8B weights at 2 bytes. */
  weights: 16e9,
  /** Cache of one token: 32 layers × 2 × 8 heads × 128 numbers × 2 bytes. */
  cachePerToken: 131_072,
  /** Memory left for caches on an 80 GB GPU. */
  cacheRoom: 60e9,
  /** Useful bytes a second from memory. */
  memory: 2e12,
  /** Tokens a second a GPU can calculate: 4 × 10¹⁴ operations, 2 per weight and token. */
  compute: 25_000,
  /** Whole prompts are read together up to this many tokens. A longer one goes alone. */
  together: 2048,
} as const;

export type Traffic = "chats" | "documents" | "mixed";
export interface SplitDesign {
  readonly split: boolean;
  readonly gpus: number;
  /** GPUs that only read, if split. */
  readonly readers: number;
  /** Most prompt tokens in one step of a shared GPU. 0: whole prompts. */
  readonly chunk: number;
  /** Gigabits a second that each reading GPU can send. */
  readonly link: number;
}
export interface SplitLoad {
  readonly traffic: Traffic;
  /** Requests a second, for the whole cluster. */
  readonly rate: number;
}
export interface SplitRequest {
  readonly id: number;
  readonly arrive: number;
  readonly prompt: number;
  readonly answer: number;
}
/** One step of one GPU. */
export interface GpuStep {
  readonly gpu: number;
  readonly start: number;
  readonly end: number;
  /** Prompt tokens read in this step, and whose. */
  readonly read: number;
  readonly reads: readonly number[];
  /** Answers that get a token at its end. */
  readonly writes: number;
}
export interface Served extends SplitRequest {
  /** The GPU that read the prompt, and the one that wrote the answer. */
  readonly reader: number;
  readonly writer: number;
  readonly readStart: number;
  readonly readEnd: number;
  /** When its cache left, and when it had arrived. Equal to readEnd without a move. */
  readonly moveStart: number;
  readonly moveEnd: number;
  /** Seconds from arrival to the first token on screen. */
  readonly first: number;
  /** The longest wait between two tokens, in seconds. */
  readonly pause: number;
  /** When each token appeared. */
  readonly tokens: readonly number[];
}
export interface SplitRun {
  readonly requests: readonly Served[];
  readonly steps: readonly GpuStep[];
}

export const LIMITS = { first: 1, pause: 0.03 } as const;
export const inTime = (r: Served) => r.first <= LIMITS.first && r.pause <= LIMITS.pause;

const KINDS = { chats: [500, 400], documents: [8000, 150] } as const;
/** Requests arrive at random moments. Lengths vary around the middle of their kind. */
export function makeTraffic(load: SplitLoad, seconds: number, seed: number): SplitRequest[] {
  const random = seededRandom(seed * 7919 + 13);
  const out: SplitRequest[] = [];
  let at = 0;
  for (;;) {
    at -= Math.log(1 - random()) / load.rate;
    const kind = load.traffic === "mixed" ? (random() < 0.3 ? "documents" : "chats") : load.traffic;
    const [prompt, answer] = KINDS[kind];
    const vary = (middle: number) => Math.round(middle * Math.exp(Math.max(-1, Math.min(1, gaussian(random) * 0.4))));
    if (at >= seconds) return out;
    out.push({ id: out.length, arrive: at, prompt: vary(prompt), answer: vary(answer) });
  }
}

/** Seconds of one step that reads some prompt tokens and writes one token for each answer. */
export function stepSeconds(read: number, writes: number, cacheTokens: number): number {
  return (SERVER.weights + cacheTokens * SERVER.cachePerToken) / SERVER.memory + (read + writes) / SERVER.compute;
}
export const moveSeconds = (prompt: number, link: number) => (prompt * SERVER.cachePerToken) / ((link * 1e9) / 8);

interface Job extends SplitRequest {
  left: number;
  reader: number;
  writer: number;
  readStart: number;
  readEnd: number;
  moveStart: number;
  moveEnd: number;
  tokens: number[];
}
interface Gpu {
  readonly id: number;
  readonly reads: boolean;
  readonly writes: boolean;
  /** Prompts to read, or caches that have arrived and wait for room. */
  readonly queue: Job[];
  readonly active: Job[];
  busyUntil: number;
  linkFree: number;
  reserved: number;
}

const roomFor = (g: Gpu, j: Job) => g.reserved === 0 || (g.reserved + j.prompt + j.answer) * SERVER.cachePerToken <= SERVER.cacheRoom;

export function serveSplit(design: SplitDesign, requests: readonly SplitRequest[]): SplitRun {
  const split = design.split && design.gpus > 1;
  const readers = split ? Math.min(design.readers, design.gpus - 1) : design.gpus;
  const gpus: Gpu[] = Array.from({ length: design.gpus }, (_, id) => ({ id, reads: id < readers, writes: !split || id >= readers, queue: [], active: [], busyUntil: 0, linkFree: 0, reserved: 0 }));
  const steps: GpuStep[] = [];
  const done: Served[] = [];
  const moving: Job[] = [];
  const work = (g: Gpu) => g.queue.reduce((s, j) => s + j.left, 0) + (split ? 0 : g.active.length * 100);
  let next = 0;

  const finish = (j: Job) => {
    let pause = 0;
    for (let i = 1; i < j.tokens.length; i++) pause = Math.max(pause, j.tokens[i]! - j.tokens[i - 1]!);
    const { left: _, ...rest } = j;
    done.push({ ...rest, first: j.tokens[0]! - j.arrive, pause });
  };

  /** Plan and carry out one step of a free GPU. Returns false if it has nothing to do. */
  const step = (g: Gpu, now: number): boolean => {
    const reading: { job: Job; tokens: number }[] = [];
    let read = 0;
    if (g.reads) {
      const budget = split || design.chunk === 0 ? SERVER.together : design.chunk;
      const whole = split || design.chunk === 0;
      for (const j of g.queue) {
        const started = j.left < j.prompt;
        if (!split && !started && !roomFor(g, j)) break;
        const part = whole ? j.left : Math.min(j.left, budget - read);
        if (part <= 0 || (whole && read > 0 && read + part > budget)) break;
        if (!started) {
          j.readStart = now;
          j.reader = g.id;
          if (!split) g.reserved += j.prompt + j.answer;
        }
        reading.push({ job: j, tokens: part });
        read += part;
      }
    } else
      while (g.queue.length && roomFor(g, g.queue[0]!)) {
        const j = g.queue.shift()!;
        g.reserved += j.prompt + j.answer;
        g.active.push(j);
      }
    if (!read && !g.active.length) return false;
    const cache = g.active.reduce((s, j) => s + j.prompt + j.tokens.length, 0);
    const end = now + stepSeconds(read, g.active.length, cache);
    steps.push({ gpu: g.id, start: now, end, read, reads: reading.map((r) => r.job.id), writes: g.active.length });
    g.busyUntil = end;
    for (const j of g.active) j.tokens.push(end);
    for (let i = g.active.length - 1; i >= 0; i--) {
      const j = g.active[i]!;
      if (j.tokens.length < j.answer) continue;
      g.active.splice(i, 1);
      g.reserved -= j.prompt + j.answer;
      finish(j);
    }
    for (const { job: j, tokens } of reading) {
      j.left -= tokens;
      if (j.left > 0) continue;
      g.queue.splice(g.queue.indexOf(j), 1);
      j.readEnd = end;
      if (split) {
        j.moveStart = Math.max(end, g.linkFree);
        g.linkFree = j.moveEnd = j.moveStart + moveSeconds(j.prompt, design.link);
        moving.push(j);
      } else {
        j.moveStart = j.moveEnd = end;
        j.writer = g.id;
        j.tokens.push(end);
        g.active.push(j);
      }
    }
    return true;
  };

  let now = 0;
  for (;;) {
    while (next < requests.length && requests[next]!.arrive <= now) {
      const r = requests[next++]!;
      const g = gpus.filter((x) => x.reads).reduce((a, b) => (work(b) < work(a) ? b : a));
      g.queue.push({ ...r, left: r.prompt, reader: g.id, writer: -1, readStart: 0, readEnd: 0, moveStart: 0, moveEnd: 0, tokens: [] });
    }
    for (let i = moving.length - 1; i >= 0; i--) {
      const j = moving[i]!;
      if (j.moveEnd > now) continue;
      moving.splice(i, 1);
      const load = (g: Gpu) => g.reserved + g.queue.reduce((s, q) => s + q.prompt + q.answer, 0);
      const g = gpus.filter((x) => x.writes).reduce((a, b) => (load(b) < load(a) ? b : a));
      j.writer = g.id;
      // The reading GPU made the first token. It shows once the cache has arrived.
      j.tokens.push(j.moveEnd);
      g.queue.push(j);
    }
    for (const g of gpus) if (g.busyUntil <= now) step(g, now);
    let soon = next < requests.length ? requests[next]!.arrive : Infinity;
    for (const j of moving) soon = Math.min(soon, j.moveEnd);
    for (const g of gpus) if (g.busyUntil > now) soon = Math.min(soon, g.busyUntil);
    if (soon === Infinity) break;
    now = soon;
  }
  return { requests: done.sort((a, b) => a.id - b.id), steps };
}

export const percentile95 = (values: readonly number[]) => [...values].sort((a, b) => a - b)[Math.ceil(values.length * 0.95) - 1] ?? 0;

export interface SplitScore {
  /** 95 of 100 requests see their first token within this many seconds. */
  readonly first: number;
  readonly pause: number;
  /** Share of requests within both limits. */
  readonly good: number;
  /** Shares of the GPUs' time, reading and writing. A mixed step counts by its prompt tokens. */
  readonly reading: number;
  readonly writing: number;
}
export const SECONDS = 20;
export function scoreSplit(run: SplitRun, gpus: number, seconds = SECONDS): SplitScore {
  let reading = 0;
  let writing = 0;
  for (const s of run.steps) {
    if (s.start >= seconds) continue;
    const read = s.writes ? s.read / SERVER.compute : s.end - s.start;
    reading += read;
    writing += s.end - s.start - read;
  }
  return {
    first: percentile95(run.requests.map((r) => r.first)),
    pause: percentile95(run.requests.map((r) => r.pause)),
    good: run.requests.length ? run.requests.filter(inTime).length / run.requests.length : 1,
    reading: reading / (gpus * seconds),
    writing: writing / (gpus * seconds),
  };
}
export const tallySplit = (design: SplitDesign, load: SplitLoad, seed = 1): SplitScore => scoreSplit(serveSplit(design, makeTraffic(load, SECONDS, seed)), design.gpus);

/** Every design is judged on the same traffic: 20 mixed requests a second, four times 20 seconds. */
export const SPLIT_JUDGED: SplitLoad = { traffic: "mixed", rate: 20 };
export const SPLIT_GOALS = { good: 0.96, pause: 0.028, gpus: 7, link: 100 } as const;
export function judgeSplit(design: SplitDesign, seeds: readonly number[] = [1, 2, 3, 4]) {
  const scores = seeds.map((seed) => tallySplit(design, SPLIT_JUDGED, seed));
  const mean = (of: (s: SplitScore) => number) => scores.reduce((sum, s) => sum + of(s), 0) / scores.length;
  const good = mean((s) => s.good);
  const pause = mean((s) => s.pause);
  return { good, pause, met: [good >= SPLIT_GOALS.good, pause <= SPLIT_GOALS.pause, design.gpus <= SPLIT_GOALS.gpus, !design.split || design.link <= SPLIT_GOALS.link] as const };
}
