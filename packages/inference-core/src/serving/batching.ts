import { seededRandom } from "../random.js";

/** One request to a serving engine: when it arrives, how much it reads and how much it writes. */
export interface ServeRequest {
  /** Milliseconds. */
  readonly arrival: number;
  readonly prompt: number;
  readonly output: number;
}

/** Simplified cost of one engine step, in ms. Assumed round numbers, not a measurement of any GPU. */
export const STEP_COST = { step: 20, read: 0.1, write: 0.5 } as const;

export type BatchPolicy = "static" | "continuous";
/** read: taking in the prompt. write: producing tokens. held: finished, but its slot is not released yet. */
export type SlotState = "read" | "write" | "held";

export interface SlotSegment {
  readonly slot: number;
  readonly request: number;
  readonly state: SlotState;
  readonly start: number;
  end: number;
}

export interface BatchRun {
  /** tokenTimes[i]: when each output token of request i appeared. */
  readonly tokenTimes: readonly (readonly number[])[];
  readonly segments: readonly SlotSegment[];
  /** When each request was given a slot. */
  readonly admitted: readonly number[];
  /** Time of the last token. */
  readonly end: number;
}

/**
 * Serve requests first come, first served, on a fixed number of slots.
 * Static batching fills slots only when all are empty and frees them together;
 * continuous batching frees and refills slots at every step.
 * `chunk` caps the prompt tokens read in one step, over all requests.
 */
export function simulateBatching(requests: readonly ServeRequest[], slots: number, policy: BatchPolicy, chunk: number | null = null): BatchRun {
  if (!Number.isInteger(slots) || slots < 1) throw new RangeError(`slots must be a positive integer (got ${slots})`);
  if (chunk !== null && !(chunk >= 1)) throw new RangeError(`chunk must be at least 1 (got ${chunk})`);
  for (const r of requests) if (!(r.prompt >= 1 && r.output >= 1 && r.arrival >= 0)) throw new RangeError("every request needs a prompt, an output and an arrival time");
  const jobs = requests.map((r, id) => ({ ...r, id, readSoFar: 0, times: [] as number[], admitted: 0 }));
  type Job = (typeof jobs)[number];
  const byArrival = (a: Job, b: Job) => a.arrival - b.arrival || a.id - b.id;
  const waiting = [...jobs].sort(byArrival);
  let lanes: (Job | null)[] = Array.from({ length: slots }, () => null);
  const segments: SlotSegment[] = [];
  const open: (SlotSegment | undefined)[] = [];
  let now = 0;
  while (waiting.length > 0 || lanes.some(Boolean)) {
    if (policy === "continuous" || lanes.every((r) => r === null)) {
      lanes = lanes.map((r) => {
        if (r !== null || waiting.length === 0 || waiting[0]!.arrival > now) return r;
        const job = waiting.shift()!;
        job.admitted = now;
        return job;
      });
    }
    const active = lanes.filter((r): r is Job => r !== null).sort(byArrival);
    if (active.length === 0) {
      now = waiting[0]!.arrival;
      continue;
    }
    const start = now;
    const states = new Map<Job, SlotState>();
    let budget = chunk ?? Infinity;
    let read = 0;
    let writers = 0;
    const takes = new Map<Job, number>();
    for (const job of active) {
      if (job.readSoFar < job.prompt) {
        const take = Math.min(job.prompt - job.readSoFar, budget);
        budget -= take;
        read += take;
        takes.set(job, take);
        states.set(job, "read");
      } else {
        writers++; // under static batching a finished request still takes its place in the batch
        states.set(job, job.times.length < job.output ? "write" : "held");
      }
    }
    now += STEP_COST.step + STEP_COST.read * read + STEP_COST.write * writers;
    for (const [job, take] of takes) job.readSoFar += take;
    for (const job of active) if (job.readSoFar === job.prompt && job.times.length < job.output) job.times.push(now);
    lanes.forEach((job, slot) => {
      if (!job) return;
      const state = states.get(job)!;
      const last = open[slot];
      if (last && last.request === job.id && last.state === state && last.end === start) last.end = now;
      else segments.push((open[slot] = { slot, request: job.id, state, start, end: now }));
    });
    const finished = lanes.map((job) => job === null || job.times.length === job.output);
    if (policy === "continuous") lanes = lanes.map((job, i) => (finished[i] ? null : job));
    else if (finished.every(Boolean)) lanes = lanes.map(() => null);
  }
  return { tokenTimes: jobs.map((j) => j.times), segments, admitted: jobs.map((j) => j.admitted), end: Math.max(0, ...jobs.map((j) => j.times.at(-1)!)) };
}

export interface BatchSummary {
  readonly tokensPerSecond: number;
  /** Average wait from arrival to first token, ms. */
  readonly meanFirstToken: number;
  /** Longest gap between two tokens of one request, ms. */
  readonly longestPause: number;
  /** Share of all slot time, from 0 to the last token, spent reading or writing. */
  readonly slotUse: number;
}

export function summarizeBatching(requests: readonly ServeRequest[], run: BatchRun, slots: number): BatchSummary {
  const tokens = run.tokenTimes.reduce((sum, t) => sum + t.length, 0);
  const useful = run.segments.reduce((sum, s) => (s.state === "held" ? sum : sum + s.end - s.start), 0);
  return {
    tokensPerSecond: (tokens / run.end) * 1000,
    meanFirstToken: run.tokenTimes.reduce((sum, t, i) => sum + t[0]! - requests[i]!.arrival, 0) / requests.length,
    longestPause: Math.max(0, ...run.tokenTimes.flatMap((t) => t.slice(1).map((x, i) => x - t[i]!))),
    slotUse: useful / (slots * run.end),
  };
}

export type LengthMix = "same" | "mixed" | "long-prompt";

/** A seeded stream of requests. "long-prompt" is the mixed stream with request 6 given a 6,000-token prompt. */
export function serveWorkload(count: number, perSecond: number, mix: LengthMix, seed: number): ServeRequest[] {
  const random = seededRandom(seed);
  const between = (low: number, high: number) => low + Math.floor(random() * (high - low + 1));
  let t = 0;
  return Array.from({ length: count }, (_, i) => {
    if (i > 0) t += (-Math.log(1 - random()) / perSecond) * 1000;
    const long = random() < 0.3;
    const output = long ? between(100, 200) : between(10, 40);
    const prompt = between(50, 400);
    if (mix === "same") return { arrival: Math.round(t), prompt: 200, output: 60 };
    return { arrival: Math.round(t), prompt: mix === "long-prompt" && i === 5 ? 6000 : prompt, output };
  });
}
