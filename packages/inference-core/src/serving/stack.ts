import { seededRandom } from "../random.js";

/**
 * A serving stack: a gateway, a router, and two pools of GPUs that each run continuous batching.
 * Every speed, size and price is an assumed round number, not a measurement of any model or GPU.
 */
export const STACK = {
  /** Traffic lasts this long, in seconds; the run goes on until everything admitted is done. */
  duration: 120,
  spikeStart: 40,
  spikeEnd: 60,
  spikeFactor: 3,
  /** Every prompt starts with the same instructions, in tokens. */
  sharedPrompt: 2000,
  ownPrompt: [100, 1000],
  /** A few requests bring a long document instead. */
  longShare: 0.03,
  longPrompt: 8000,
  output: [50, 400],
  easyShare: 0.6,
  /** Hard requests that the router mistakes for easy ones. */
  misrouted: 0.05,
  /** Chance of a good answer. */
  goodLarge: 0.98,
  goodSmallEasy: 0.98,
  goodSmallHard: 0.4,
  maxBatch: 64,
  chunk: 512,
  /** With a queue cap, the gateway turns requests away once this many wait per GPU in the pool. */
  queuePerGpu: 8,
  /** Step time in ms: fixed, per prompt token read, per request writing. Cache room in tokens. Dollars per GPU hour. */
  large: { step: 30, read: 0.1, write: 0.5, room: 100_000, price: 3 },
  small: { step: 10, read: 0.025, write: 0.125, room: 100_000, price: 1 },
  /** A pause this long, in ms, reads as a freeze. */
  freeze: 500,
} as const;

export type Pool = "large" | "small";

export interface StackDesign {
  readonly largeGpus: number;
  readonly smallGpus: number;
  /** Send requests that look easy to the small model. Needs at least one small GPU. */
  readonly routing: boolean;
  readonly prefixCache: boolean;
  readonly chunked: boolean;
  readonly queueCap: boolean;
}

export interface StackTraffic {
  readonly perSecond: number;
  readonly spike: boolean;
  readonly seed: number;
}

export interface StackRequest {
  readonly arrival: number;
  /** Prompt tokens after the shared instructions. */
  readonly own: number;
  readonly output: number;
  readonly easy: boolean;
  readonly looksEasy: boolean;
  /** One draw in [0, 1) that decides whether the answer is good. */
  readonly luck: number;
}

/** Seconds are used for arrivals; everything is fixed by the seed. */
export function stackTraffic({ perSecond, spike, seed }: StackTraffic): StackRequest[] {
  const random = seededRandom(seed);
  const between = ([low, high]: readonly [number, number]) => low + Math.floor(random() * (high - low + 1));
  const out: StackRequest[] = [];
  let t = 0;
  for (;;) {
    const rate = spike && t >= STACK.spikeStart && t < STACK.spikeEnd ? perSecond * STACK.spikeFactor : perSecond;
    t += -Math.log(1 - random()) / rate;
    if (t >= STACK.duration) return out;
    const easy = random() < STACK.easyShare;
    const long = random() < STACK.longShare;
    const own = between(STACK.ownPrompt);
    out.push({ arrival: t, own: long ? STACK.longPrompt : own, output: between(STACK.output), easy, looksEasy: easy || random() < STACK.misrouted, luck: random() });
  }
}

export interface PoolResult {
  readonly gpus: number;
  readonly served: number;
  /** Share of GPU time, while traffic lasted, spent on steps. */
  readonly busy: number;
  readonly maxQueue: number;
  /** Average requests in a batch, over all steps. */
  readonly meanBatch: number;
}

export interface StackSample {
  readonly t: number;
  /** Requests waiting for each pool. */
  readonly large: number;
  readonly small: number;
  /** Requests in the batch of every GPU, the large pool first. */
  readonly running: readonly number[];
  /** Requests turned away so far. */
  readonly rejected: number;
}

export interface StackResult {
  readonly requests: number;
  readonly rejected: number;
  /** Which requests were turned away, by their place in the traffic. */
  readonly turnedAway: ReadonlySet<number>;
  /** Seconds from arrival to first token, for every request served, sorted. */
  readonly firstTokens: readonly number[];
  readonly p95First: number;
  /** Share of served requests whose text stopped for longer than STACK.freeze. */
  readonly frozen: number;
  /** Share of all requests that got a good answer; a rejected one did not. */
  readonly good: number;
  readonly dollarsPerHour: number;
  readonly pools: Readonly<Record<Pool, PoolResult>>;
  /** The system sampled once a second. */
  readonly queue: readonly StackSample[];
}

interface Job {
  readonly request: StackRequest;
  toRead: number;
  readonly room: number;
  written: number;
  last: number;
  first: number;
  pause: number;
}
interface Gpu {
  readonly pool: Pool;
  clock: number;
  jobs: Job[];
  used: number;
  /** Whether the shared instructions are already in this GPU's cache. */
  warm: boolean;
}

export function simulateStack(design: StackDesign, traffic: StackTraffic): StackResult {
  if (design.largeGpus < 1) throw new RangeError("needs at least one large GPU");
  const requests = stackTraffic(traffic);
  const routed = design.routing && design.smallGpus > 0;
  const gpus: Gpu[] = (["large", "small"] as const).flatMap((pool) => Array.from({ length: pool === "large" ? design.largeGpus : design.smallGpus }, () => ({ pool, clock: Infinity, jobs: [] as Job[], used: 0, warm: false })));
  const queues: Record<Pool, StackRequest[]> = { large: [], small: [] };
  const heads: Record<Pool, number> = { large: 0, small: 0 };
  const waiting = (pool: Pool) => queues[pool].length - heads[pool];
  const stats = { large: { busy: 0, steps: 0, batch: 0, served: 0, max: 0 }, small: { busy: 0, steps: 0, batch: 0, served: 0, max: 0 } };
  const firstTokens: number[] = [];
  const queue: StackSample[] = [];
  let rejected = 0;
  const turnedAway = new Set<number>();
  let frozen = 0;
  let good = 0;
  let next = 0;

  for (;;) {
    let gpu: Gpu | null = null;
    for (const g of gpus) if (g.clock < (gpu?.clock ?? Infinity)) gpu = g;
    const arrival = requests[next]?.arrival ?? Infinity;
    if (gpu === null && arrival === Infinity) break;
    const now = Math.min(arrival, gpu?.clock ?? Infinity);
    while (queue.length <= now) queue.push({ t: queue.length, large: waiting("large"), small: waiting("small"), running: gpus.map((g) => g.jobs.length), rejected });

    if (arrival <= (gpu?.clock ?? Infinity)) {
      const request = requests[next++]!;
      const pool: Pool = routed && request.looksEasy ? "small" : "large";
      const size = pool === "large" ? design.largeGpus : design.smallGpus;
      if (design.queueCap && waiting(pool) >= STACK.queuePerGpu * size) {
        rejected++;
        turnedAway.add(next - 1);
        continue;
      }
      queues[pool].push(request);
      stats[pool].max = Math.max(stats[pool].max, waiting(pool));
      const idle = gpus.find((g) => g.pool === pool && g.clock === Infinity);
      if (idle) idle.clock = arrival;
      continue;
    }

    // One step of continuous batching on this GPU: admit, read, write.
    const g = gpu!;
    const spec = STACK[g.pool];
    while (waiting(g.pool) > 0 && g.jobs.length < STACK.maxBatch) {
      const request = queues[g.pool][heads[g.pool]]!;
      const shared = design.prefixCache && g.warm ? 0 : STACK.sharedPrompt;
      const room = request.own + request.output + (design.prefixCache ? 0 : STACK.sharedPrompt);
      const limit = spec.room - (design.prefixCache ? STACK.sharedPrompt : 0);
      if (g.used + room > limit) break;
      heads[g.pool]++;
      g.used += room;
      g.warm = true;
      g.jobs.push({ request, toRead: request.own + shared, room, written: 0, last: 0, first: 0, pause: 0 });
    }
    if (g.jobs.length === 0) {
      g.clock = Infinity;
      continue;
    }
    let budget: number = design.chunked ? STACK.chunk : Infinity;
    let read = 0;
    let writers = 0;
    for (const job of g.jobs) {
      if (job.toRead > 0) {
        const take = Math.min(job.toRead, budget);
        budget -= take;
        read += take;
        job.toRead -= take;
        if (job.toRead > 0) continue;
      } else writers++;
      job.written++;
    }
    const seconds = (spec.step + spec.read * read + spec.write * writers) / 1000;
    const start = g.clock;
    g.clock += seconds;
    const s = stats[g.pool];
    s.steps++;
    s.batch += g.jobs.length;
    s.busy += Math.max(0, Math.min(STACK.duration, g.clock) - Math.min(STACK.duration, start));
    g.jobs = g.jobs.filter((job) => {
      if (job.toRead > 0) return true;
      if (job.written === 1) job.first = g.clock;
      else job.pause = Math.max(job.pause, g.clock - job.last);
      job.last = g.clock;
      if (job.written < job.request.output) return true;
      g.used -= job.room;
      s.served++;
      firstTokens.push(job.first - job.request.arrival);
      if (job.pause * 1000 > STACK.freeze) frozen++;
      if (job.request.luck < (g.pool === "large" ? STACK.goodLarge : job.request.easy ? STACK.goodSmallEasy : STACK.goodSmallHard)) good++;
      return false;
    });
  }
  firstTokens.sort((a, b) => a - b);
  const pool = (id: Pool, size: number): PoolResult => ({ gpus: size, served: stats[id].served, busy: size ? stats[id].busy / (size * STACK.duration) : 0, maxQueue: stats[id].max, meanBatch: stats[id].steps ? stats[id].batch / stats[id].steps : 0 });
  return {
    requests: requests.length,
    rejected,
    turnedAway,
    firstTokens,
    p95First: firstTokens[Math.min(firstTokens.length - 1, Math.floor(firstTokens.length * 0.95))] ?? 0,
    frozen: firstTokens.length ? frozen / firstTokens.length : 0,
    good: good / Math.max(1, requests.length),
    dollarsPerHour: design.largeGpus * STACK.large.price + design.smallGpus * STACK.small.price,
    pools: { large: pool("large", design.largeGpus), small: pool("small", design.smallGpus) },
    queue,
  };
}

export interface CapacityPlan {
  /** Average prompt tokens a GPU reads for one request. */
  readonly read: number;
  readonly output: number;
  /** Requests that share a batch: the smaller of the batch limit and what fits in the cache. */
  readonly batch: number;
  readonly readSeconds: number;
  readonly writeSeconds: number;
  /** This request's share of the fixed step time. */
  readonly stepSeconds: number;
  readonly secondsPerRequest: number;
  /** GPUs needed with no headroom at all. */
  readonly gpus: number;
}

/** The sizing sum you can do on paper, for one pool serving perSecond average requests. */
export function planCapacity(pool: Pool, perSecond: number, prefixCache: boolean): CapacityPlan {
  const spec = STACK[pool];
  const middle = ([low, high]: readonly [number, number]) => (low + high) / 2;
  const own = (1 - STACK.longShare) * middle(STACK.ownPrompt) + STACK.longShare * STACK.longPrompt;
  const output = middle(STACK.output);
  const read = own + (prefixCache ? 0 : STACK.sharedPrompt);
  const batch = Math.min(STACK.maxBatch, (spec.room - (prefixCache ? STACK.sharedPrompt : 0)) / (read + output));
  const readSeconds = (read * spec.read) / 1000;
  const writeSeconds = (output * spec.write) / 1000;
  const stepSeconds = (output * spec.step) / batch / 1000;
  const secondsPerRequest = readSeconds + writeSeconds + stepSeconds;
  return { read, output, batch, readSeconds, writeSeconds, stepSeconds, secondsPerRequest, gpus: perSecond * secondsPerRequest };
}
