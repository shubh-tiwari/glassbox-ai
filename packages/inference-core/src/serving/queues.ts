import { seededRandom } from "../random.js";

/**
 * Orders go through a queue to workers that charge a card and then send a receipt.
 * Time moves in steps of 50 ms. All times and rates are round numbers, not measurements.
 *
 * A worker takes the oldest order that is ready. The queue hides it for `hide` seconds. If nobody has
 * confirmed it by then, it is ready again, whether the first worker died or is only slow.
 */
export const ORDER_QUEUE = {
  /** Seconds in which orders arrive, and when the simulation gives up. */
  duration: 60,
  limit: 120,
  step: 0.05,
  /** Seconds between samples for the picture. */
  sample: 0.1,
  /** Seconds of work, and the share of it that passes before the card is charged. */
  normal: 0.5,
  slow: 6,
  slowShare: 0.05,
  chargeAt: 0.4,
  burstFactor: 4,
  /** Seconds until crashed workers are back. */
  restart: 3,
  broken: 6,
  /** Seconds before the first retry with growing pauses. Doubles each time, ± half at random. */
  pause: 1,
} as const;

export type QueueFault = "none" | "burst" | "crash" | "broken" | "down" | "all";

export interface OrderQueueDesign {
  /** Without a queue the shop calls a worker directly, and an order is refused if none is free. */
  readonly queue: boolean;
  readonly workers: number;
  readonly confirm: "before" | "after";
  /** Seconds a taken order stays hidden from other workers. */
  readonly hide: number;
  /** The worker keeps hiding the order for as long as it is alive and working on it. */
  readonly extend: boolean;
  /** Each order carries a key, and the card company charges a key only once. */
  readonly key: boolean;
  /** Set an order aside after this many tries. 0 means never. */
  readonly tries: number;
  readonly pauses: boolean;
}

export interface OrderTraffic {
  readonly perSecond: number;
  readonly fault: QueueFault;
  readonly seed: number;
}

export interface OrderRun {
  readonly order: number;
  readonly worker: number;
  readonly start: number;
  /** When the card was charged in this run, or null. */
  readonly charged: number | null;
  readonly end: number;
  readonly result: "done" | "failed" | "cut";
  /** This run charged a card that had been charged before. */
  readonly again: boolean;
}

export type OrderFate = "done" | "refused" | "lost" | "aside" | "open";

export interface OrderStory {
  readonly at: number;
  readonly slow: boolean;
  /** Can never succeed, whoever tries. */
  readonly broken: boolean;
  readonly fate: OrderFate;
  /** When the fate was settled. */
  readonly settled: number | null;
  readonly charges: number;
}

export interface QueueSample {
  readonly waiting: number;
  /** Waiting for a second or later try. */
  readonly returned: number;
  /** Failed, and paused before the next try. */
  readonly paused: number;
  readonly aside: number;
  readonly done: number;
  readonly lost: number;
  readonly charges: number;
  readonly twice: number;
  /** Index into runs for each worker, −1 if idle, −2 if down. */
  readonly workers: readonly number[];
}

export interface OrderQueueResult {
  readonly orders: readonly OrderStory[];
  readonly runs: readonly OrderRun[];
  readonly samples: readonly QueueSample[];
  /** Orders that could succeed. */
  readonly good: number;
  readonly done: number;
  readonly refused: number;
  readonly lost: number;
  /** Good orders set aside by mistake. */
  readonly aside: number;
  readonly open: number;
  /** Broken orders in all, and those set aside, where they belong. */
  readonly broken: number;
  readonly brokenAside: number;
  readonly chargedTwice: number;
  /** Seconds from order to done, for the good orders. Unfinished ones count as Infinity. */
  readonly median: number;
  readonly p99: number;
}

export interface QueueFaultTimes {
  readonly burst: readonly [number, number] | null;
  readonly crash: readonly [number, number] | null;
  readonly broken: number | null;
  readonly down: readonly [number, number] | null;
}

export function queueFaultTimes(fault: QueueFault): QueueFaultTimes {
  const has = (f: QueueFault) => fault === f || fault === "all";
  return {
    burst: has("burst") ? [5, 10] : null,
    crash: has("crash") ? [24, 24 + ORDER_QUEUE.restart] : null,
    broken: has("broken") ? 32 : null,
    down: has("down") ? [42, 50] : null,
  };
}

/** Mean seconds of work per order. */
export const meanOrderWork = (): number => ORDER_QUEUE.normal * (1 - ORDER_QUEUE.slowShare) + ORDER_QUEUE.slow * ORDER_QUEUE.slowShare;

/** Seconds until a burst has been worked off: what piled up, divided by the capacity that is left over. */
export function drainSeconds(perSecond: number, burstPerSecond: number, burstSeconds: number, workers: number, work: number): number {
  const spare = workers / work - perSecond;
  const pile = Math.max(0, burstPerSecond - workers / work) * burstSeconds;
  return pile === 0 ? 0 : spare > 0 ? pile / spare : Infinity;
}

const { step: STEP } = ORDER_QUEUE;
const ticks = (seconds: number) => Math.round(seconds / STEP);
const within = (span: readonly [number, number] | null, t: number) => span !== null && t >= ticks(span[0]) && t < ticks(span[1]);

interface Job {
  readonly at: number;
  readonly slow: boolean;
  readonly broken: boolean;
  fate: OrderFate;
  settled: number | null;
  charges: number;
  tries: number;
}

export function simulateOrderQueue(design: OrderQueueDesign, traffic: OrderTraffic): OrderQueueResult {
  const times = queueFaultTimes(traffic.fault);
  const jobs: Job[] = [];
  const arrivals = seededRandom(traffic.seed);
  const add = (at: number, slow: boolean, broken: boolean) => jobs.push({ at, slow, broken, fate: "open", settled: null, charges: 0, tries: 0 });
  for (let t = 0; ; ) {
    const rate = traffic.perSecond * (times.burst && t >= times.burst[0] && t < times.burst[1] ? ORDER_QUEUE.burstFactor : 1);
    t += -Math.log(1 - arrivals()) / rate;
    if (t >= ORDER_QUEUE.duration) break;
    add(ticks(t), arrivals() < ORDER_QUEUE.slowShare, false);
  }
  if (times.broken !== null) for (let i = 0; i < ORDER_QUEUE.broken; i++) add(ticks(times.broken) + i, false, true);
  jobs.sort((a, b) => a.at - b.at);

  const luck = seededRandom(traffic.seed + 1000);
  const runs: { order: number; worker: number; start: number; charged: number | null; end: number; result: OrderRun["result"]; again: boolean }[] = [];
  const busy: number[] = Array.from({ length: design.workers }, () => -1);
  /** Ready orders, oldest first. */
  const ready: number[] = [];
  /** When a hidden or paused order becomes ready again. */
  const later = new Map<number, { at: number; paused: boolean }>();
  const samples: QueueSample[] = [];
  let [next, done, lost, aside, charges, twice] = [0, 0, 0, 0, 0, 0];

  const settle = (i: number, fate: OrderFate, t: number) => {
    const job = jobs[i]!;
    if (job.fate === "done" || job.fate === fate) return;
    // An order set aside while a slow worker still had it can end up done after all.
    if (job.fate === "aside") aside--;
    job.fate = fate;
    job.settled = t;
    if (fate === "done") done++;
    else if (fate === "aside") aside++;
    else lost++;
  };
  const offer = (i: number, t: number) => {
    if (design.tries && jobs[i]!.tries >= design.tries) return settle(i, "aside", t);
    let k = ready.length;
    while (k > 0 && ready[k - 1]! > i) k--;
    ready.splice(k, 0, i);
  };
  const begin = (i: number, worker: number, t: number) => {
    jobs[i]!.tries++;
    busy[worker] = runs.push({ order: i, worker, start: t, charged: null, end: -1, result: "done", again: false }) - 1;
    if (design.queue && design.confirm === "after") later.set(i, { at: t + ticks(design.hide), paused: false });
  };
  const stop = (worker: number, t: number, result: OrderRun["result"]) => {
    const run = runs[busy[worker]!]!;
    run.end = t;
    run.result = result;
    busy[worker] = -1;
    const i = run.order;
    if (result === "done") {
      settle(i, "done", t);
      later.delete(i);
      const k = ready.indexOf(i);
      if (k >= 0) ready.splice(k, 1);
    } else if (!design.queue || design.confirm === "before") {
      settle(i, design.queue ? "lost" : "refused", t);
    } else if (result === "failed" && jobs[i]!.fate === "open" && !ready.includes(i)) {
      // The worker hands it back. After a crash nobody does, so it stays hidden until the time is up.
      const wait = design.pauses ? ORDER_QUEUE.pause * 2 ** (jobs[i]!.tries - 1) * (0.5 + luck()) : 0;
      later.set(i, { at: t + ticks(wait), paused: true });
    }
  };

  const last = ticks(ORDER_QUEUE.limit);
  const every = ticks(ORDER_QUEUE.sample);
  for (let t = 0; t <= last; t++) {
    const down = within(times.crash, t);
    if (times.crash && t === ticks(times.crash[0])) busy.forEach((r, w) => r >= 0 && stop(w, t, "cut"));
    // Work in progress.
    busy.forEach((r, w) => {
      if (r < 0) return;
      const run = runs[r]!;
      const job = jobs[run.order]!;
      const length = ticks(job.slow ? ORDER_QUEUE.slow : ORDER_QUEUE.normal);
      const age = t - run.start;
      if (age === Math.round(length * ORDER_QUEUE.chargeAt)) {
        if (job.broken || within(times.down, t)) return stop(w, t, "failed");
        if (!(design.key && job.charges > 0)) {
          run.charged = t;
          run.again = job.charges > 0;
          job.charges++;
          charges++;
          if (job.charges === 2) twice++;
        }
      }
      if (age === length) return stop(w, t, "done");
      const hidden = later.get(run.order);
      if (design.extend && hidden && !hidden.paused) hidden.at = t + ticks(design.hide);
    });
    for (const [i, { at }] of later) {
      if (at > t) continue;
      later.delete(i);
      offer(i, t);
    }
    while (next < jobs.length && jobs[next]!.at <= t) {
      if (design.queue) offer(next, t);
      else {
        const free = down ? -1 : busy.indexOf(-1);
        if (free >= 0) begin(next, free, t);
        else settle(next, "refused", t);
      }
      next++;
    }
    if (!down) for (let w = 0; w < busy.length && ready.length; w++) if (busy[w] === -1) begin(ready.shift()!, w, t);
    if (t % every === 0) {
      let paused = 0;
      for (const hidden of later.values()) if (hidden.paused) paused++;
      samples.push({ waiting: ready.length, returned: ready.filter((i) => jobs[i]!.tries > 0).length, paused, aside, done, lost, charges, twice, workers: busy.map((r) => (down ? -2 : r)) });
      if (t >= ticks(ORDER_QUEUE.duration) && next === jobs.length && busy.every((r) => r === -1 || jobs[runs[r]!.order]!.broken) && jobs.every((j) => (j.broken && !design.tries) || j.fate !== "open")) break;
    }
  }
  const end = (samples.length - 1) * every;
  for (const run of runs) if (run.end < 0) run.end = end;

  const good = jobs.filter((j) => !j.broken);
  const count = (fate: OrderFate) => good.filter((j) => j.fate === fate).length;
  const waits = good.map((j) => (j.fate === "done" ? (j.settled! - j.at) * STEP : Infinity)).sort((a, b) => a - b);
  const at = (q: number) => waits[Math.min(waits.length - 1, Math.ceil(waits.length * q) - 1)]!;
  return {
    orders: jobs.map((j) => ({ at: j.at * STEP, slow: j.slow, broken: j.broken, fate: j.fate, settled: j.settled === null ? null : j.settled * STEP, charges: j.charges })),
    runs: runs.map((r) => ({ ...r, start: r.start * STEP, charged: r.charged === null ? null : r.charged * STEP, end: r.end * STEP })),
    samples,
    good: good.length,
    done: count("done"),
    refused: count("refused"),
    lost: count("lost"),
    aside: count("aside"),
    open: count("open"),
    broken: jobs.length - good.length,
    brokenAside: jobs.filter((j) => j.broken && j.fate === "aside").length,
    chargedTwice: twice,
    median: at(0.5),
    p99: at(0.99),
  };
}
