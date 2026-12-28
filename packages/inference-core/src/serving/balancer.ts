import { seededRandom } from "../random.js";

/**
 * Ordinary web requests spread over a row of servers, with faults, health checks and retries.
 *
 * Each server works on a few requests at once and queues the rest, first come first served. A client
 * that waits too long gives up, but the server does not notice and does the work anyway.
 * Every time, rate and size below is an assumed round number.
 */
export const BALANCER = {
  /** Traffic lasts this long, in seconds; the run goes on until every server is empty. */
  duration: 60,
  /** Requests a server works on at once. */
  slots: 4,
  /** Seconds of work: most requests are light, one in ten is heavy. The average is 0.1 s. */
  light: 0.05,
  heavy: 0.55,
  heavyShare: 0.1,
  /** Seconds until a client gives up on one attempt. */
  timeout: 1,
  /** Seconds until a crashed server refuses a request. */
  refuse: 0.005,
  slowFactor: 8,
  /** Traffic during a spike, compared with before. */
  spikeFactor: 1.6,
  /** A probe goes to every server this often, in seconds; two in a row decide. */
  checkEvery: 1,
  checksNeeded: 2,
  /** With a retry budget, every request earns this much of a retry, up to a small reserve. */
  budgetShare: 0.1,
  budgetReserve: 10,
  /** Seconds between samples of the timeline. */
  sample: 0.25,
} as const;

export type BalancePolicy = "random" | "roundRobin" | "least" | "two";
export type BalanceFault = "none" | "slow" | "crash" | "spike" | "all";

export interface BalancerDesign {
  readonly policy: BalancePolicy;
  readonly servers: number;
  /** Seconds between the load reports the balancer works from. 0 means it always knows. */
  readonly reportEvery: number;
  readonly healthChecks: boolean;
  /** Extra attempts after a failure or a timeout. */
  readonly retries: number;
  readonly retryBudget: boolean;
}

export interface BalancerTraffic {
  readonly perSecond: number;
  readonly fault: BalanceFault;
  /** The server that slows down or crashes. */
  readonly victim: number;
  readonly seed: number;
}

/** When each trouble starts and ends, in seconds. In a bad minute all three come one after another. */
export function faultTimes(fault: BalanceFault): { readonly slow: readonly [number, number] | null; readonly crash: readonly [number, number] | null; readonly spike: readonly [number, number] | null } {
  if (fault === "all") return { slow: [8, 18], crash: [23, 35], spike: [40, 45] };
  return { slow: fault === "slow" ? [15, 35] : null, crash: fault === "crash" ? [15, 35] : null, spike: fault === "spike" ? [15, 21] : null };
}

export interface BalancerSample {
  readonly t: number;
  /** Requests on each server, being worked on or queued. */
  readonly loads: readonly number[];
  /** Whether the balancer still sends to each server. */
  readonly inRotation: readonly boolean[];
  /** Counted from the start. */
  readonly arrived: number;
  readonly attempts: number;
  readonly good: number;
  readonly failed: number;
}

export interface BalancerAttempt {
  readonly request: number;
  readonly start: number;
  readonly server: number;
  readonly retry: boolean;
  end: number;
  outcome: "good" | "refused" | "timeout";
}

export interface BalancerResult {
  readonly requests: number;
  readonly good: number;
  readonly goodShare: number;
  /** Seconds from arrival to a good answer, retries included. */
  readonly median: number;
  readonly p99: number;
  /** Attempts for each request. */
  readonly amplification: number;
  /** Attempts sent to each server. */
  readonly sent: readonly number[];
  readonly samples: readonly BalancerSample[];
  readonly attempts: readonly BalancerAttempt[];
  /** Requests a second that the servers can finish when all are well. */
  readonly capacity: number;
}

export const meanWork = (): number => BALANCER.light * (1 - BALANCER.heavyShare) + BALANCER.heavy * BALANCER.heavyShare;

/** Servers for a steady load, each busy for at most `target` of the time, plus `spare` that may fail. */
export function serversNeeded(perSecond: number, seconds: number, slots: number, target: number, spare: number): number {
  // Rounded first, so that 8.000000001 does not become 9.
  return Math.ceil(Number(((perSecond * seconds) / slots / target).toFixed(9))) + spare;
}

/** Items ordered by time, then by insertion. */
class Agenda<T> {
  private readonly heap: { at: number; order: number; item: T }[] = [];
  private order = 0;
  get size() {
    return this.heap.length;
  }
  push(at: number, item: T) {
    const h = this.heap;
    h.push({ at, order: this.order++, item });
    for (let i = h.length - 1; i > 0; ) {
      const up = (i - 1) >> 1;
      if (!before(h[i]!, h[up]!)) break;
      [h[i], h[up]] = [h[up]!, h[i]!];
      i = up;
    }
  }
  pop(): { at: number; item: T } {
    const h = this.heap;
    const top = h[0]!;
    const last = h.pop()!;
    if (h.length) {
      h[0] = last;
      for (let i = 0; ; ) {
        let least = i;
        for (const c of [2 * i + 1, 2 * i + 2]) if (c < h.length && before(h[c]!, h[least]!)) least = c;
        if (least === i) break;
        [h[i], h[least]] = [h[least]!, h[i]!];
        i = least;
      }
    }
    return top;
  }
}
const before = (a: { at: number; order: number }, b: { at: number; order: number }) => a.at < b.at || (a.at === b.at && a.order < b.order);

type Event =
  | { kind: "arrive" }
  | { kind: "finish"; server: number; attempt: number; life: number }
  | { kind: "refused"; attempt: number }
  | { kind: "timeout"; attempt: number }
  | { kind: "crash" }
  | { kind: "check" };

interface Server {
  running: Set<number>;
  queue: number[];
  head: number;
  up: boolean;
  /** Counts crashes, so that work from before one cannot finish after it. */
  life: number;
  inRotation: boolean;
  /** Probes in a row that disagree with inRotation. */
  streak: number;
}

export function simulateBalancer(design: BalancerDesign, traffic: BalancerTraffic): BalancerResult {
  const B = BALANCER;
  if (design.servers < 1) throw new RangeError("needs at least one server");
  const victim = Math.min(traffic.victim, design.servers - 1);
  const times = faultTimes(traffic.fault);
  const during = (span: readonly [number, number] | null, t: number) => span !== null && t >= span[0] && t < span[1];

  // Traffic has its own stream of draws, so every design meets the same requests.
  const random = seededRandom(traffic.seed);
  const pickRandom = seededRandom(traffic.seed + 7919);
  const requests: { arrival: number; work: number; tries: number; good: boolean; tried: number[] }[] = [];
  for (let t = 0; ; ) {
    t += -Math.log(1 - random()) / (traffic.perSecond * (during(times.spike, t) ? B.spikeFactor : 1));
    if (t >= B.duration) break;
    requests.push({ arrival: t, work: random() < B.heavyShare ? B.heavy : B.light, tries: 0, good: false, tried: [] });
  }

  const servers: Server[] = Array.from({ length: design.servers }, () => ({ running: new Set(), queue: [], head: 0, up: true, life: 0, inRotation: true, streak: 0 }));
  const load = (s: Server) => s.running.size + s.queue.length - s.head;
  let report = servers.map(() => 0);
  let reportAt = -Infinity;
  const attempts: BalancerAttempt[] = [];
  const settled: boolean[] = [];
  const sent = servers.map(() => 0);
  const latencies: number[] = [];
  const samples: BalancerSample[] = [];
  const agenda = new Agenda<Event>();
  let next = 0;
  let turn = 0;
  let budget: number = B.budgetReserve;
  let good = 0;
  let failed = 0;

  const pick = (now: number, tried: readonly number[]): number => {
    const allowed = servers.map((_, i) => i).filter((i) => servers[i]!.inRotation);
    const all = allowed.length ? allowed : servers.map((_, i) => i);
    // A retry goes somewhere else when it can.
    const fresh = all.filter((i) => !tried.includes(i));
    const options = fresh.length ? fresh : all;
    const any = () => options[Math.floor(pickRandom() * options.length)]!;
    if (design.policy === "random") return any();
    if (design.policy === "roundRobin") {
      for (;;) {
        const i = turn++ % servers.length;
        if (options.includes(i)) return i;
      }
    }
    if (design.reportEvery > 0 && now - reportAt >= design.reportEvery) {
      report = servers.map(load);
      reportAt = Math.floor(now / design.reportEvery) * design.reportEvery;
    }
    const known = (i: number) => (design.reportEvery > 0 ? report[i]! : load(servers[i]!));
    if (design.policy === "two") {
      if (options.length === 1) return options[0]!;
      // Two different servers: the second draw skips the first.
      const first = Math.floor(pickRandom() * options.length);
      const second = (first + 1 + Math.floor(pickRandom() * (options.length - 1))) % options.length;
      return known(options[second]!) < known(options[first]!) ? options[second]! : options[first]!;
    }
    const least = Math.min(...options.map(known));
    const ties = options.filter((i) => known(i) === least);
    return ties[Math.floor(pickRandom() * ties.length)]!;
  };

  const begin = (now: number, index: number, id: number) => {
    const work = requests[attempts[id]!.request]!.work * (index === victim && during(times.slow, now) ? B.slowFactor : 1);
    servers[index]!.running.add(id);
    agenda.push(now + work, { kind: "finish", server: index, attempt: id, life: servers[index]!.life });
  };
  const send = (now: number, request: number) => {
    const r = requests[request]!;
    const index = pick(now, r.tried);
    const id = attempts.length;
    attempts.push({ request, start: now, server: index, retry: r.tries > 0, end: now, outcome: "timeout" });
    settled.push(false);
    sent[index]!++;
    r.tries++;
    r.tried.push(index);
    const s = servers[index]!;
    if (!s.up) {
      agenda.push(now + B.refuse, { kind: "refused", attempt: id });
      return;
    }
    if (s.running.size < B.slots) begin(now, index, id);
    else s.queue.push(id);
    agenda.push(now + B.timeout, { kind: "timeout", attempt: id });
  };
  const fail = (now: number, id: number, outcome: "refused" | "timeout") => {
    if (settled[id]) return;
    settled[id] = true;
    attempts[id]!.end = now;
    attempts[id]!.outcome = outcome;
    const r = requests[attempts[id]!.request]!;
    if (r.tries <= design.retries && (!design.retryBudget || budget >= 1)) {
      if (design.retryBudget) budget--;
      send(now, attempts[id]!.request);
    } else failed++;
  };

  if (requests.length) agenda.push(requests[0]!.arrival, { kind: "arrive" });
  if (times.crash) agenda.push(times.crash[0], { kind: "crash" });
  if (design.healthChecks) agenda.push(B.checkEvery, { kind: "check" });
  while (agenda.size > 0) {
    const { at: now, item: event } = agenda.pop();
    while (samples.length * B.sample <= now) samples.push({ t: samples.length * B.sample, loads: servers.map(load), inRotation: servers.map((s) => s.inRotation), arrived: next, attempts: attempts.length, good, failed });
    servers[victim]!.up = !during(times.crash, now);
    switch (event.kind) {
      case "arrive": {
        budget = Math.min(B.budgetReserve, budget + B.budgetShare);
        send(now, next++);
        if (next < requests.length) agenda.push(requests[next]!.arrival, { kind: "arrive" });
        break;
      }
      case "finish": {
        const s = servers[event.server]!;
        if (event.life !== s.life) break;
        s.running.delete(event.attempt);
        if (!settled[event.attempt]) {
          settled[event.attempt] = true;
          const a = attempts[event.attempt]!;
          a.end = now;
          a.outcome = "good";
          good++;
          latencies.push(now - requests[a.request]!.arrival);
        }
        if (s.head < s.queue.length) begin(now, event.server, s.queue[s.head++]!);
        break;
      }
      case "refused":
      case "timeout":
        fail(now, event.attempt, event.kind);
        break;
      case "crash": {
        const s = servers[victim]!;
        const lost = [...s.running, ...s.queue.slice(s.head)];
        s.running.clear();
        s.queue = [];
        s.head = 0;
        s.life++;
        for (const id of lost) fail(now, id, "refused");
        break;
      }
      case "check":
        for (const s of servers) {
          s.streak = s.up === s.inRotation ? 0 : s.streak + 1;
          if (s.streak >= B.checksNeeded) {
            s.inRotation = s.up;
            s.streak = 0;
          }
        }
        if (now < B.duration) agenda.push(now + B.checkEvery, { kind: "check" });
        break;
    }
  }
  samples.push({ t: samples.length * B.sample, loads: servers.map(load), inRotation: servers.map((s) => s.inRotation), arrived: next, attempts: attempts.length, good, failed });
  latencies.sort((a, b) => a - b);
  const at = (q: number) => latencies[Math.min(latencies.length - 1, Math.floor(latencies.length * q))] ?? 0;
  return {
    requests: requests.length,
    good,
    goodShare: good / Math.max(1, requests.length),
    median: at(0.5),
    p99: at(0.99),
    amplification: attempts.length / Math.max(1, requests.length),
    sent,
    samples,
    attempts,
    capacity: (design.servers * B.slots) / meanWork(),
  };
}
