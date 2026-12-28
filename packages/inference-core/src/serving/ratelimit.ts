import { seededRandom } from "../random.js";

/** Several users call one server through a gate that counts. The same requests run through every way of counting. */
export type GateMethod = "none" | "fixed" | "sliding" | "bucket";
/** Where the counts live when there are several gates. */
export type GateStore = "alone" | "race" | "atomic";
/** What an honest client does after a refusal. */
export type GateClient = "quit" | "atOnce" | "told" | "jitter";
export type GateUser = "ana" | "ben" | "cleo" | "huge" | "script";

export const GATE_USERS: readonly GateUser[] = ["ana", "ben", "cleo", "huge", "script"];
export const HONEST_USERS: readonly GateUser[] = ["ana", "ben", "cleo"];

export interface GateDesign {
  readonly method: GateMethod;
  /** Allowed per second and user. */
  readonly rate: number;
  /** Bucket size. The windows ignore it: they allow rate × window. */
  readonly burst: number;
  /** One count for each user, or one for all of them with room for all. */
  readonly shared: boolean;
  /** Count work instead of requests: reserve the most a request may use, give back what is left over. */
  readonly byWork: boolean;
  readonly gates: number;
  readonly store: GateStore;
  readonly client: GateClient;
}

export interface GateTraffic {
  readonly huge: boolean;
  readonly script: boolean;
}

export const GATE = {
  /** Requests arrive for this long. */
  seconds: 16,
  window: 4,
  /** Work the server does per second. A small request is 1. */
  capacity: 24,
  /** People wait this long for an answer, retries included. */
  patience: 3,
  /** To the shared store and back. */
  trip: 0.01,
  /** Work for saying no. */
  refuse: 0.03,
  /** A client that retries at once needs this long to do so. */
  again: 0.05,
  /** Random extra wait with "jitter", at most. */
  spread: 1,
  /** Largest reservation: the biggest answer a huge request may ask for. */
  most: 8,
  attack: [3, 13],
} as const;

/* ── Counting ─────────────────────────────────────────────────────────── */

/** What the gate remembers. Never changed in place, so a copy that was read earlier stays old. */
export type GateState =
  | { readonly kind: "bucket"; readonly tokens: number; readonly at: number }
  | { readonly kind: "fixed"; readonly window: number; readonly count: number }
  | { readonly kind: "sliding"; readonly log: readonly { readonly t: number; readonly n: number; readonly id: number }[] };

export interface LimitRule {
  readonly method: Exclude<GateMethod, "none">;
  readonly rate: number;
  readonly burst: number;
}

export const gateLimit = ({ method, rate, burst }: LimitRule): number => (method === "bucket" ? burst : rate * GATE.window);

export const freshGate = (rule: LimitRule): GateState => (rule.method === "bucket" ? { kind: "bucket", tokens: rule.burst, at: 0 } : rule.method === "fixed" ? { kind: "fixed", window: 0, count: 0 } : { kind: "sliding", log: [] });

/** How much may still pass right now. */
export function gateRoom(rule: LimitRule, state: GateState, t: number): number {
  if (state.kind === "bucket") return Math.min(rule.burst, state.tokens + Math.max(0, t - state.at) * rule.rate);
  const limit = gateLimit(rule);
  if (state.kind === "fixed") return state.window === Math.floor(t / GATE.window) ? limit - state.count : limit;
  return limit - state.log.reduce((sum, e) => sum + (e.t > t - GATE.window ? e.n : 0), 0);
}

export interface GateAnswer {
  readonly ok: boolean;
  readonly state: GateState;
  /** If refused: seconds until this request would fit, if nobody else came. */
  readonly wait: number;
}

/** One request that needs `n`. */
export function askGate(rule: LimitRule, state: GateState, t: number, n: number, id = 0): GateAnswer {
  const room = gateRoom(rule, state, t);
  const ok = room >= n - 1e-9;
  if (state.kind === "bucket") return ok ? { ok, wait: 0, state: { kind: "bucket", tokens: room - n, at: t } } : { ok, state, wait: n > rule.burst ? Infinity : (n - room) / rule.rate };
  const W = GATE.window;
  if (state.kind === "fixed") {
    const window = Math.floor(t / W);
    if (ok) return { ok, wait: 0, state: { kind: "fixed", window, count: (state.window === window ? state.count : 0) + n } };
    return { ok, state, wait: n > gateLimit(rule) ? Infinity : (window + 1) * W - t };
  }
  const log = state.log.filter((e) => e.t > t - W);
  if (ok) return { ok, wait: 0, state: { kind: "sliding", log: [...log, { t, n, id }] } };
  let free = room;
  for (const e of log) if ((free += e.n) >= n - 1e-9) return { ok, state, wait: e.t + W - t };
  return { ok, state, wait: Infinity };
}

/** Give back what a request reserved at time `then` and did not use. */
export function refundGate(rule: LimitRule, state: GateState, t: number, n: number, then: number, id = 0): GateState {
  if (state.kind === "bucket") return { kind: "bucket", tokens: Math.min(rule.burst, gateRoom(rule, state, t) + n), at: t };
  if (state.kind === "fixed") return state.window === Math.floor(then / GATE.window) ? { ...state, count: Math.max(0, state.count - n) } : state;
  return { kind: "sliding", log: state.log.map((e) => (e.id === id ? { ...e, n: e.n - n } : e)) };
}

/** The cheap sliding window: two counts instead of a list. It assumes the last window was filled evenly. */
export const slidingEstimate = (before: number, now: number, along: number): number => before * (1 - along) + now;

/* ── The traffic ──────────────────────────────────────────────────────── */

export interface GateRequest {
  readonly id: number;
  readonly user: GateUser;
  readonly t: number;
  /** Work it really takes, and the most it may take, which is all the gate knows. */
  readonly work: number;
  readonly most: number;
}

export function gateRequests(traffic: GateTraffic, seed: number): GateRequest[] {
  const random = seededRandom(seed);
  const list: Omit<GateRequest, "id">[] = [];
  const small = (user: GateUser, t: number) => list.push({ user, t, work: 1, most: 1 });
  for (const user of ["ana", "ben"] as const) for (let i = 0; i < GATE.seconds * 2; i++) small(user, (i + random()) / 2);
  for (let burst = 1; burst < GATE.seconds; burst += 5) for (let i = 0; i < 10; i++) small("cleo", burst + random() * 0.1);
  // Drawn even when switched off, so that the others stay the same.
  for (let i = 0; i < GATE.seconds * 2; i++) {
    const [t, work] = [(i + random()) / 2, 3 + Math.floor(random() * 6)];
    if (traffic.huge) list.push({ user: "huge", t, work, most: GATE.most });
  }
  if (traffic.script) for (let t: number = GATE.attack[0]; t < GATE.attack[1] - 1e-9; t += 0.25) for (let i = 0; i < 12; i++) small("script", t + i * 0.0002);
  return list.sort((a, b) => a.t - b.t).map((r, id) => ({ ...r, id }));
}

/* ── The run ──────────────────────────────────────────────────────────── */

export interface GateTry {
  readonly id: number;
  readonly user: GateUser;
  /** When it knocked, and when it had its answer from the gate. */
  readonly t: number;
  readonly decided: number;
  readonly gate: number;
  readonly ok: boolean;
}

export interface GateOutcome {
  readonly request: GateRequest;
  readonly tries: number;
  /** When it was let in, or null. */
  readonly passed: number | null;
  /** When the server began and ended its work, or null if nobody waited for the answer any more. */
  readonly start: number | null;
  readonly done: number | null;
}

export interface GateRun {
  readonly design: GateDesign;
  readonly tries: readonly GateTry[];
  readonly outcomes: readonly GateOutcome[];
  /** Every change of every count, in order of time, by key and gate (see gateKey). */
  readonly states: ReadonlyMap<string, readonly { readonly t: number; readonly state: GateState }[]>;
  readonly end: number;
}

export const gateRule = (d: GateDesign): LimitRule | null => (d.method === "none" ? null : { method: d.method, rate: d.rate * (d.shared ? GATE_USERS.length : 1), burst: d.burst * (d.shared ? GATE_USERS.length : 1) });
export const gateKey = (d: GateDesign, user: GateUser, gate: number): string => `${d.shared ? "all" : user}/${d.store === "alone" ? gate : 0}`;

export function runGate(design: GateDesign, traffic: GateTraffic, seed = 1): GateRun {
  const random = seededRandom(seed + 1000);
  const rule = gateRule(design);
  const requests = gateRequests(traffic, seed);
  const out = requests.map((request) => ({ request, tries: 0, passed: null as number | null, start: null as number | null, done: null as number | null }));
  const tries: GateTry[] = [];
  const states = new Map<string, { t: number; state: GateState }[]>();
  const now = (key: string): GateState => {
    if (!states.has(key)) states.set(key, [{ t: 0, state: freshGate(rule!) }]);
    return states.get(key)!.at(-1)!.state;
  };
  const save = (key: string, t: number, state: GateState) => states.get(key)!.push({ t, state });

  // A small list of things to do, earliest first; equal times keep their order.
  const heap: { t: number; n: number; run: (t: number) => void }[] = [];
  let count = 0;
  const before = (a: number, b: number) => heap[a]!.t < heap[b]!.t || (heap[a]!.t === heap[b]!.t && heap[a]!.n < heap[b]!.n);
  const swap = (a: number, b: number) => ([heap[a], heap[b]] = [heap[b]!, heap[a]!]);
  const at = (t: number, run: (t: number) => void) => {
    heap.push({ t, n: count++, run });
    for (let i = heap.length - 1; i > 0 && before(i, (i - 1) >> 1); i = (i - 1) >> 1) swap(i, (i - 1) >> 1);
  };
  const next = () => {
    const top = heap[0]!;
    const last = heap.pop()!;
    if (heap.length) {
      heap[0] = last;
      for (let i = 0; ; ) {
        let c = 2 * i + 1;
        if (c >= heap.length) break;
        if (c + 1 < heap.length && before(c + 1, c)) c++;
        if (!before(c, i)) break;
        swap(i, c);
        i = c;
      }
    }
    return top;
  };

  let free = 0; // when the server has worked off everything in line
  const line: number[] = [];
  let working = false;
  const serve = (t: number) => {
    if (working) return;
    const id = line.shift();
    if (id === undefined) return;
    const o = out[id]!;
    if (t > o.request.t + GATE.patience) return serve(t); // nobody waits for this one any more
    const start = Math.max(t, free);
    working = true;
    free = start + o.request.work / GATE.capacity;
    o.start = start;
    o.done = free;
    at(free, (end) => {
      working = false;
      const r = o.request;
      if (rule && design.byWork && r.most > r.work) {
        const key = gateKey(design, r.user, gateOf.get(r.id)!);
        save(key, end, refundGate(rule, now(key), end, r.most - r.work, o.passed!, r.id));
      }
      serve(end);
    });
  };
  const gateOf = new Map<number, number>();
  let turn = 0;

  const knock = (id: number, t: number) => {
    const o = out[id]!;
    const r = o.request;
    const gate = turn++ % design.gates;
    o.tries++;
    const answer = (decided: number, ok: boolean, wait: number) => {
      tries.push({ id, user: r.user, t, decided, gate, ok });
      if (ok) {
        o.passed = decided;
        gateOf.set(id, gate);
        line.push(id);
        serve(decided);
        return;
      }
      free = Math.max(free, decided) + GATE.refuse / GATE.capacity;
      // The script sends its next batch anyway.
      if (r.user === "script" || design.client === "quit" || wait === Infinity) return;
      const pause = design.client === "atOnce" ? GATE.again : wait + 1e-6 + (design.client === "jitter" ? random() * GATE.spread : 0);
      if (decided + pause < r.t + GATE.patience) at(decided + pause, (later) => knock(id, later));
    };
    if (!rule) return answer(t, true, 0);
    const need = design.byWork ? r.most : 1;
    const key = gateKey(design, r.user, gate);
    if (design.store === "alone" || design.gates === 1) {
      const a = askGate(rule, now(key), t, need, id);
      if (a.ok) save(key, t, a.state);
      return answer(t, a.ok, a.wait);
    }
    at(t + GATE.trip / 2, (there) => {
      const a = askGate(rule, now(key), there, need, id);
      if (design.store === "atomic") {
        if (a.ok) save(key, there, a.state);
        return at(there + GATE.trip / 2, (back) => answer(back, a.ok, a.wait));
      }
      // Read, decide at the gate, then write back. Whatever others wrote in between is overwritten.
      if (!a.ok) return at(there + GATE.trip / 2, (back) => answer(back, false, a.wait));
      at(there + GATE.trip, (write) => save(key, write, a.state));
      at(there + GATE.trip * 1.5, (back) => answer(back, true, 0));
    });
  };
  for (const r of requests) at(r.t, (t) => knock(r.id, t));
  let end = 0;
  while (heap.length) {
    const job = next();
    end = job.t;
    job.run(job.t);
  }
  return { design, tries, outcomes: out, states, end };
}

/** Room left at one gate at a moment, or null without a limit. */
export function roomAt(run: GateRun, user: GateUser, gate: number, t: number): number | null {
  const rule = gateRule(run.design);
  if (!rule) return null;
  const list = run.states.get(gateKey(run.design, user, gate));
  if (!list) return gateLimit(rule);
  let [lo, hi] = [0, list.length - 1];
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (list[mid]!.t <= t) lo = mid;
    else hi = mid - 1;
  }
  return Math.max(0, gateRoom(rule, list[lo]!.state, t));
}

export interface GateSummary {
  /** Requests of Ana, Ben and Cleo, and how many had their answer in time. */
  readonly honest: number;
  readonly served: number;
  /** Seconds from the first try to the answer, for the slowest 1% of those. null: they never got one. */
  readonly slowest: number | null;
  readonly typical: number | null;
  /** Work per second the script got through while it ran, and the same for the huge requests. */
  readonly script: number;
  readonly huge: number;
  /** Tries per honest request. */
  readonly tries: number;
  /** Most work let in within any second. */
  readonly peak: number;
}

/** The most that passed within any stretch of `span` seconds, and where it starts. */
export function busiestSpan(passed: readonly { readonly t: number; readonly n: number }[], span: number): { readonly from: number; readonly n: number } {
  const list = [...passed].sort((a, b) => a.t - b.t);
  let [best, from, sum, j] = [0, 0, 0, 0];
  for (const p of list) {
    sum += p.n;
    while (list[j]!.t <= p.t - span) sum -= list[j++]!.n;
    if (sum > best) [best, from] = [sum, list[j]!.t];
  }
  return { from, n: best };
}

export function gateSummary({ outcomes }: GateRun): GateSummary {
  const inTime = (o: GateOutcome) => o.done !== null && o.done <= o.request.t + GATE.patience;
  const honest = outcomes.filter((o) => HONEST_USERS.includes(o.request.user));
  const waits = honest.map((o) => (inTime(o) ? o.done! - o.request.t : Infinity)).sort((a, b) => a - b);
  const pick = (q: number) => (Number.isFinite(waits[Math.ceil(q * waits.length) - 1]!) ? waits[Math.ceil(q * waits.length) - 1]! : null);
  const passed = (user: GateUser) => outcomes.reduce((s, o) => s + (o.request.user === user && o.passed !== null ? o.request.work : 0), 0);
  return {
    honest: honest.length,
    served: honest.filter(inTime).length,
    slowest: pick(0.99),
    typical: pick(0.5),
    script: passed("script") / (GATE.attack[1] - GATE.attack[0]),
    huge: passed("huge") / GATE.seconds,
    tries: honest.reduce((s, o) => s + o.tries, 0) / honest.length,
    peak: busiestSpan(outcomes.flatMap((o) => (o.passed === null ? [] : [{ t: o.passed, n: o.request.work }])), 1).n,
  };
}
