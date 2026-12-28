import { seededRandom } from "../random.js";

/**
 * A shop keeps its orders in a database. It can add an index, more copies of the data, and more shards.
 * Time moves in steps of 1 ms. All times and rates are round numbers, not measurements.
 *
 * A machine does one thing at a time, in the order things arrive. Every copy repeats every write of its shard.
 */
export const DB = {
  /** Seconds in which requests are sent. */
  duration: 12,
  /** A person gives up after this many seconds. */
  timeout: 2,
  /** Seconds between samples for the picture. */
  sample: 0.05,
  /** Seconds of work: a read with an index, a read that looks at every row, a write, and keeping the index up to date. */
  read: 0.01,
  scan: 0.1,
  write: 0.016,
  index: 0.004,
  /** Seconds until a change made by the leader has arrived at its copies. */
  ship: 0.2,
  /** The leader dies at this time. A copy takes over after `failover`; without copies the machine is back after `restart`. */
  crash: 5,
  failover: 1,
  restart: 4,
  customers: 500,
  /** Share of all requests that come from the big customer. */
  big: 0.3,
  /** Share of reads that ask for the newest orders of all customers. */
  everyone: 0.1,
  /** Share of reads by somebody who looks at what they saved a moment ago. */
  own: 0.3,
  /** With the leader rule, somebody who saved something reads from the leader for this many seconds. */
  leaderFor: 2,
} as const;

export type DbKey = "customer" | "spread" | "order" | "date";
export type DbTrouble = "none" | "big" | "crash" | "all";

export interface DbDesign {
  readonly index: boolean;
  readonly shards: number;
  /** Machines that hold the same shard, the leader included. */
  readonly copies: number;
  /** What decides the shard. "spread" is by customer, but the orders of the big one go to all shards. */
  readonly key: DbKey;
  /** Where people read just after they saved something. */
  readonly own: "any" | "leader";
  /** When a write counts as saved: once the leader has it, or once a copy has it too. */
  readonly saved: "leader" | "copy";
}

export interface DbTraffic {
  readonly reads: number;
  readonly writes: number;
  readonly trouble: DbTrouble;
  readonly seed: number;
}

export type DbFate = "open" | "ok" | "late";

export interface DbRequest {
  readonly write: boolean;
  readonly customer: number;
  /** The newest orders of all customers. */
  readonly everyone: boolean;
  readonly sent: number;
  readonly end: number | null;
  readonly fate: DbFate;
  /** The answer misses something this customer had already saved. */
  readonly stale: boolean;
  /** It was confirmed, and then it was gone. */
  readonly lost: boolean;
  /** Shards it had to ask. */
  readonly asked: number;
}

/** Something that crosses a wire: a request to a machine, or a change on its way from the leader to a copy. */
export interface DbMove {
  readonly at: number;
  readonly kind: "read" | "write" | "change";
  readonly machine: number;
  /** The leader it comes from, for changes. */
  readonly from: number;
}

export interface DbSample {
  /** Per machine: requests and changes in line, the one in work included. -1 while it is dead. */
  readonly line: readonly number[];
  /** Per machine: seconds spent so far on reads, writes and repeated writes. */
  readonly work: readonly (readonly [number, number, number])[];
  /** The leader of each shard, or -1 while there is none. */
  readonly leaders: readonly number[];
  readonly answered: number;
  readonly late: number;
  readonly stale: number;
  readonly lost: number;
}

export interface DbMachine {
  readonly shard: number;
  /** Seconds spent on reads, on writes as the leader, and on repeating writes as a copy. */
  readonly reading: number;
  readonly writing: number;
  readonly repeating: number;
}

export interface DbResult {
  readonly requests: readonly DbRequest[];
  readonly moves: readonly DbMove[];
  readonly samples: readonly DbSample[];
  readonly machines: readonly DbMachine[];
  readonly answered: number;
  readonly late: number;
  readonly stale: number;
  /** Reads by somebody who had saved something in the last few seconds. */
  readonly ownReads: number;
  readonly lost: number;
  readonly saved: number;
  /** Seconds, over all requests. Late ones count as Infinity. */
  readonly median: number;
  readonly p99: number;
  /** Share of all writes that went to the busiest shard. */
  readonly topShard: number;
  readonly crashed: number | null;
}

/** A well-mixed number from 0 to 2³² − 1 for a text (FNV-1a, then the finish of MurmurHash3). */
export function dbHash(text: string): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < text.length; i++) h = Math.imul(h ^ text.charCodeAt(i), 0x01000193);
  h = Math.imul(h ^ (h >>> 16), 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  return (h ^ (h >>> 16)) >>> 0;
}

/** Remainder: hash the key and divide by the number of shards. */
export const dbModuloShard = (key: string, shards: number): number => dbHash(key) % shards;

/** Ring: every shard sits at `points` places on a circle. A key belongs to the next place at or after its own. */
export function dbRing(shards: number, points = 100): (key: string) => number {
  const ring = Array.from({ length: shards * points }, (_, i) => ({ at: dbHash(`shard-${Math.floor(i / points)}/${i % points}`), shard: Math.floor(i / points) })).sort((a, b) => a.at - b.at || a.shard - b.shard);
  return (key) => {
    const h = dbHash(key);
    let [low, high] = [0, ring.length];
    while (low < high) {
      const middle = (low + high) >> 1;
      if (ring[middle]!.at < h) low = middle + 1;
      else high = middle;
    }
    return ring[low % ring.length]!.shard;
  };
}

/**
 * Share of the time one machine is busy, if all shards and copies share the work evenly.
 * Above 1 the line only grows. Writes are divided by the shards only: every copy repeats them.
 */
export function dbMachineLoad(o: { reads: number; writes: number; shards: number; copies: number; readTime: number; writeTime: number; askAll?: number }): number {
  const asked = 1 + (o.askAll ?? 0) * (o.shards - 1);
  return (o.writes * o.writeTime) / o.shards + (o.reads * asked * o.readTime) / (o.shards * o.copies);
}

/** Share of reads that must ask every shard. */
export function dbAskAll(key: DbKey, big: boolean): number {
  if (key === "customer") return DB.everyone;
  if (key === "date") return 1 - DB.everyone;
  return key === "order" ? 1 : DB.everyone + (big ? DB.big * (1 - DB.everyone) : 0);
}

/** Machines per shard needed to keep the load at or below `target`, or Infinity if the writes alone are too much. */
export function dbCopiesNeeded(o: { reads: number; writes: number; shards: number; readTime: number; writeTime: number; askAll?: number; target: number }): number {
  const writing = dbMachineLoad({ ...o, reads: 0, copies: 1 });
  const reading = dbMachineLoad({ ...o, writes: 0, copies: 1 });
  const spare = o.target - writing;
  if (reading === 0) return spare >= 0 ? 1 : Infinity;
  return spare <= 0 ? Infinity : Math.max(1, Math.ceil(reading / spare - 1e-9));
}

const ms = (s: number) => Math.round(s * 1000);

interface Request {
  readonly write: boolean;
  readonly customer: number;
  readonly everyone: boolean;
  readonly sent: number;
  /** Decides the shard of a write when the key is the order number. */
  readonly order: number;
  end: number | null;
  fate: DbFate;
  stale: boolean;
  own: boolean;
  lost: boolean;
  asked: number;
  left: number;
}
/** One piece of work for one machine. `need`: the last change of its customer that the answer must contain. */
interface Job {
  readonly request: number;
  readonly shard: number;
  readonly kind: "read" | "write" | "change";
  readonly leaderOnly: boolean;
  readonly change: number;
  readonly need: number;
}

export function simulateDatabase(design: DbDesign, traffic: DbTraffic): DbResult {
  const { shards, copies } = design;
  const hasBig = traffic.trouble === "big" || traffic.trouble === "all";
  const crashes = traffic.trouble === "crash" || traffic.trouble === "all";
  const all = Array.from({ length: shards }, (_, s) => s);

  // The traffic never depends on the design.
  const random = seededRandom(traffic.seed * 7919);
  const someone = () => (hasBig && random() < DB.big ? 0 : 1 + Math.floor(random() * (DB.customers - 1)));
  const requests: Request[] = [];
  const add = (sent: number, write: boolean, customer: number, everyone: boolean) =>
    requests.push({ write, customer, everyone, sent, order: Math.floor(random() * 2 ** 32), end: null, fate: "open", stale: false, own: false, lost: false, asked: 0, left: 0 });
  const arrivals = (perSecond: number) => {
    const times: number[] = [];
    for (let t = 0; ; ) {
      t += -Math.log(1 - random()) / perSecond;
      if (t >= DB.duration) return times;
      times.push(ms(t));
    }
  };
  for (const t of arrivals(traffic.writes)) add(t, true, someone(), false);
  const writes = requests.slice();
  for (const t of arrivals(traffic.reads)) {
    const kind = random();
    // Somebody who sent a write between 0.05 and 0.4 s ago looks at it.
    const recent = kind < DB.own ? writes.filter((w) => w.sent <= t - 50 && w.sent > t - 400) : [];
    const customer = recent.length ? recent[Math.floor(random() * recent.length)]!.customer : someone();
    add(t, false, customer, kind >= 1 - DB.everyone);
  }
  requests.sort((a, b) => a.sent - b.sent || Number(b.write) - Number(a.write));

  const home = Array.from({ length: DB.customers }, (_, c) => dbModuloShard(`customer-${c}`, shards));
  const shardsOf = (r: Request): readonly number[] => {
    if (r.write) {
      if (design.key === "date") return [shards - 1];
      if (design.key === "order" || (design.key === "spread" && hasBig && r.customer === 0)) return [r.order % shards];
      return [home[r.customer]!];
    }
    if (r.everyone) return design.key === "date" ? [shards - 1] : all;
    if (design.key === "customer" || (design.key === "spread" && !(hasBig && r.customer === 0))) return [home[r.customer]!];
    return all;
  };

  const cost = {
    read: ms(design.index ? DB.read : Math.max(DB.read, DB.scan / shards)),
    write: ms(DB.write + (design.index ? DB.index : 0)),
  };
  const machines = Array.from({ length: shards * copies }, (_, m) => ({ shard: Math.floor(m / copies), queue: [] as Job[], now: null as Job | null, done: 0, received: 0, applied: 0, up: true, reading: 0, writing: 0, repeating: 0 }));
  const leader = all.map((s) => s * copies);
  const log = all.map(() => 0);
  const shardWrites = all.map(() => 0);
  /** Work that waits for a machine to come back or take over. */
  const held: Job[] = [];
  /** Changes on their way to the copies. All take equally long, so they arrive in order. */
  let wire: { arrive: number; from: number; change: number; request: number; asked: boolean }[] = [];
  /** Last confirmed change of a customer, per shard, and when it was confirmed. */
  const own = new Map<number, { change: number; at: number }>();
  const slot = (customer: number, shard: number) => customer * shards + shard;
  const confirmed = all.map(() => [] as { change: number; request: number }[]);
  const moves: DbMove[] = [];
  const samples: DbSample[] = [];
  let [answered, late, stale, lost, saved] = [0, 0, 0, 0, 0];
  let crashed: number | null = null;
  let turn = 0;

  const enqueue = (job: Job, t: number) => {
    const lead = leader[job.shard]!;
    let to = lead;
    if (!job.leaderOnly) {
      // The living copy with the shortest line.
      let best = Infinity;
      to = -1;
      for (let k = 0; k < copies; k++) {
        const m = job.shard * copies + ((turn + k) % copies);
        const line = machines[m]!.queue.length + (machines[m]!.now ? 1 : 0);
        if (machines[m]!.up && line < best) [best, to] = [line, m];
      }
      turn++;
    }
    if (to < 0) return void held.push(job);
    machines[to]!.queue.push(job);
    moves.push({ at: t, kind: job.kind, machine: to, from: -1 });
  };
  const finish = (i: number, t: number) => {
    const r = requests[i]!;
    if (r.fate !== "open" || --r.left > 0) return;
    r.end = t;
    r.fate = "ok";
    answered++;
    if (r.stale) stale++;
  };
  const confirm = (i: number, shard: number, change: number, t: number) => {
    const r = requests[i]!;
    // Somebody who gave up a moment ago does not know that it was saved.
    if (r.fate !== "open") return;
    finish(i, t);
    saved++;
    own.set(slot(r.customer, shard), { change, at: t });
    confirmed[shard]!.push({ change, request: i });
  };
  const livingCopies = (shard: number) => machines.some((m, k) => m.shard === shard && m.up && k !== leader[shard]);

  let next = 0;
  let oldest = 0;
  const last = ms(DB.duration + DB.timeout);
  const every = ms(DB.sample);
  for (let t = 0; t <= last; t++) {
    if (crashes && t === ms(DB.crash)) {
      // The leader with the most writes dies. Its shard is without a leader until a copy takes over.
      const shard = shardWrites.indexOf(Math.max(...shardWrites));
      crashed = leader[shard]!;
      const m = machines[crashed]!;
      m.up = false;
      leader[shard] = -1;
      const waiting = [...(m.now ? [m.now] : []), ...m.queue];
      m.queue = [];
      m.now = null;
      if (copies > 1) {
        // Changes that had not arrived are gone. If nobody was told that they are saved, they are simply sent again.
        for (const w of wire) if (w.from === crashed && w.asked) waiting.unshift({ request: w.request, shard, kind: "write", leaderOnly: true, change: 0, need: 0 });
        wire = wire.filter((w) => w.from !== crashed);
      }
      for (const job of waiting) if (job.leaderOnly) held.push(job); else enqueue(job, t);
    }
    if (crashed !== null && t === ms(DB.crash + (copies > 1 ? DB.failover : DB.restart))) {
      const shard = machines[crashed]!.shard;
      let to = crashed;
      if (copies === 1) machines[crashed]!.up = true;
      else {
        to = -1;
        machines.forEach((m, k) => {
          if (m.shard === shard && m.up && (to < 0 || m.received > machines[to]!.received)) to = k;
        });
        const kept = machines[to]!.received;
        for (const c of confirmed[shard]!) {
          if (c.change <= kept) continue;
          requests[c.request]!.lost = true;
          lost++;
        }
        for (const [key, v] of own) if (key % shards === shard && v.change > kept) own.set(key, { ...v, change: kept });
        log[shard] = kept;
      }
      leader[shard] = to;
      for (const job of held.splice(0)) enqueue(job, t);
    }
    // Changes arrive at the copies.
    while (wire.length && wire[0]!.arrive <= t) {
      const w = wire.shift()!;
      const shard = machines[w.from]!.shard;
      machines.forEach((m, k) => {
        if (m.shard !== shard || k === w.from || !m.up) return;
        m.received = w.change;
        m.queue.push({ request: w.request, shard, kind: "change", leaderOnly: false, change: w.change, need: 0 });
      });
      if (w.asked) confirm(w.request, shard, w.change, t);
    }
    // Work that is done.
    machines.forEach((m, k) => {
      const job = m.now;
      if (!job || m.done > t) return;
      m.now = null;
      if (job.kind === "change") m.applied = job.change;
      else if (job.kind === "read") {
        const r = requests[job.request]!;
        if (m.applied < job.need) r.stale = true;
        finish(job.request, t);
      } else {
        const change = (log[job.shard] = log[job.shard]! + 1);
        m.applied = m.received = change;
        const asked = design.saved === "copy" && livingCopies(job.shard);
        if (livingCopies(job.shard)) {
          wire.push({ arrive: t + ms(DB.ship), from: k, change, request: job.request, asked });
          for (let c = job.shard * copies; c < (job.shard + 1) * copies; c++) if (c !== k && machines[c]!.up) moves.push({ at: t, kind: "change", machine: c, from: k });
        }
        if (!asked) confirm(job.request, job.shard, change, t);
      }
    });
    // New requests.
    while (next < requests.length && requests[next]!.sent <= t) {
      const r = requests[next]!;
      const asks = shardsOf(r);
      r.asked = r.left = asks.length;
      // What this customer knows is saved. Only their own orders count, not the list of everybody.
      const mine = r.write || r.everyone ? [] : all.map((s) => own.get(slot(r.customer, s)));
      const recent = mine.some((v) => v && t - v.at < ms(DB.leaderFor));
      r.own = recent;
      if (r.write) shardWrites[asks[0]!]!++;
      for (const shard of asks)
        enqueue({ request: next, shard, kind: r.write ? "write" : "read", leaderOnly: r.write || (design.own === "leader" && recent), change: 0, need: mine[shard]?.change ?? 0 }, t);
      next++;
    }
    // People give up.
    while (oldest < next && requests[oldest]!.sent + ms(DB.timeout) <= t) {
      const r = requests[oldest++]!;
      if (r.fate !== "open") continue;
      r.fate = "late";
      late++;
    }
    // Free machines take the next piece of work, and skip what nobody waits for any more.
    for (const m of machines) {
      while (m.up && !m.now && m.queue.length) {
        const job = m.queue.shift()!;
        if (job.kind !== "change" && requests[job.request]!.fate !== "open") continue;
        const work = job.kind === "read" ? cost.read : cost.write;
        m.now = job;
        m.done = t + work;
        if (t < ms(DB.duration)) m[job.kind === "read" ? "reading" : job.kind === "write" ? "writing" : "repeating"] += work / 1000;
      }
    }
    if (t % every === 0) samples.push({ line: machines.map((m) => (m.up ? m.queue.length + (m.now ? 1 : 0) : -1)), work: machines.map((m) => [m.reading, m.writing, m.repeating] as const), leaders: leader.slice(), answered, late, stale, lost });
  }

  const waits = requests.map((r) => (r.fate === "ok" ? (r.end! - r.sent) / 1000 : Infinity)).sort((a, b) => a - b);
  const at = (q: number) => waits[Math.min(waits.length - 1, Math.max(0, Math.ceil(waits.length * q) - 1))]!;
  return {
    requests: requests.map((r) => ({ write: r.write, customer: r.customer, everyone: r.everyone, sent: r.sent / 1000, end: r.end === null ? null : r.end / 1000, fate: r.fate, stale: r.stale && r.fate === "ok", lost: r.lost, asked: r.asked })),
    moves: moves.map((m) => ({ ...m, at: m.at / 1000 })),
    samples,
    machines: machines.map(({ shard, reading, writing, repeating }) => ({ shard, reading, writing, repeating })),
    answered,
    late,
    stale,
    ownReads: requests.filter((r) => r.own).length,
    lost,
    saved,
    median: at(0.5),
    p99: at(0.99),
    topShard: Math.max(...shardWrites) / Math.max(1, shardWrites.reduce((a, b) => a + b, 0)),
    crashed,
  };
}
