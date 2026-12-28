import { describe, expect, it } from "vitest";
import raw from "../../../practice/32-database-scaling/expected.json";
import { DB, dbAskAll, dbCopiesNeeded, dbMachineLoad, dbModuloShard, dbRing, simulateDatabase, type DbDesign, type DbTraffic } from "../src/index.js";

const BARE: DbDesign = { index: true, shards: 1, copies: 1, key: "customer", own: "any", saved: "leader" };
const run = (d: Partial<DbDesign>, reads: number, writes: number, trouble: DbTraffic["trouble"] = "none", seed = 1) => simulateDatabase({ ...BARE, ...d }, { reads, writes, trouble, seed });
const BEST = { shards: 4, copies: 2, key: "spread", own: "leader", saved: "copy" } as const;

describe("database simulation", () => {
  it("settles every request, is deterministic, and the design never changes the traffic", () => {
    const sent = (r: ReturnType<typeof run>) => r.requests.map((q) => [q.sent, q.write, q.customer, q.everyone]);
    const base = run({}, 100, 80, "all");
    for (const d of [{}, { index: false }, { shards: 3, copies: 3, key: "order" }, BEST] as Partial<DbDesign>[]) {
      const r = run(d, 100, 80, "all");
      expect(r.answered + r.late).toBe(r.requests.length);
      expect(r.requests.some((q) => q.fate === "open")).toBe(false);
      expect(run(d, 100, 80, "all")).toEqual(r);
      expect(sent(r)).toEqual(sent(base));
    }
  });
  it("makes every copy repeat every write", () => {
    const r = run({ copies: 3 }, 30, 10);
    const writes = r.requests.filter((q) => q.write).length;
    const [a, b, c] = r.machines;
    expect(a!.writing).toBeCloseTo(writes * (DB.write + DB.index), 1);
    expect(b!.repeating).toBeCloseTo(a!.writing, 0);
    expect(c!.repeating).toBeCloseTo(a!.writing, 0);
    expect(r.moves.filter((m) => m.kind === "change")).toHaveLength(2 * writes);
  });
  it("never answers sooner than the work takes, and a scan gets shorter with fewer rows per shard", () => {
    const r = run({ shards: 4, index: false }, 10, 5);
    for (const q of r.requests) if (q.fate === "ok") expect(q.end! - q.sent).toBeGreaterThanOrEqual((q.write ? DB.write : DB.scan / 4) - 1e-9);
  });
  it("shows no old data with one machine, and loses nothing without a crash", () => {
    expect(run({}, 60, 20).stale).toBe(0);
    for (const copies of [1, 2, 4]) expect(run({ copies }, 60, 20).lost).toBe(0);
  });
  it("matches the load on paper", () => {
    const r = run({ shards: 4, copies: 2 }, 100, 80);
    const measured = r.machines.reduce((s, m) => s + m.reading + m.writing + m.repeating, 0) / 8 / DB.duration;
    expect(measured).toBeCloseTo(dbMachineLoad({ reads: 100, writes: 80, shards: 4, copies: 2, readTime: DB.read, writeTime: DB.write + DB.index, askAll: dbAskAll("customer", false) }), 1);
  });
});

describe("what the lesson says", () => {
  it("1: an index", () => {
    const [scan, index] = [run({ index: false }, 30, 10), run({}, 30, 10)];
    expect([scan.late, scan.requests.length, index.late]).toEqual([413, 483, 0]);
    expect(index.p99).toBeCloseTo(0.058, 3);
  });
  it("2: copies help reads, not writes", () => {
    expect([1, 2].map((copies) => run({ copies }, 160, 10).late)).toEqual([1240, 0]);
    expect([1, 2, 4].map((copies) => run({ copies }, 40, 80).late)).toEqual([1017, 780, 490]);
    expect(run({}, 40, 80).requests).toHaveLength(1414);
  });
  it("3: copies are late", () => {
    const three = { copies: 3 };
    const any = run(three, 60, 20);
    expect([any.stale, any.ownReads, run({ ...three, own: "leader" }, 60, 20).stale]).toEqual([62, 239, 0]);
    expect(run({}, 60, 20, "crash").late).toBe(206);
    const [fast, safe] = [run({ ...three, own: "leader" }, 60, 20, "crash"), run({ ...three, own: "leader", saved: "copy" }, 60, 20, "crash")];
    expect([fast.late, fast.lost, safe.late, safe.lost]).toEqual([0, 7, 0, 0]);
  });
  it("4: the shard key", () => {
    const late = (d: Partial<DbDesign>) => run(d, 100, 80).late;
    expect([late({}), late({ shards: 4 }), late({ shards: 4, key: "order" }), late({ shards: 4, key: "date" })]).toEqual([1826, 0, 1155, 1826]);
  });
  it("5: one big customer", () => {
    const [hot, spread] = [run({ shards: 4 }, 100, 80, "big"), run({ shards: 4, key: "spread" }, 100, 80, "big")];
    expect([hot.late, spread.late]).toEqual([357, 0]);
    expect(hot.topShard).toBeCloseTo(0.48, 2);
    expect(spread.topShard).toBeCloseTo(0.28, 2);
  });
  it("the challenge can be met with 6 or 8 machines, and every part of the design matters", () => {
    for (const shards of [3, 4]) {
      const r = run({ ...BEST, shards }, 100, 80, "all");
      expect([r.late, r.stale, r.lost]).toEqual([0, 0, 0]);
    }
    expect(run({ ...BEST, saved: "leader" }, 100, 80, "all").lost).toBeGreaterThan(0);
    for (const d of [{ index: false }, { key: "customer" }, { key: "order" }, { key: "date" }, { copies: 1 }, { shards: 1, copies: 4 }, { shards: 2, copies: 4 }] as Partial<DbDesign>[]) expect(run({ ...BEST, ...d }, 100, 80, "all").late).toBeGreaterThan(0);
    const opening = run({ index: false, copies: 2 }, 100, 80, "all");
    expect(Math.min(opening.late, opening.stale, opening.lost)).toBeGreaterThan(0);
  });
});

describe("shared with the practice code", () => {
  const keys = Array.from({ length: raw.keys }, (_, i) => `customer-${i}`);
  it.each(raw.moves)("from $from to $to shards", (c) => {
    const [a, b] = [dbRing(c.from), dbRing(c.to)];
    expect(keys.filter((k) => dbModuloShard(k, c.from) !== dbModuloShard(k, c.to))).toHaveLength(c.remainder);
    const moved = keys.filter((k) => a(k) !== b(k));
    expect(moved).toHaveLength(c.ring);
    expect(moved.every((k) => b(k) === c.to - 1)).toBe(true);
  });
  it.each(raw.loads)("$name", (c) => {
    const o = { reads: c.reads, writes: c.writes, shards: c.shards, readTime: c.read_time, writeTime: c.write_time, askAll: c.ask_all };
    expect(dbMachineLoad({ ...o, copies: c.copies })).toBeCloseTo(c.load, 9);
    expect(dbCopiesNeeded({ ...o, target: 0.7 })).toBe(c.needed ?? Infinity);
  });
});
