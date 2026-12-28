import { describe, expect, it } from "vitest";
import expected from "../../../practice/24-caching/expected.json";
import { CACHING, CELL, DATABASE_CAPACITY, hitRateNeeded, popularShare, simulateCache, type CacheDesign, type CacheTraffic } from "../src/index.js";

const BARE: CacheDesign = { size: 300, evict: "lru", ttl: null, deleteOnWrite: false, refresh: "all" };
const run = (design: Partial<CacheDesign> = {}, traffic: Partial<CacheTraffic> = {}) => simulateCache({ ...BARE, ...design }, { perSecond: 800, trouble: "none", seed: 1, ...traffic });
const SEEDS = [1, 2, 3];

describe("caching simulation", () => {
  it("answers or fails every read once, and is deterministic", () => {
    const r = run({ evict: "fading", ttl: 10, refresh: "old", deleteOnWrite: true }, { trouble: "all" });
    const last = r.samples.at(-1)!;
    expect(last.good + last.failed).toBe(r.reads);
    expect(last.good).toBe(r.good);
    expect(r.queries).toBe(last.queries);
    expect(run({ evict: "fading", ttl: 10, refresh: "old", deleteOnWrite: true }, { trouble: "all" })).toEqual(r);
  });

  it("gives every design the same reads, at the asked rate", () => {
    const [a, b] = [run(), run({ size: 100, evict: "random" })];
    expect(a.start).toEqual(b.start);
    expect(Math.abs(a.reads / CACHING.duration / 800 - 1)).toBeLessThan(0.02);
  });

  it("never does more than the database can, and never holds more than fits", () => {
    const r = run({ ttl: 2 });
    for (const s of r.samples) {
      expect(s.working).toBeLessThanOrEqual(CACHING.connections);
      expect(s.cells.length).toBe(300);
    }
    const done = r.samples.at(-1)!;
    expect(done.queries - done.waiting).toBeLessThanOrEqual(DATABASE_CAPACITY * (done.time + CACHING.query) + 1);
  });

  it("without a cache almost nobody gets an answer, and more room catches more, but less and less", () => {
    expect(run({ size: 0 }).goodShare).toBeLessThan(0.02);
    const hits = [200, 400, 600, 800].map((size) => run({ size, refresh: "one" }).hitShare);
    const gains = hits.slice(1).map((h, i) => h - hits[i]!);
    expect(gains[0]!).toBeGreaterThan(gains[1]!);
    expect(gains[1]!).toBeGreaterThan(gains[2]!);
    expect(gains[2]!).toBeGreaterThan(0);
    hits.forEach((h, i) => expect(h).toBeLessThan(popularShare(200 * (i + 1), CACHING.items)));
  });

  it.each(SEEDS)("a scan flushes LRU but not a cache that counts uses (seed %i)", (seed) => {
    const lru = run({}, { trouble: "scan", seed });
    const lfu = run({ evict: "lfu" }, { trouble: "scan", seed });
    expect(lru.goodShare).toBeLessThan(0.75);
    expect(lfu.goodShare).toBeGreaterThan(0.999);
    const once = (r: typeof lru) => r.samples.find((s) => s.time === 18)!.cells.reduce((n, c) => n + (c === CELL.once ? 1 : 0), 0);
    expect(once(lru)).toBeGreaterThan(60);
    expect(once(lfu)).toBeLessThan(20);
  });

  it.each(SEEDS)("new favourites defeat counts that never fade (seed %i)", (seed) => {
    const good = (evict: CacheDesign["evict"]) => run({ evict }, { trouble: "shift", seed }).goodShare;
    expect(good("lfu")).toBeLessThan(0.75);
    expect(good("lru")).toBeGreaterThan(0.999);
    expect(good("fading")).toBeGreaterThan(0.999);
  });

  it("shorter lifetimes give fresher answers for more queries, and deleting on a write beats both", () => {
    const [forever, long, short, deleted] = [run(), run({ ttl: 20 }), run({ ttl: 5 }), run({ deleteOnWrite: true })];
    expect(forever.outdatedShare).toBeGreaterThan(long.outdatedShare);
    expect(long.outdatedShare).toBeGreaterThan(short.outdatedShare);
    expect(short.queries).toBeGreaterThan(long.queries);
    expect(deleted.outdatedShare).toBeLessThan(0.0005);
    expect(deleted.queries).toBeLessThan(short.queries);
  });

  it.each(SEEDS)("a stampede takes the database down unless one reader fetches for all (seed %i)", (seed) => {
    const [all, one, old] = (["all", "one", "old"] as const).map((refresh) => run({ ttl: 2, refresh }, { seed }));
    expect(all!.goodShare).toBeLessThan(0.55);
    expect(all!.worstPile).toBeGreaterThan(500);
    for (const r of [one!, old!]) {
      expect(r.goodShare).toBeGreaterThan(0.999);
      expect(r.worstPile).toBe(1);
    }
    expect(old!.hitShare).toBeGreaterThan(one!.hitShare + 0.03);
  });

  it.each(SEEDS)("a restart with an empty cache is an outage only if everyone fetches (seed %i)", (seed) => {
    const busy = { perSecond: 1100, seed };
    expect(run({ evict: "fading" }, busy).goodShare).toBeGreaterThan(0.999);
    expect(run({ evict: "fading" }, { ...busy, trouble: "restart" }).goodShare).toBeLessThan(0.95);
    expect(run({ evict: "fading", refresh: "one" }, { ...busy, trouble: "restart" }).goodShare).toBeGreaterThan(0.999);
  });

  it("the design challenge has an answer, and the opening design is not it", () => {
    const passes = (d: Partial<CacheDesign>) => {
      const r = run(d, { trouble: "all" });
      return r.goodShare >= 0.999 && r.outdatedShare <= 0.01 && r.p99 <= 0.3;
    };
    expect(passes({})).toBe(false);
    expect(passes({ evict: "fading", deleteOnWrite: true, refresh: "one" })).toBe(true);
    // Every part is needed.
    expect(passes({ evict: "lru", deleteOnWrite: true, refresh: "one" })).toBe(false);
    expect(passes({ evict: "fading", deleteOnWrite: false, refresh: "one" })).toBe(false);
    expect(passes({ evict: "fading", deleteOnWrite: true, refresh: "all" })).toBe(false);
    // A lifetime can be added as a safety net, but not a short one.
    expect(passes({ evict: "fading", deleteOnWrite: true, refresh: "one", ttl: 20 })).toBe(true);
    expect(passes({ evict: "fading", deleteOnWrite: true, refresh: "one", ttl: 5 })).toBe(false);
  });
});

describe("practice/24-caching/expected.json matches inference-core", () => {
  it.each(expected.shares)("$top of $items", (c) => expect(popularShare(c.top, c.items)).toBeCloseTo(c.share, 4));
  it.each(expected.hit_rates)("$name", (c) => expect(hitRateNeeded(c.per_second, c.database, c.target)).toBeCloseTo(c.hit_rate, 9));
});
