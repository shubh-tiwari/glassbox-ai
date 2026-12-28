import { describe, expect, it } from "vitest";
import raw from "../../../practice/28-message-queues/expected.json";
import { drainSeconds, meanOrderWork, ORDER_QUEUE, simulateOrderQueue, type OrderQueueDesign, type QueueFault } from "../src/index.js";

const BARE: OrderQueueDesign = { queue: true, workers: 8, confirm: "before", hide: 10, extend: false, key: false, tries: 0, pauses: false };
const AFTER = { confirm: "after", key: true } as const;
const run = (d: Partial<OrderQueueDesign>, fault: QueueFault = "none", seed = 1) => simulateOrderQueue({ ...BARE, ...d }, { perSecond: 6, fault, seed });

describe("order queue simulation", () => {
  it("accounts for every order, and is deterministic", () => {
    for (const d of [{}, { queue: false }, { ...AFTER, tries: 5 }, { ...AFTER, tries: 3, pauses: true, hide: 2 }]) {
      const r = run(d, "all");
      expect(r.done + r.refused + r.lost + r.aside + r.open).toBe(r.good);
      expect(run(d, "all")).toEqual(r);
    }
  });
  it("never gives one worker two orders at a time, and nobody works while down", () => {
    const r = run({ ...AFTER, hide: 2 }, "crash");
    for (let w = 0; w < 8; w++) {
      const own = r.runs.filter((x) => x.worker === w);
      own.forEach((x, i) => i && expect(x.start).toBeGreaterThanOrEqual(own[i - 1]!.end));
    }
    expect(r.runs.some((x) => x.start >= 24 && x.start < 24 + ORDER_QUEUE.restart - 0.01)).toBe(false);
  });
  it("charges at most once per order with a key, and at least once when done", () => {
    const r = run({ ...AFTER, hide: 2 }, "all");
    expect(Math.max(...r.orders.map((o) => o.charges))).toBe(1);
    expect(r.orders.filter((o) => o.fate === "done").every((o) => o.charges === 1)).toBe(true);
    expect(r.runs.filter((x) => x.charged !== null)).toHaveLength(r.samples.at(-1)!.charges);
  });
  it("hands out the oldest order first when all goes well", () => {
    const starts = run({}, "burst").runs.map((x) => x.order);
    expect(starts).toEqual([...starts].sort((a, b) => a - b));
  });
});

describe("what the lesson says", () => {
  it("1: a queue turns a burst into waiting", () => {
    const direct = run({ queue: false }, "burst");
    expect([direct.refused, direct.good]).toEqual([110, 493]);
    expect(run({}, "burst").done).toBe(493);
    expect(run({}, "burst").p99).toBeCloseTo(15, 0);
    expect(run({ workers: 5 }, "burst").p99).toBeCloseTo(27.5, 1);
  });
  it("2: confirm before loses, after repeats, a key makes that harmless", () => {
    const [before, after, key] = [run({}, "crash"), run({ confirm: "after" }, "crash"), run(AFTER, "crash")];
    expect([before.lost, before.chargedTwice]).toEqual([6, 0]);
    expect([after.lost, after.chargedTwice]).toEqual([0, 5]);
    expect([key.lost, key.chargedTwice, key.done]).toEqual([0, 0, key.good]);
  });
  it("3: too short repeats work, too long delays it", () => {
    const [short, long, extend] = [run({ ...AFTER, hide: 2 }, "crash"), run({ ...AFTER, hide: 30 }, "crash"), run({ ...AFTER, hide: 2, extend: true }, "crash")];
    expect(short.runs.length - short.good).toBeGreaterThan(40);
    expect(extend.runs.length - extend.good).toBe(6);
    expect(long.p99).toBeGreaterThan(30);
    expect(extend.p99).toBeLessThan(11);
  });
  it("4: broken orders block the line until they are set aside", () => {
    expect(run(AFTER, "broken").p99).toBeGreaterThan(30);
    const limited = run({ ...AFTER, tries: 5 }, "broken");
    expect(limited.p99).toBeLessThan(10);
    expect([limited.brokenAside, limited.aside]).toEqual([6, 0]);
  });
  it("5: quick tries give up on good orders, pauses outlast the trouble", () => {
    expect(run({ ...AFTER, tries: 5 }, "down").aside).toBeGreaterThan(30);
    expect(run({ ...AFTER, tries: 5, pauses: true }, "down").done).toBe(run({}, "down").good);
  });
  it("the challenge can be met with 8 workers", () => {
    const r = run({ ...AFTER, hide: 2, extend: true, tries: 5, pauses: true }, "all");
    expect([r.done, r.chargedTwice, r.brokenAside]).toEqual([r.good, 0, 6]);
    expect(r.p99).toBeLessThanOrEqual(23);
    for (const hide of [2, 10, 30]) expect(run({ ...AFTER, hide, tries: 5, pauses: true }, "all").p99).toBeGreaterThan(23);
    expect(run({}, "all").done).toBeLessThan(run({}, "all").good);
  });
});

describe("on paper", () => {
  it("mean work", () => expect(meanOrderWork()).toBeCloseTo(0.775, 9));
  it.each(raw.drains)("$name", (c) => expect(drainSeconds(c.per_second, c.burst_per_second, c.burst_seconds, c.workers, c.work)).toBeCloseTo(c.seconds ?? Infinity, 9));
});
