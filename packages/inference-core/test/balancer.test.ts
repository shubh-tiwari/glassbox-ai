import { describe, expect, it } from "vitest";
import sizingRaw from "../../../practice/20-load-balancer/expected.json";
import { BALANCER, meanWork, serversNeeded, simulateBalancer, type BalanceFault, type BalancerDesign } from "../src/index.js";

const BARE: BalancerDesign = { policy: "roundRobin", servers: 8, reportEvery: 0, healthChecks: false, retries: 0, retryBudget: false };
const run = (design: Partial<BalancerDesign>, fault: BalanceFault = "none", seed = 1) => simulateBalancer({ ...BARE, ...design }, { perSecond: 240, fault, victim: 2, seed });

describe("load balancer simulation", () => {
  it("settles every request once, and is deterministic", () => {
    for (const fault of ["none", "all"] as const) {
      const r = run({ policy: "two", healthChecks: true, retries: 2 }, fault);
      const last = r.samples.at(-1)!;
      expect(last.good + last.failed).toBe(r.requests);
      expect(last.loads.every((load) => load === 0)).toBe(true);
      expect(r.sent.reduce((a, b) => a + b, 0)).toBe(r.attempts.length);
      expect(run({ policy: "two", healthChecks: true, retries: 2 }, fault)).toEqual(r);
    }
  });

  it("gives every design the same traffic, at the asked rate", () => {
    expect(run({ policy: "random" }).requests).toBe(run({ policy: "least" }).requests);
    expect(run({}).requests / BALANCER.duration).toBeGreaterThan(232);
    expect(run({}).requests / BALANCER.duration).toBeLessThan(248);
    expect(meanWork()).toBeCloseTo(0.1, 12);
    expect(run({}).capacity).toBeCloseTo(320, 9);
  });

  it("no attempt outlives its timeout, and a retry avoids the server that failed", () => {
    const r = run({ policy: "least", retries: 1 }, "crash");
    expect(r.attempts.every((a) => a.end - a.start <= BALANCER.timeout + 1e-9)).toBe(true);
    const first = new Map(r.attempts.filter((a) => !a.retry).map((a) => [a.request, a.server]));
    const retries = r.attempts.filter((a) => a.retry);
    expect(retries.length).toBeGreaterThan(100);
    expect(retries.every((a) => a.server !== first.get(a.request))).toBe(true);
  });

  it("sends nothing to a server that is out of rotation", () => {
    const r = run({ policy: "roundRobin", healthChecks: true }, "crash");
    // Down from 15 to 35 s: two failed probes take it out by 17 s, two good ones bring it back after 35 s.
    expect(r.attempts.some((a) => a.server === 2 && a.start > 17.1 && a.start < 35)).toBe(false);
    expect(r.attempts.some((a) => a.server === 2 && a.start > 37.1)).toBe(true);
  });

  it.each([1, 2])("teaches what the lesson says, for traffic %i", (seed) => {
    const good = (design: Partial<BalancerDesign>, fault?: BalanceFault) => run(design, fault, seed).goodShare;
    expect(run({ policy: "least" }, "none", seed).p99).toBeLessThan(run({}, "none", seed).p99);
    // One slow server.
    expect(good({}, "slow")).toBeLessThan(0.93);
    expect(good({ policy: "least" }, "slow")).toBeGreaterThan(0.99);
    // A dead server looks idle.
    expect(good({ policy: "least" }, "crash")).toBeLessThan(0.85);
    expect(good({ policy: "least" }, "crash")).toBeLessThan(good({}, "crash"));
    expect(good({ policy: "least", healthChecks: true, retries: 1 }, "crash")).toBeGreaterThan(0.999);
    // Old news sends everyone to the same place.
    expect(good({ policy: "least", reportEvery: 1 })).toBeLessThan(0.75);
    expect(good({ policy: "two", reportEvery: 1 })).toBeGreaterThan(0.95);
    // Retries keep an outage going after its cause has gone.
    expect(good({ policy: "two" }, "spike")).toBeGreaterThan(0.9);
    expect(good({ policy: "two", retries: 3 }, "spike")).toBeLessThan(0.5);
    expect(good({ policy: "two", retries: 3, retryBudget: true }, "spike")).toBeGreaterThan(good({ policy: "two", retries: 3 }, "spike") + 0.2);
  });

  it("a careful design with ten servers survives the bad minute", () => {
    for (const seed of [1, 2, 3]) {
      const r = run({ policy: "two", servers: 10, healthChecks: true, retries: 1, retryBudget: true }, "all", seed);
      expect(r.goodShare).toBeGreaterThan(0.998);
      expect(r.p99).toBeLessThan(0.7);
      expect(r.amplification).toBeLessThan(1.05);
    }
  });
});

describe("practice/20-load-balancer/expected.json matches inference-core", () => {
  it.each(sizingRaw.sizes)("$name", (c) => {
    expect(serversNeeded(c.per_second, c.seconds, c.slots, c.target, c.spare)).toBe(c.servers);
  });
});
