import { describe, expect, it } from "vitest";
import { STACK, planCapacity, simulateStack, stackTraffic, type StackDesign } from "../src/index.js";

const BARE: StackDesign = { largeGpus: 8, smallGpus: 0, routing: false, prefixCache: false, chunked: false, queueCap: false };
const FULL: StackDesign = { largeGpus: 4, smallGpus: 2, routing: true, prefixCache: true, chunked: true, queueCap: false };
const CALM = { perSecond: 30, spike: false, seed: 1 };

describe("serving stack simulation", () => {
  it("serves or rejects every request, and is deterministic", () => {
    for (const design of [BARE, FULL, { ...FULL, queueCap: true }]) {
      const r = simulateStack(design, { ...CALM, spike: true });
      expect(r.pools.large.served + r.pools.small.served + r.rejected).toBe(r.requests);
      expect(r.firstTokens.every((t) => t > 0)).toBe(true);
      expect(simulateStack(design, { ...CALM, spike: true })).toEqual(r);
    }
  });

  it("traffic arrives at the asked rate, three times as fast in a spike", () => {
    const requests = stackTraffic({ perSecond: 50, spike: true, seed: 3 });
    const inside = requests.filter((r) => r.arrival >= STACK.spikeStart && r.arrival < STACK.spikeEnd).length;
    expect(inside / 20).toBeGreaterThan(140);
    expect(inside / 20).toBeLessThan(160);
    expect((requests.length - inside) / 100).toBeGreaterThan(46);
    expect((requests.length - inside) / 100).toBeLessThan(54);
  });

  it("the paper estimate predicts where the queue starts to grow", () => {
    for (const prefixCache of [false, true]) {
      const need = planCapacity("large", 30, prefixCache).gpus;
      const wait = (largeGpus: number) => simulateStack({ ...BARE, prefixCache, largeGpus }, CALM).p95First;
      expect(wait(Math.floor(need * 0.8))).toBeGreaterThan(10);
      expect(wait(Math.ceil(need * 1.2))).toBeLessThan(1);
    }
  });

  it("each part does its job", () => {
    const ten = { ...BARE, largeGpus: 10 };
    expect(simulateStack({ ...ten, prefixCache: true }, CALM).p95First).toBeLessThan(simulateStack(ten, CALM).p95First / 20);
    expect(simulateStack({ ...ten, prefixCache: true }, CALM).frozen).toBeGreaterThan(0.4);
    expect(simulateStack({ ...ten, prefixCache: true, chunked: true }, CALM).frozen).toBe(0);
    const capped = simulateStack({ ...FULL, queueCap: true }, { ...CALM, spike: true });
    expect(capped.p95First).toBeLessThan(simulateStack(FULL, { ...CALM, spike: true }).p95First / 5);
    expect(capped.rejected).toBeGreaterThan(0);
  });

  it("routing without a small pool changes nothing", () => {
    expect(simulateStack({ ...BARE, routing: true }, CALM)).toEqual(simulateStack(BARE, CALM));
  });
});
