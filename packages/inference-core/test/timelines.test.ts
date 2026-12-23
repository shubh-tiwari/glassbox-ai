import { describe, expect, it } from "vitest";
import { STACK, simulateHarness, simulateStack, stackTraffic } from "../src/index.js";

/** The pages play these timelines, so they must agree with the totals shown at the end. */
describe("serving stack, sampled every second", () => {
  const design = { largeGpus: 3, smallGpus: 1, routing: true, prefixCache: true, chunked: true, queueCap: true };
  const traffic = { perSecond: 40, spike: true, seed: 1 };
  const run = simulateStack(design, traffic);

  it("has one batch size for every GPU, within the limit", () => {
    for (const s of run.queue) {
      expect(s.running).toHaveLength(4);
      expect(Math.max(...s.running)).toBeLessThanOrEqual(STACK.maxBatch);
    }
  });

  it("ends with the same number turned away", () => {
    expect(run.rejected).toBeGreaterThan(0);
    expect(run.queue.at(-1)!.rejected).toBe(run.rejected);
    expect(run.turnedAway.size).toBe(run.rejected);
    const arrivals = stackTraffic(traffic);
    for (const s of run.queue) expect([...run.turnedAway].filter((i) => arrivals[i]!.arrival <= s.t)).toHaveLength(s.rejected);
    run.queue.slice(1).forEach((s, i) => expect(s.rejected).toBeGreaterThanOrEqual(run.queue[i]!.rejected));
  });

  it("never holds more requests than have arrived", () => {
    const arrivals = stackTraffic(traffic);
    for (const s of run.queue) {
      const arrived = arrivals.filter((r) => r.arrival <= s.t).length;
      expect(s.large + s.small + s.running.reduce((a, b) => a + b, 0) + s.rejected).toBeLessThanOrEqual(arrived);
    }
  });
});

describe("agent harness, by arrival", () => {
  const run = simulateHarness({ retries: 0, timeout: false, turnLimit: null, repeatCheck: false, compaction: false, checkpoints: false, sandbox: false, approval: "none" }, { tasks: 400, tasksPerHour: 150, workers: 8, turns: 15, toolFailRate: 0.05, seed: 1 });
  const starts = run.runs.map((_, i) => run.arrivals[i]! + run.waits[i]!);

  it("tasks arrive in order", () => {
    run.arrivals.slice(1).forEach((t, i) => expect(t).toBeGreaterThanOrEqual(run.arrivals[i]!));
  });

  it("never runs more tasks at once than there are workers", () => {
    for (const t of starts) expect(starts.filter((s, i) => s <= t && t < s + run.runs[i]!.workerSeconds - 1e-6).length).toBeLessThanOrEqual(8);
  });
});
