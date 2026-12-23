import { describe, expect, it } from "vitest";
import { HARNESS, queueWaits, runAgentTask, simulateHarness, type HarnessDesign, type HarnessLoad } from "../src/index.js";

const OFF: HarnessDesign = { retries: 0, timeout: false, turnLimit: null, repeatCheck: false, compaction: false, checkpoints: false, sandbox: false, approval: "none" };
const FULL: HarnessDesign = { retries: 3, timeout: true, turnLimit: 50, repeatCheck: true, compaction: true, checkpoints: true, sandbox: true, approval: "risky" };
const LOAD: HarnessLoad = { tasks: 400, tasksPerHour: 150, workers: 8, turns: 15, toolFailRate: 0.05, seed: 1 };

describe("agent harness simulation", () => {
  it("is deterministic and accounts for every task", () => {
    const a = simulateHarness(OFF, LOAD);
    expect(simulateHarness(OFF, LOAD)).toEqual(a);
    expect(Object.values(a.outcomes).reduce((x, y) => x + y, 0)).toBe(400);
  });

  it("without retries, runs survive tool errors at the rate the formula gives", () => {
    const load = { ...LOAD, tasks: 6000, turns: 10, toolFailRate: 0.1 };
    const { runs } = simulateHarness(OFF, load);
    // Of the first tool call of each run that got that far, the share that returned an error.
    const first = runs.filter((r) => r.turns === 1 && r.outcome === "tool").length / runs.length;
    expect(first).toBeGreaterThan(0.085);
    expect(first).toBeLessThan(0.115);
  });

  it("spans are contiguous, and no run outlives the kill time", () => {
    for (const design of [OFF, FULL, { ...FULL, turnLimit: null, repeatCheck: false }]) {
      for (const run of simulateHarness(design, LOAD).runs) {
        run.spans.forEach((s, i) => expect(s.start).toBe(i === 0 ? 0 : run.spans[i - 1]!.end));
        expect(run.spans.at(-1)!.end).toBeCloseTo(run.seconds, 9);
        expect(run.seconds).toBeLessThanOrEqual(HARNESS.killTime);
        expect(run.workerSeconds).toBeLessThanOrEqual(run.seconds);
        expect(run.workerSeconds).toBeGreaterThanOrEqual(0);
        expect(run.peakContext).toBeLessThanOrEqual(HARNESS.window);
      }
    }
  });

  it("each safeguard removes the failure it is for", () => {
    const base = simulateHarness(OFF, LOAD);
    expect(simulateHarness({ ...OFF, retries: 3 }, LOAD).outcomes.tool).toBeLessThan(base.outcomes.tool / 20);
    expect(simulateHarness({ ...OFF, retries: 3, timeout: true }, LOAD).outcomes.killed).toBe(0);
    expect(simulateHarness({ ...FULL, repeatCheck: false }, LOAD).outcomes.limit).toBeGreaterThan(20);
    expect(simulateHarness(FULL, LOAD).outcomes.limit).toBe(0);
    const open = simulateHarness({ ...FULL, sandbox: false, approval: "none" }, LOAD).outcomes.harm;
    expect(simulateHarness({ ...FULL, approval: "none" }, LOAD).outcomes.harm).toBeLessThan(open / 2);
    expect(simulateHarness({ ...FULL, sandbox: false }, LOAD).outcomes.harm).toBeLessThan(open / 2);
  });

  it("waiting for a person holds a worker only when state is not saved", () => {
    const held = simulateHarness({ ...FULL, checkpoints: false }, LOAD);
    const freed = simulateHarness(FULL, LOAD);
    expect(held.load).toBeGreaterThan(freed.load * 1.3);
    expect(held.runs.every((r) => r.workerSeconds === r.seconds)).toBe(true);
  });

  it("a run that starts over after a crash pays for the repeated turns", () => {
    const seed = Array.from({ length: 5000 }, (_, i) => i).find((i) => {
      const r = runAgentTask({ ...FULL, checkpoints: false }, LOAD, i);
      return r.crashes === 1 && r.outcome === "done" && r.turns > r.needed + 5;
    })!;
    expect(seed).toBeDefined();
    expect(runAgentTask(FULL, LOAD, seed).turns).toBeLessThan(runAgentTask({ ...FULL, checkpoints: false }, LOAD, seed).turns);
  });

  it("queue: first come, first served, first free worker", () => {
    expect(queueWaits([0, 1, 2, 20], [10, 10, 10, 10], 1)).toEqual([0, 9, 18, 10]);
    expect(queueWaits([0, 1, 2, 20], [10, 10, 10, 10], 2)).toEqual([0, 0, 8, 0]);
  });
});
