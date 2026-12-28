import { describe, expect, it } from "vitest";
import raw from "../../../practice/29-optimizers/expected.json";
import { arrival, RACE, RATE_STOPS, rateAt, runFate, runOptimizer, settledAt, SLOPES, tryEverywhere, type OptimizerDesign, type OptimizerId, type RateSchedule, type SlopeId } from "../src/index.js";

const OPEN: OptimizerDesign = { optimizer: "sgd", rate: 0.1, schedule: "constant", noise: 0, scale: 1 };
const race = (slope: SlopeId, patch: Partial<OptimizerDesign> = {}) => {
  const run = runOptimizer(SLOPES[slope], { ...OPEN, ...patch });
  return { run, steps: arrival(SLOPES[slope], run), left: settledAt(SLOPES[slope], run), fate: runFate(SLOPES[slope], run) };
};

describe("practice/29-optimizers/expected.json matches inference-core", () => {
  it.each(raw.paths)("$optimizer at $rate", ({ optimizer, rate, path }) => {
    const { points } = race("ravine", { optimizer: optimizer as OptimizerId, rate }).run;
    path.forEach((p, i) => p.forEach((v, k) => expect(points[i]![k]).toBeCloseTo(v, 6)));
  });
  it.each(raw.rates)("the rate at step $step of $steps", (c) => expect(rateAt("warmupCosine", c.step, c.steps, c.warmup)).toBeCloseTo(c.rate, 9));
});

describe("the landscapes", () => {
  it.each(Object.entries(SLOPES))("%s: the gradient is the slope, and the goal is lowest", (_, { height, gradient, goal, start, view }) => {
    for (const [x, y] of [start, [0.7, -0.4], [-1.3, 1.1]] as const) {
      const e = 1e-5;
      expect(gradient(x, y)[0]).toBeCloseTo((height(x + e, y) - height(x - e, y)) / (2 * e), 4);
      expect(gradient(x, y)[1]).toBeCloseTo((height(x, y + e) - height(x, y - e)) / (2 * e), 4);
    }
    for (let x = view[0]; x <= view[1]; x += 0.25) for (let y = view[2]; y <= view[3]; y += 0.2) expect(height(x, y)).toBeGreaterThanOrEqual(height(...goal) - 1e-12);
  });
});

describe("what the lesson says", () => {
  it("SGD has a sharp limit in the ravine", () => {
    expect(race("ravine", { rate: 0.015 }).fate).toBe("slow"); // arrives in the very last steps, which is not bouncing
    expect(race("ravine", { rate: 0.02 }).steps).toBe(148);
    expect(race("ravine").steps).toBe(30);
    expect(race("ravine", { rate: 0.15 }).fate).toBe("blewUp");
    expect(race("ravine", { rate: 0.99 * (2 / 18) }).fate).not.toBe("blewUp");
  });
  it("momentum is faster at a small rate", () => {
    expect(race("ravine", { rate: 0.01 }).fate).toBe("slow");
    expect(race("ravine", { rate: 0.01, optimizer: "momentum" }).steps).toBe(44);
    expect(race("saddle", { rate: 0.01, optimizer: "momentum" }).steps).toBe(80);
    expect(race("saddle", { rate: 0.01 }).left).toBeCloseTo(0.17, 2);
  });
  it("Adam does not notice the size of the loss", () => {
    for (const optimizer of ["sgd", "momentum"] as const) expect(race("ravine", { optimizer, scale: 10 }).fate).toBe("blewUp");
    const paths = [0.1, 1, 10].map((scale) => race("ravine", { optimizer: "adam", scale }));
    for (const p of paths) {
      expect(p.steps).toBe(40);
      p.run.points.forEach(([x, y], i) => [x - paths[1]!.run.points[i]![0], y - paths[1]!.run.points[i]![1]].forEach((d) => expect(d).toBeCloseTo(0, 5)));
    }
  });
  it("cosine decay settles the noise", () => {
    expect(race("bowl", { rate: 0.3, noise: 1 }).left).toBeCloseTo(0.027, 3);
    expect(race("bowl", { rate: 0.3, noise: 1, schedule: "cosine" }).left).toBeCloseTo(0.006, 3);
  });
  it("warm-up saves a rate that is too high at the start", () => {
    const { run } = race("curved");
    expect([run.blewUp, run.steps.length]).toEqual([true, 6]);
    for (const schedule of ["warmup", "warmupCosine"] as const) expect(race("curved", { schedule }).steps).toBe(34);
  });
});

describe("the challenge", () => {
  // Every design on the page, one optimizer at a time: the whole search is slow for a single test.
  it.each([
    ["sgd", []],
    ["momentum", []],
    ["rmsprop", ["cosine", "warmupCosine"]],
    ["adam", ["cosine", "warmupCosine"]],
  ] as [OptimizerId, RateSchedule[]][])("%s passes only with these schedules: %j", (optimizer, expected) => {
    const passed = (["constant", "warmup", "cosine", "warmupCosine"] as RateSchedule[]).map((schedule) => ({
      schedule,
      rates: RATE_STOPS.filter((rate) => tryEverywhere({ optimizer, schedule, rate }).every((r) => !r.blewUp && r.settled <= 0.01)),
    }));
    expect(passed.filter((p) => p.rates.length > 0).map((p) => p.schedule)).toEqual(expected);
    if (optimizer === "adam") expect(passed[2]!.rates).toContain(0.2);
  });
  it("tuned SGD is fine as long as nobody changes the loss", () => {
    const sgd = tryEverywhere({ optimizer: "sgd", schedule: "cosine", rate: 0.05 });
    expect(sgd.filter((r) => r.scale === 1).every((r) => r.settled <= 0.01)).toBe(true);
    expect(sgd.some((r) => r.blewUp)).toBe(true);
  });
  it("is repeatable", () => expect(race("bowl", { noise: 2 }).run).toEqual(race("bowl", { noise: 2 }).run));
  it("runs all steps unless it blows up", () => expect(race("bowl").run.steps).toHaveLength(RACE.steps));
});
