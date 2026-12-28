import { describe, expect, it } from "vitest";
import raw from "../../../practice/38-scaling-laws/expected.json";
import {
  bestLoss,
  bestSize,
  budgetForLoss,
  CHINCHILLA,
  fitLaw,
  judgePlan,
  lawLoss,
  lossOn,
  planPasses,
  readFor,
  runScaling,
  testRuns,
  tokensFor,
  tokensToReach,
  trainDollars,
  worthOf,
  writeDollars,
  type ScalingPlan,
} from "../src/index.js";

const num = (v: number | string) => (v === "inf" ? Infinity : Number(v));
const SIZES = [1, 2, 3, 5, 7, 10, 15, 20, 25, 30, 40, 50, 70, 100, 150, 200, 280].map((b) => b * 1e9);

describe("practice/38-scaling-laws/expected.json matches inference-core", () => {
  it("losses", () => raw.losses.forEach((c) => expect(lawLoss(CHINCHILLA, c.n, c.d)).toBeCloseTo(c.loss, 12)));
  it("best splits", () =>
    raw.splits.forEach((c) => {
      expect(bestSize(CHINCHILLA, c.budget) / c.n).toBeCloseTo(1, 12);
      expect(tokensFor(c.budget, c.n) / c.d).toBeCloseTo(1, 12);
    }));
  it("test runs and their fit", () => {
    const runs = testRuns(24, 1e21, 1);
    runs.forEach((r, i) => expect(r.loss).toBeCloseTo(raw.runs[i]!.loss, 12));
    expect(lawLoss(fitLaw(runs), raw.fitted.plan.size, raw.fitted.plan.tokens)).toBeCloseTo(raw.fitted.predicted, 9);
  });
  it("repeats and reaching a loss", () => {
    raw.worth.forEach((c) => expect(worthOf(c.read, c.text) / c.worth).toBeCloseTo(1, 12));
    raw.reach.forEach((c) => {
      const want = num(c.tokens);
      const got = tokensToReach(c.target, c.n, c.text);
      if (want === Infinity) expect(got).toBe(Infinity);
      else expect(got / want).toBeCloseTo(1, 9);
    });
  });
});

describe("the law", () => {
  it("the best split is the lowest point on its budget line", () => {
    for (const budget of [1e21, 1e24]) {
      const n = bestSize(CHINCHILLA, budget);
      for (const f of [0.9, 1.1]) expect(lossOn(budget, n, Infinity)).toBeLessThan(lossOn(budget, n * f, Infinity));
    }
  });
  it("gives about 20 tokens per parameter", () => {
    const n = bestSize(CHINCHILLA, 5.76e23);
    expect(tokensFor(5.76e23, n) / n).toBeGreaterThan(17);
    expect(tokensFor(5.76e23, n) / n).toBeLessThan(21);
  });
  it("finds the budget for a loss", () => expect(budgetForLoss(CHINCHILLA, bestLoss(CHINCHILLA, 3e23)) / 3e23).toBeCloseTo(1, 6));
  it("turns repeated text into new text and back", () => {
    for (const read of [1e12, 3e12, 4e13]) expect(readFor(worthOf(read, 1e12), 1e12) / read).toBeCloseTo(1, 9);
    expect(worthOf(4e12, 1e12) / 4e12).toBeGreaterThan(0.9);
    expect(readFor(17e12, 1e12)).toBe(Infinity);
  });
  it("recovers the law from runs without noise", () => {
    const runs = testRuns(24, 1e21, 1).map((r) => ({ ...r, loss: lawLoss(CHINCHILLA, r.size, r.tokens) }));
    const law = fitLaw(runs);
    expect(Math.abs(lawLoss(law, 30e9, 5.6e12) - lawLoss(CHINCHILLA, 30e9, 5.6e12))).toBeLessThan(0.002);
  });
  it("adds up the cost of a plan", () => {
    const r = runScaling({ budget: 1e24, size: 30e9, tests: 24, largest: 1e21 }, { text: 2e12, traffic: 1e13 }, 1);
    expect(r.dollars.training).toBeCloseTo(trainDollars(1e24), 6);
    expect(r.dollars.writing).toBeCloseTo(writeDollars(30e9, 1e13), 6);
    expect(r.passes).toBeCloseTo(5.5556e12 / 2e12, 3);
  });
});

describe("what the lesson says", () => {
  const at = (budget: number, size: number, text = Infinity) => Number(lossOn(budget, size, text).toFixed(3));
  it("1: a budget has a best size", () => expect([at(5e23, 280e9), at(5e23, 70e9), at(5e23, 7e9)]).toEqual([2.0, 1.978, 2.033]));
  it("2: more budget grows both", () => {
    expect([at(1e22, 10e9), at(1e24, 100e9)]).toEqual([2.141, 1.96]);
    expect([bestSize(CHINCHILLA, 1e22) / 1e9, bestSize(CHINCHILLA, 1e24) / 1e9].map(Math.round)).toEqual([9, 96]);
    const step = bestSize(CHINCHILLA, 1e25) / bestSize(CHINCHILLA, 1e24);
    expect(step.toFixed(1)).toBe("3.3");
    expect((10 / step).toFixed(1)).toBe("3.1");
  });
  it("3: more test runs miss less", () => {
    const [few, many] = [{ budget: 5e23, size: 70e9, tests: 12, largest: 1e19 }, { budget: 5e23, size: 70e9, tests: 48, largest: 10 ** 20.5 }].map(judgePlan);
    expect([few!.miss.toFixed(3), many!.miss.toFixed(3)]).toEqual(["0.030", "0.015"]);
    expect([planPasses(few!), planPasses(many!)]).toEqual([false, false]); // the lesson does not give the challenge away
  });
  it("4: traffic makes the cheapest size smaller", () => {
    const target = lossOn(5e23, 70e9, 2e12);
    const cheapest = (traffic: number) =>
      SIZES.reduce((best, n) => {
        const cost = (m: number) => trainDollars(6 * m * tokensToReach(target, m, 2e12)) + writeDollars(m, traffic);
        return cost(n) < cost(best) ? n : best;
      });
    expect([cheapest(0), cheapest(1e14)]).toEqual([70e9, 20e9]);
  });
  it("5: text runs out", () => {
    expect([at(1e25, 30e9), at(1e25, 30e9, 1e12), at(1e25, 100e9, 1e12)]).toEqual([1.946, 1.957, 1.925]);
    expect(Math.round(tokensFor(1e25, 30e9) / 1e12)).toBe(56);
    expect(Math.round(tokensFor(1e25, 100e9) / 1e12)).toBe(17);
  });
});

describe("the challenge", () => {
  const good: ScalingPlan = { budget: 1e24, size: 30e9, tests: 48, largest: 10 ** 20 };
  it("the opening fails most goals", () => {
    const v = judgePlan({ budget: 1e23, size: 280e9, tests: 12, largest: 1e19 });
    expect(planPasses(v)).toBe(false);
    expect(v.loss).toBeGreaterThan(1.975);
    expect(v.dollars).toBeGreaterThan(5.5e6);
    expect(v.miss).toBeGreaterThan(0.02);
  });
  it("can be met", () => {
    for (const largest of [10 ** 19.5, 1e20, 10 ** 20.5]) expect(planPasses(judgePlan({ ...good, largest }))).toBe(true);
  });
  it("fails when any one choice is undone", () => {
    const changes: Partial<ScalingPlan>[] = [{ budget: 5e23 }, { budget: 2e24 }, { size: 25e9 }, { size: 40e9 }, { tests: 24 }, { tests: 12 }, { largest: 1e19 }, { largest: 1e21 }];
    for (const change of changes) expect(planPasses(judgePlan({ ...good, ...change })), JSON.stringify(change)).toBe(false);
  });
});
