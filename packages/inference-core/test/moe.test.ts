import { describe, expect, it } from "vitest";
import raw from "../../../practice/25-mixture-of-experts/expected.json";
import { admit, expertRoom, MOE, moeLoad, moeTestTokens, softmax, topExperts, trainMoe, trainPlain, type MoeDesign } from "../src/index.js";

const OPEN: MoeDesign = { experts: 8, active: 1, room: Infinity, balance: "none" };
const end = (patch: Partial<MoeDesign>, seed = 2) => {
  const shot = trainMoe({ ...OPEN, ...patch }, seed).at(-1)!;
  return { shot, error: shot.error, ...moeLoad(shot, patch.experts ?? 8) };
};

describe("practice/25-mixture-of-experts/expected.json matches inference-core", () => {
  it.each(raw.routes)("$active per token", (c) => {
    raw.scores.forEach((row, t) => {
      const chosen = topExperts(row, c.active);
      expect(chosen).toEqual(c.chosen[t]);
      softmax(chosen.map((e) => row[e]!)).forEach((w, k) => expect(w).toBeCloseTo(c.weights[t]![k]!, 9));
    });
  });
  it.each(raw.rooms)("$tokens tokens, $factor times", (c) => expect(expertRoom(c.tokens, c.active, c.experts, c.factor)).toBe(c.room));
  it("admits in order", () => expect(admit(raw.admit.chosen, raw.admit.experts, raw.admit.room)).toEqual(raw.admit.kept));
});

describe("training", () => {
  it("is repeatable, and answers are the weighted sum of what the experts say", () => {
    const { shot } = end({ active: 2, room: 1, balance: "nudge" });
    expect(end({ active: 2, room: 1, balance: "nudge" }).shot).toEqual(shot);
    shot.answers.forEach((a, i) => expect(a).toBeCloseTo(shot.said[i]!.reduce((s, v, k) => s + v * shot.weight[i]![k]!, 0), 12));
    expect(shot.answers).toHaveLength(MOE.test);
    expect(moeTestTokens()).toEqual(moeTestTokens());
  });
  it("never puts more tokens at an expert than fit", () => {
    const { taken, sent } = end({ room: 1.25 });
    expect(Math.max(...taken)).toBe(expertRoom(MOE.test, 1, 8, 1.25));
    expect(sent.reduce((a, b) => a + b)).toBe(MOE.test);
  });
});

describe("what the lesson says", () => {
  it("two of eight experts beat one network doing the same work", () => {
    expect(end({ active: 2, balance: "nudge" }).error).toBeCloseTo(0.028, 3);
    expect(end({ active: 2, balance: "nudge", experts: 4 }).error).toBeCloseTo(0.08, 2);
    expect(trainPlain(2 * MOE.units, 2).at(-1)!.error).toBeCloseTo(0.167, 3);
  });
  it("a router left alone collapses", () => {
    const one = end({});
    expect(one.sent.filter((n) => n === 0)).toHaveLength(5);
    expect(one.busiest).toBe(5.75);
    expect(end({ active: 2 }).sent.filter((n) => n === 0)).toHaveLength(3);
  });
  it("and then most tokens do not fit", () => {
    expect(end({ room: 2 }).dropped).toBeCloseTo(0.469, 3);
    expect(end({ room: 1.25 }).dropped).toBeCloseTo(0.656, 3);
    expect(end({ room: 1.25 }).error).toBeCloseTo(0.769, 3);
  });
  it("balancing brings the tokens back", () => {
    expect(end({ room: 1.25, balance: "loss" }).dropped).toBeCloseTo(0.281, 3);
    expect(end({ room: 1.25, balance: "nudge" }).dropped).toBeCloseTo(0.042, 3);
  });
  it("the challenge does not need luck", () => {
    for (const seed of [1, 2, 3, 4, 5]) {
      const r = end({ active: 2, room: 1.25, balance: "nudge" }, seed);
      expect(r.error).toBeLessThanOrEqual(0.06);
      expect(r.busiest).toBeLessThanOrEqual(1.25);
      expect(r.dropped).toBeLessThanOrEqual(0.02);
    }
  });
});
