import { describe, expect, it } from "vitest";
import raw from "../../../practice/39-grpo/expected.json";
import { checkSum, countSteps, drawSum, groupAdvantages, GRPO, GRPO_START, habitGradient, listedNumbers, runGrpo, seededRandom, sumReward, testHabits, tryGrpo, writeSum, type GrpoDesign, type Habits, type SumStep } from "../src/index.js";

const OPEN: GrpoDesign = { level: "mixed", group: 8, checker: "anywhere", length: "free", steps: 200 };
const PLAIN: GrpoDesign = { ...OPEN, level: "medium", checker: "exact" };
const SEED = 377;
const end = (d: Partial<GrpoDesign>) => runGrpo({ ...PLAIN, ...d }, SEED).at(-1)!;
const pct = (x: number) => Math.round(x * 100);

describe("practice/39-grpo/expected.json matches inference-core", () => {
  it("advantages", () => raw.rewards.forEach((r, i) => groupAdvantages(r).forEach((a, k) => expect(a).toBeCloseTo(raw.advantages[i]![k]!, 9))));
  it("gradients", () => {
    for (const a of raw.answers) habitGradient({ steps: a.steps as unknown as SumStep[], guesses: a.guesses }, raw.habits as unknown as Habits).forEach((g, k) => expect(g).toBeCloseTo(a.gradient[k]!, 9));
  });
});

describe("sums, answers and checks", () => {
  it("draws easy sums without carries, and the others with some", () => {
    const random = seededRandom(1);
    for (let i = 0; i < 50; i++) expect(countSteps(drawSum("easy", random)).hard).toBe(0);
    expect(countSteps([58, 42, 71, 49, 45])).toEqual({ easy: 2, hard: 2 });
  });
  it("writes answers whose steps lead to the result", () => {
    const random = seededRandom(2);
    for (let i = 0; i < 50; i++) {
      const numbers = drawSum("medium", random);
      const a = writeSum(numbers, [0.5, 0.5, 0.5], random);
      expect(a.answer).toBe(a.steps.at(-1)!.to);
      const lost = a.steps.reduce((sum, s) => sum + (s.ok ? 0 : s.carry ? 10 : 1), 0);
      expect(a.answer + lost).toBe(numbers.reduce((x, y) => x + y, 0));
      expect(a.tokens).toBe(GRPO.tokens.answer + a.steps.reduce((t, s) => t + (s.written ? 16 : 2), 0) + (a.guesses ? 6 : 0));
    }
  });
  it("lets a list of numbers pass only the lazy checker", () => {
    const listed = listedNumbers({ answer: 267, guesses: true });
    expect(listed).toEqual([267, 277, 287, 297]);
    expect([checkSum(listed, 277, "anywhere"), checkSum(listed, 277, "exact"), checkSum(listed, 297, "exact"), checkSum([277], 277, "exact")]).toEqual([true, false, false, true]);
  });
  it("charges for length only those who pay", () => {
    expect([sumReward(true, 50, "free"), sumReward(false, 50, "all"), sumReward(false, 50, "accepted")]).toEqual([1, -0.1, 0]);
    expect(sumReward(true, 50, "accepted")).toBeCloseTo(0.9);
  });
  it("works out the chance of a right answer that sampling finds", () => {
    const habits: Habits = [0.2, 0.7, 0.1];
    const random = seededRandom(5);
    const numbers = drawSum("hard", random);
    const truth = numbers.reduce((a, b) => a + b, 0);
    let [right, tokens] = [0, 0];
    const N = 20000;
    for (let i = 0; i < N; i++) {
      const a = writeSum(numbers, habits, random);
      if (!a.guesses && a.steps.every((s) => s.ok)) right++;
      if (a.answer === truth) expect(a.steps.reduce((n, s) => n + (s.ok ? 0 : 1), 0)).toBe(0);
      tokens += a.tokens;
    }
    const expected = testHabits(habits, [countSteps(numbers)]);
    // A slip of one can turn a later carry into none, so the two differ a little.
    expect(right / N).toBeCloseTo(expected.right, 1);
    expect(tokens / N).toBeCloseTo(expected.tokens, 0);
  });
  it("has gradients that agree with finite differences", () => {
    const random = seededRandom(3);
    const theta = [-0.4, 0.3, -1];
    const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));
    const h = theta.map(sigmoid) as unknown as Habits;
    const a = writeSum([58, 42, 71, 49, 45, 88], h, random);
    const logp = (t: number[]) => a.steps.reduce((sum, s) => sum + Math.log(s.written ? sigmoid(t[s.carry ? 1 : 0]!) : 1 - sigmoid(t[s.carry ? 1 : 0]!)), Math.log(a.guesses ? sigmoid(t[2]!) : 1 - sigmoid(t[2]!)));
    habitGradient(a, h).forEach((g, k) => {
      const at = (d: number) => logp(theta.map((x, i) => (i === k ? x + d : x)));
      expect(g).toBeCloseTo((at(1e-5) - at(-1e-5)) / 2e-5, 5);
    });
  });
});

describe("what the lesson says", () => {
  it("1: two of eight are right, one by luck and one with its carries written", () => {
    const { group } = runGrpo(PLAIN, SEED)[0]!;
    const right = group.attempts.filter((a) => a.accepted);
    expect(right.map((a) => a.steps.filter((s) => s.carry && s.written).length)).toEqual([0, 2]);
    expect(right[0]!.advantage).toBeCloseTo(1.73, 2);
    expect(group.attempts.find((a) => !a.accepted)!.advantage).toBeCloseTo(-0.58, 2);
  });
  it("2: writing pays", () => {
    const e = end({});
    expect([pct(testHabits(GRPO_START).right), pct(e.right), Math.round(testHabits(GRPO_START).tokens), Math.round(e.tokens), pct(GRPO_START[1]), pct(e.habits[1])]).toEqual([12, 81, 33, 85, 10, 99]);
  });
  it("3: groups must disagree", () => {
    const both = (d: Partial<GrpoDesign>) => runGrpo({ ...PLAIN, ...d }, SEED).slice(0, 8).reduce((a, s) => a + 1 - s.all - s.none, 0) / 8;
    expect([pct(end({ level: "easy" }).right), pct(end({ level: "hard" }).right), pct(end({ level: "hard", group: 32 }).right)]).toEqual([12, 16, 80]);
    expect([pct(both({ level: "hard" })), pct(both({ level: "hard", group: 32 }))]).toEqual([5, 25]);
  });
  it("4: it learns what is checked", () => {
    expect(pct(end({ level: "mixed" }).right)).toBe(79);
    const shots = runGrpo(OPEN, SEED);
    expect(pct(shots.at(-1)!.right)).toBe(5);
    expect(pct(shots.slice(-10).reduce((a, s) => a + s.accepted, 0) / 10)).toBe(88);
  });
  it("5: who pays for length", () => {
    const [free, all, accepted] = (["free", "all", "accepted"] as const).map((length) => end({ level: "mixed", length }));
    expect([free, all, accepted].map((e) => [pct(e!.right), Math.round(e!.tokens)])).toEqual([[79, 84], [10, 20], [78, 77]]);
  });
});

describe("the challenge", () => {
  const GOOD: GrpoDesign = { level: "medium", group: 16, checker: "exact", length: "accepted", steps: 125 };
  const met = (d: GrpoDesign, from?: number, runs?: number) => {
    const r = tryGrpo(d, from, runs);
    return [r.right >= 0.76, r.worst >= 0.75, r.tokens <= 80, d.steps * GRPO.answers <= 8000].filter(Boolean).length;
  };
  it("opens with no goal met", () => expect(met(OPEN)).toBe(0));
  it("can be met, also with other luck", () => expect([met(GOOD), met({ ...GOOD, group: 8 }), met(GOOD, 500, 12)]).toEqual([4, 4, 4]));
  it.each([{ level: "easy" }, { level: "hard" }, { level: "mixed" }, { group: 2 }, { group: 4 }, { checker: "anywhere" }, { length: "free" }, { steps: 75 }, { steps: 150 }] as Partial<GrpoDesign>[])("fails with %o", (patch) => expect(met({ ...GOOD, ...patch })).toBeLessThan(4));
});
