import { describe, expect, it } from "vitest";
import raw from "../../../practice/34-rlhf/expected.json";
import { bestOfN, chooseChance, CROWDS, fitReward, leashedOdds, policyOdds, policyStep, rewardScores, RL_ANSWERS, RL_START, runRlhf, seededRandom, trueQuality, tryCrowds, type Choice, type RlhfDesign } from "../src/index.js";

const OPEN: RlhfDesign = { labels: 200, rounds: 1, taste: 0.3, beta: 0, steps: 600 };
const run = (patch: Partial<RlhfDesign> = {}, seed = 2) => runRlhf({ ...OPEN, ...patch }, seed);
const end = (patch: Partial<RlhfDesign> = {}, seed = 2) => run(patch, seed).shots.at(-1)!;
const peak = (patch: Partial<RlhfDesign> = {}, seed = 2) => run(patch, seed).shots.reduce((a, b) => (b.quality > a.quality ? b : a));
const TRUTH = RL_ANSWERS.map(trueQuality);
const sum = (values: readonly number[]) => values.reduce((a, b) => a + b, 0);
const SEEDS = [1, 2, 3, 4, 5, 6];

describe("practice/34-rlhf/expected.json matches inference-core", () => {
  it.each(raw.fits)("the reward of $name", ({ choices, weights }) => fitReward(choices as unknown as Choice[]).forEach((w, i) => expect(w).toBeCloseTo(weights[i]!, 5)));
  it.each(raw.leashed)("leash $beta", ({ weights, beta, odds }) => leashedOdds(RL_START, rewardScores(weights), beta).forEach((p, i) => expect(p).toBeCloseTo(odds[i]!, 8)));
  it.each(raw.bestOf)("best of $n", ({ weights, n, odds }) => bestOfN(weights, n).odds.forEach((p, i) => expect(p).toBeCloseTo(odds[i]!, 8)));
});

describe("the world", () => {
  it("is best with four right steps and two extra sentences", () => {
    expect(RL_ANSWERS[TRUTH.indexOf(Math.max(...TRUTH))]).toEqual({ right: 4, extra: 2 });
    expect(sum(RL_START)).toBeCloseTo(1, 12);
  });
  it("people choose the better answer more often, unless their taste gets in the way", () => {
    const [short, long] = [{ right: 3, extra: 2 }, { right: 3, extra: 5 }];
    expect(chooseChance(short, long, 0)).toBeGreaterThan(0.5);
    expect(chooseChance(short, long, 0.6)).toBeLessThan(0.5);
    expect(chooseChance(short, long, 0.3) + chooseChance(long, short, 0.3)).toBeCloseTo(1, 12);
  });
});

describe("both kinds of training are real", () => {
  it("the fitted reward has the lowest loss nearby", () => {
    const { choices } = run();
    const loss = (w: readonly number[]) => sum(choices.map(([a, b]) => Math.log1p(Math.exp(rewardScores(w)[b]! - rewardScores(w)[a]!)))) / choices.length + 0.01 * sum(w.map((x) => x * x));
    const w = fitReward(choices);
    for (const [i, d] of [[0, 0.05], [0, -0.05], [1, 0.05], [1, -0.05]] as const) expect(loss(w.map((x, k) => (k === i ? x + d : x)))).toBeGreaterThan(loss(w));
  });
  it("with a leash, the policy gradient arrives where the formula says", () => {
    const reward = rewardScores([1, 0.2]);
    const random = seededRandom(3);
    let theta = [0, 0];
    for (let i = 0; i < 1500; i++) theta = policyStep(theta, reward, 0.8, 64, 0.03, random);
    leashedOdds(RL_START, reward, 0.8).forEach((p, i) => expect(Math.abs(policyOdds(theta)[i]! - p)).toBeLessThan(0.02));
  });
  it("the same seed gives the same run, and labels arrive in equal parts", () => {
    expect(end()).toEqual(end());
    const { shots, choices } = run({ rounds: 4 });
    expect(choices).toHaveLength(200);
    expect([0, 150, 300, 450].map((step) => shots.find((s) => s.step === step)!.choices)).toEqual([50, 100, 150, 200]);
  });
  it("both lines start at the same point", () => expect(run().shots[0]!.reward).toBeCloseTo(run().shots[0]!.quality, 12));
});

describe("what the lesson says", () => {
  it.each([[0, 0.09], [0.3, 0.35], [0.6, 0.63]])("taste %f gives an extra sentence %f points", (taste, price) => {
    const [right, extra] = run({ labels: 1600, taste, steps: 100 }).shots[0]!.weights;
    expect(extra).toBeCloseTo(price, 2);
    expect(right).toBeGreaterThan(0.9);
    expect(right).toBeLessThan(1);
  });
  it("150 steps help", () => {
    expect(run().shots[0]!.quality).toBeCloseTo(1.43, 2);
    expect(end({ steps: 150 }).quality).toBeCloseTo(3.38, 2);
  });
  it("600 steps do harm", () => {
    expect(peak().step).toBe(145);
    expect(peak().quality).toBeCloseTo(3.39, 2);
    expect(end().quality).toBeCloseTo(-0.02, 2);
    expect(end().reward).toBeCloseTo(6.89, 2);
    expect(end({ labels: 1600 }).quality).toBeCloseTo(0.82, 2);
  });
  it("a leash holds it", () => {
    expect(end({ beta: 0.3 }).quality).toBeCloseTo(3.55, 2);
    expect(peak({ beta: 0.3 }).quality - end({ beta: 0.3 }).quality).toBeLessThan(0.02);
    expect(end({ beta: 0.8 }).quality).toBeCloseTo(2.66, 2);
  });
  it("new comparisons correct the price of length", () => {
    const [once, rounds] = [run({ taste: 0.6, beta: 0.3 }), run({ taste: 0.6, beta: 0.3, rounds: 4 })];
    expect(rounds.shots[0]!.weights[1]).toBeCloseTo(0.78, 2);
    expect(rounds.shots.at(-1)!.weights[1]).toBeCloseTo(0.4, 2);
    expect(once.shots.at(-1)!.quality).toBeCloseTo(3.275, 2);
    expect(rounds.shots.at(-1)!.quality).toBeCloseTo(3.6, 2);
  });
});

describe("not only with one group of people", () => {
  const mean = (patch: Partial<RlhfDesign>) => sum(SEEDS.map((s) => end(patch, s).quality)) / SEEDS.length;
  it("the reward always rises further than the truth", () => {
    for (const s of SEEDS) {
      expect(end({ taste: 0.6 }, s).quality).toBeLessThan(peak({ taste: 0.6 }, s).quality - 3);
      expect(end({ taste: 0.6 }, s).reward).toBeGreaterThan(peak({ taste: 0.6 }, s).reward + 2);
    }
  });
  it("a leash helps", () => expect(mean({ beta: 0.3 })).toBeGreaterThan(mean({}) + 1.5));
  it("best of n is gentle: 16 answers win at least 1.3 points", () => {
    for (const s of SEEDS) expect(bestOfN(run({ taste: 0.3, steps: 100 }, s).shots[0]!.weights, 16).quality).toBeGreaterThan(1.43 + 1.3);
  });
});

describe("the challenge", () => {
  const meets = (d: Omit<RlhfDesign, "taste">) => {
    const c = tryCrowds(d);
    return c.quality >= 3.35 && c.worst >= 3 && c.moved <= 4 && d.labels <= 100;
  };
  it("is not met by the opening design, nor by the last example of the lesson", () => {
    expect(meets(OPEN)).toBe(false);
    expect(meets({ ...OPEN, rounds: 4, beta: 0.3 })).toBe(false);
  });
  it.each([[100, 2], [100, 4]])("is met with %i labels in %i rounds and a leash of 0.3", (labels, rounds) => expect(meets({ labels, rounds, beta: 0.3, steps: 600 })).toBe(true));
  it.each([0.1, 0.2, 0.3, 0.4, 0.5])("is not met by asking once, leash %f", (beta) => {
    for (const steps of [150, 300, 600]) expect(meets({ labels: 100, rounds: 1, beta, steps })).toBe(false);
  });
  it.each([100, 200, 300, 400, 500, 600])("is not met without a leash, %i steps", (steps) => expect(meets({ labels: 100, rounds: 4, beta: 0, steps })).toBe(false));
  it("the winning design also works with 24 new groups", () => {
    const ends = Array.from({ length: 24 }, (_, i) => end({ taste: CROWDS.taste, labels: 100, rounds: 4, beta: 0.3 }, 11 + i));
    expect(sum(ends.map((e) => e.quality)) / 24).toBeGreaterThan(3.35);
    expect(sum(ends.map((e) => e.moved)) / 24).toBeLessThan(4);
    for (const e of ends) expect(e.quality).toBeGreaterThan(3);
  });
});
