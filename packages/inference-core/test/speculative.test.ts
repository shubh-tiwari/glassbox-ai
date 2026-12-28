import { describe, expect, it } from "vitest";
import expected from "../../../practice/23-speculative-decoding/expected.json";
import { SPEC_COST, seededRandom, specDraw, specGenerate, specLeftover, specModels, specOutcome, specOverlap, specPassTime, specRoom, specRound, specRoundTime, specSpeedup, specSurvey, specTokensPerRound, type SpecDraft } from "../src/index.js";

const DRAFTS: readonly SpecDraft[] = ["tiny", "small", "medium"];
const sum = (list: readonly number[]) => list.reduce((a, b) => a + b, 0);
const story = specModels("story");
const config = specModels("config");
const contextOf = (models: typeof story, a: string, b: string) => [models.words.indexOf(a), models.words.indexOf(b)] as const;

describe("practice/23-speculative-decoding/expected.json matches inference-core", () => {
  it("keep chances and leftover odds", () => {
    const { large, draft, keep_chance, leftover } = expected.odds;
    large.forEach((p, i) => expect(Math.min(1, p / draft[i]!)).toBeCloseTo(keep_chance[i]!, 9));
    specLeftover(large, draft).forEach((x, i) => expect(x).toBeCloseTo(leftover[i]!, 9));
  });
  it.each(expected.rounds)("$name", (c) => {
    expect(specTokensPerRound(c.a, c.k)).toBeCloseTo(c.tokens, 9);
    expect(specTokensPerRound(c.a, c.k) / (1 + c.k * c.draft_cost)).toBeCloseTo(c.speedup, 9);
  });
});

describe("the toy models", () => {
  it("give odds that add up to 1 in every context", () => {
    for (const models of [story, config]) for (const model of [...DRAFTS, "large"] as const) for (let a = 0; a < models.words.length; a++) for (let b = 0; b < models.words.length; b++) expect(sum(models.odds(model, a, b))).toBeCloseTo(1, 9);
  });
  it("agree more when the draft sees more, and when the text is predictable", () => {
    const accept = (models: typeof story) => DRAFTS.map((d) => specSurvey(models, d, 0, 2000).accept);
    const [s, c] = [accept(story), accept(config)];
    expect(s[0]).toBeLessThan(s[1]!);
    expect(s[1]).toBeLessThan(s[2]!);
    s.forEach((a, i) => expect(c[i]).toBeGreaterThan(a));
  });
});

describe("one round", () => {
  it("kept guesses and redrawn tokens add up to the large model's odds, exactly", () => {
    for (const draft of DRAFTS) {
      const [p, q] = [story.odds("large", ...contextOf(story, "under", "the")), story.odds(draft, ...contextOf(story, "under", "the"))];
      const { kept, redrawn } = specOutcome(p, q);
      p.forEach((x, i) => expect(kept[i]! + redrawn[i]!).toBeCloseTo(x, 12));
      expect(sum(kept)).toBeCloseTo(specOverlap(p, q), 12);
    }
  });
  it("writes what the large model would write, two tokens deep", () => {
    const start = contextOf(story, "under", "the");
    const random = seededRandom(7);
    const runs = 30_000;
    const counts = new Map<string, number>();
    for (let i = 0; i < runs; i++) {
      const out: number[] = [];
      let context: readonly [number, number] = start;
      while (out.length < 2) {
        const round = specRound(story, "small", 3, context, random);
        out.push(...round.guesses.slice(0, round.kept).map((g) => g.token), round.own);
        context = [out.at(-2) ?? start[1], out.at(-1)!];
      }
      const key = `${out[0]},${out[1]}`;
      counts.set(key, (counts.get(key) ?? 0) + 1);
    }
    const first = story.odds("large", ...start);
    let distance = 0;
    first.forEach((p, a) => story.odds("large", start[1], a).forEach((q, b) => (distance += Math.abs(p * q - (counts.get(`${a},${b}`) ?? 0) / runs) / 2)));
    // The small model on its own is more than 0.3 away.
    expect(distance).toBeLessThan(0.03);
  });
  it("stops at the first rejection, and always adds one token of the large model", () => {
    for (const round of specGenerate(story, "small", 5, 400, 3)) {
      expect(round.guesses.findIndex((g) => !g.kept)).toBe(round.kept === 5 ? -1 : round.kept);
      round.guesses.forEach((g, i) => expect(g.roll === null).toBe(i > round.kept));
      // A rejected token can never come straight back.
      if (round.kept < 5) expect(round.own).not.toBe(round.guesses[round.kept]!.token);
    }
  });
  it("without guesses is ordinary generation", () => {
    const rounds = specGenerate(story, "small", 0, 50, 1);
    expect(rounds).toHaveLength(50);
    expect(rounds.every((r) => r.guesses.length === 0)).toBe(true);
  });
  it("draws by running total", () => {
    expect([0, 0.19, 0.2, 0.99, 1].map((u) => specDraw([0.2, 0, 0.8], u))).toEqual([0, 0, 2, 2, 2]);
  });
});

describe("the speed", () => {
  const survey = specSurvey(config, "small", 10);
  it("the formula with the average chance is close to the long run", () => {
    survey.perRound.forEach((x, k) => expect(Math.abs(x / specTokensPerRound(survey.accept, k) - 1)).toBeLessThan(0.03));
  });
  it("checking a few more tokens is free for one request, and not for many", () => {
    expect(specPassTime(1, 9)).toBe(specPassTime(1, 1));
    expect(specPassTime(64, 9)).toBeGreaterThan(5 * specPassTime(64, 1));
    expect(specRoundTime("small", 4, 1)).toBeCloseTo(SPEC_COST.read * 1.32, 9);
  });
  it("helps a lone request and slows down a full GPU", () => {
    expect(specSpeedup(survey, "small", 0, 1)).toBe(1);
    expect(specSpeedup(survey, "small", 4, 1)).toBeGreaterThan(3);
    expect(specSpeedup(survey, "small", 8, 128)).toBeLessThan(0.75);
  });
  it("room is the most guesses that do not lengthen the pass", () => {
    for (const requests of [1, 8, 16, 32, 50]) {
      expect(specPassTime(requests, specRoom(requests) + 1)).toBe(SPEC_COST.read);
      expect(specPassTime(requests, specRoom(requests) + 2)).toBeGreaterThan(SPEC_COST.read);
    }
    expect(specRoom(64)).toBe(0);
  });
});
