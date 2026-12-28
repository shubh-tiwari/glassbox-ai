import { describe, expect, it } from "vitest";
import raw from "../../../practice/41-state-space/expected.json";
import {
  answersFrom, bestReadout, factPlaces, influences, inputWeights, joinStretches, judgeState, numbersKept, parallelRounds, readText, sampleTokens, scoreState, seededRandom, stateCells, statePasses, tokenStretch, tokenTrace,
  type StateDesign,
} from "../src/index.js";

const OPEN: StateDesign = { cells: 16, slowest: 8, speeds: "same", choosy: 0, attention: false };
const LESSON: StateDesign = { ...OPEN, cells: 32, slowest: 64 };
const SPREAD: StateDesign = { ...LESSON, speeds: "spread" };
const CHOOSY: StateDesign = { ...SPREAD, choosy: 1 };
const GOOD: StateDesign = { cells: 64, slowest: 16, speeds: "spread", choosy: 0.75, attention: false };
const round = (v: number) => Math.round(v * 100);

describe("practice/41-state-space/expected.json matches inference-core", () => {
  it("weights", () => inputWeights(4).forEach((row, k) => row.forEach((v, i) => expect(v).toBeCloseTo(raw.weights[k]![i]!, 12))));
  it.each(raw.cases)("$name", (c) => {
    const design: StateDesign = { cells: 4, slowest: c.slowest, speeds: c.same ? "same" : "spread", choosy: c.share, attention: false };
    stateCells(design).forEach((cell, i) => {
      expect(cell.speed).toBeCloseTo(c.speeds[i]!, 10);
      expect(cell.choosy).toBe(c.choosy[i]);
    });
    readText(c.tokens, design).at(-1)!.forEach((v, i) => expect(v).toBeCloseTo(c.final[i]!, 10));
    tokenTrace(c.tokens, design, 0).at(-1)!.forEach((v, i) => expect(v).toBeCloseTo(c.first_token[i]! * raw.weights[c.tokens[0]!]![i]!, 10));
  });
});

describe("the state", () => {
  const text = { length: 64, facts: 4 };
  const design: StateDesign = { ...SPREAD, cells: 8, choosy: 0.5 };
  const tokens = sampleTokens(text, seededRandom(1));
  const final = readText(tokens, design).at(-1)!;
  it("puts facts where they belong, and never last", () => {
    for (const length of [64, 128, 256])
      for (let facts = 1; facts <= 16; facts++) {
        const places = factPlaces({ length, facts });
        expect(new Set(places).size).toBe(facts);
        expect(places.at(-1)!).toBeLessThan(length - 1);
      }
    expect(factPlaces(text).every((t) => tokens[t]! < 8)).toBe(true);
    expect(tokens.filter((t) => t < 8)).toHaveLength(4);
  });
  it("is the weighted sum of all tokens", () => {
    const share = influences(text, design);
    final.forEach((v, i) => expect(tokens.reduce((s, token, t) => s + share[t]![i]! * inputWeights(8)[token]![i]!, 0)).toBeCloseTo(v, 12));
  });
  it("splits exactly into what each token left in it", () => {
    const parts = tokens.map((_, t) => tokenTrace(tokens, design, t).at(-1)!);
    final.forEach((v, i) => expect(parts.reduce((s, p) => s + p[i]!, 0)).toBeCloseTo(v, 12));
  });
  it("is the same when read in rounds", () => {
    const states = readText(tokens, design);
    for (const cell of [0, 7]) {
      const rounds = parallelRounds(tokens.map((token) => tokenStretch(token, cell, design)));
      expect(rounds).toHaveLength(7);
      rounds.at(-1)!.forEach((s, t) => expect(s.add).toBeCloseTo(states[t]![cell]!, 12));
    }
  });
  it("joins stretches in any grouping", () => {
    const [a, b, c] = [{ keep: 0.5, add: 1 }, { keep: 0.2, add: -3 }, { keep: 0.9, add: 2 }];
    expect(joinStretches(joinStretches(a, b), c).add).toBeCloseTo(joinStretches(a, joinStretches(b, c)).add, 12);
  });
  it("is scored with the readout that the page shows", () => {
    // One text at a time must give the same share as the score does.
    const random = seededRandom(3);
    const readout = bestReadout(text, SPREAD);
    let right = 0;
    for (let k = 0; k < 50; k++) {
      const t = sampleTokens(text, random);
      const answers = answersFrom(readText(t, SPREAD).at(-1)!, readout);
      factPlaces(text).forEach((place, j) => (right += answers[j] === t[place] ? 1 : 0));
    }
    expect(right / 200).toBeCloseTo(scoreState(text, SPREAD, 50, 3).mean, 12);
  });
  it("keeps the same numbers for any text, unless there is attention", () => {
    expect([numbersKept(64, CHOOSY), numbersKept(9999, CHOOSY), numbersKept(128, { ...CHOOSY, attention: true })]).toEqual([32, 32, 4128]);
  });
});

describe("what the lesson says", () => {
  const say = (d: StateDesign, length = 64, facts = 4) => {
    const s = scoreState({ length, facts }, d);
    return { facts: round(s.mean), oldest: round(s.facts[0]!), last: round(s.lastWord) };
  };
  it("1: speed", () => {
    expect(say({ ...LESSON, slowest: 4 })).toMatchObject({ oldest: 12, last: 66 });
    expect(say(LESSON)).toMatchObject({ oldest: 26, last: 23 });
  });
  it("2: a spread of speeds", () => {
    expect(say(SPREAD)).toMatchObject({ facts: 35, last: 99 });
    expect(say(SPREAD, 256).facts).toBe(15);
  });
  it("3: choosing", () => {
    expect(say(CHOOSY)).toMatchObject({ facts: 79, last: 14 });
    expect(say({ ...SPREAD, choosy: 0.5 })).toMatchObject({ facts: 63, last: 86 });
  });
  it("5: a full state", () => {
    expect(say(CHOOSY, 128, 2).facts).toBe(100);
    expect(say(CHOOSY, 128, 8).facts).toBe(53);
    expect(say({ ...CHOOSY, attention: true }, 128, 8).facts).toBe(100);
  });
});

describe("the challenge", () => {
  it("is not met by the opening, nor by anything in the lesson", () => {
    for (const d of [OPEN, { ...LESSON, slowest: 4 }, LESSON, SPREAD, CHOOSY, { ...SPREAD, choosy: 0.5 }, { ...CHOOSY, attention: true }]) expect(statePasses(judgeState(d)), JSON.stringify(d)).toBe(false);
  });
  it.each([3, 4, 5, 6])("can be met, with texts number %i", (seed) => expect(statePasses(judgeState(GOOD, seed))).toBe(true));
  it.each([{ cells: 32 }, { slowest: 4 }, { slowest: 64 }, { speeds: "same" }, { choosy: 0 }, { choosy: 0.25 }, { choosy: 0.5 }, { choosy: 1 }, { attention: true }] as Partial<StateDesign>[])("fails with %o", (patch) => expect(statePasses(judgeState({ ...GOOD, ...patch }))).toBe(false));
});
