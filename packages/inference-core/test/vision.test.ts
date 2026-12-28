import { describe, expect, it } from "vitest";
import raw from "../../../practice/45-vision-language/expected.json";
import { drawPass, lookAt, readInSteps, readPictures, seededRandom, shrink, tokensForPicture, tokensOver, viewsOf, visionCost, type Patch, type Side, type VisionDesign, type Views } from "../src/index.js";

const PLAIN: VisionDesign = { side: 192, patch: 8, merge: "none", numbers: 16, views: "whole" };
const GOOD: VisionDesign = { side: 192, patch: 8, merge: "stack", numbers: 16, views: "both" };
const say = (d: Partial<VisionDesign>) => {
  const design = { ...PLAIN, ...d };
  const r = readPictures(design);
  return [visionCost(design).tokens, Math.round(r.print * 100), Math.round(r.gate * 100)];
};

describe("practice/45-vision-language/expected.json matches inference-core", () => {
  it.each(raw.costs)("$side px, patch $patch, $views", ({ side, patch, merge, views, tokens, pairs }) => {
    const cost = visionCost({ ...PLAIN, side: side as Side, patch: patch as Patch, views: views as Views, merge: merge === 2 ? "stack" : "none" });
    expect([cost.tokens, cost.pairs]).toEqual([tokens, pairs]);
  });
});

describe("pictures and patches", () => {
  it("shrinks by averaging", () => expect([...shrink(Float32Array.from([1, 3, 0, 0, 1, 3, 0, 4, 5, 5, 1, 1, 5, 5, 1, 1]), 4, 2)]).toEqual([2, 1, 5, 1]));
  it("draws a pass with 80 small digits and two large ones", () => {
    const pass = drawPass(seededRandom(3));
    expect([pass.print.length, pass.gate.length, pass.pixels.length]).toEqual([80, 2, 192 * 192]);
  });
  it("finds the tokens over a digit", () => {
    // The first small digit starts at (16, 144) of 192 pixels.
    expect(tokensOver(0, viewsOf(PLAIN)[0]!, 24)).toEqual([18 * 24 + 2]);
    expect(tokensOver(0, viewsOf(PLAIN)[0]!, 48)).toEqual([36 * 48 + 4, 36 * 48 + 5, 37 * 48 + 4, 37 * 48 + 5]);
    expect(viewsOf(GOOD).map((v) => tokensOver(0, v, 6).length > 0)).toEqual([false, false, true, false, true]);
  });
  it("brings the picture back if every pixel has a number", () => {
    const { views } = lookAt({ ...PLAIN, side: 64, patch: 4 }, 0);
    views[0]!.back.forEach((v, i) => expect(Math.abs(v - views[0]!.pixels[i]!)).toBeLessThan(1e-4));
  });
  it("has perpendicular rows in its projection", () => {
    const { rows } = lookAt(PLAIN, 0).projection;
    for (let i = 0; i < 16; i++) for (let j = 0; j <= i; j++) expect(rows[i]!.reduce((s, v, k) => s + v * rows[j]![k]!, 0)).toBeCloseTo(i === j ? 1 : 0, 8);
  });
  it("averages to the mean of the four tokens that stacking keeps", () => {
    const [stack, average] = (["stack", "average"] as const).map((merge) => lookAt({ ...PLAIN, merge }, 0).views[0]!.tokens);
    for (let k = 0; k < 16; k++) expect(average!.values[5 * 16 + k]).toBeCloseTo([0, 1, 2, 3].reduce((s, q) => s + stack!.values[5 * 64 + q * 16 + k]!, 0) / 4, 5);
  });
  it("gives the same result in small steps", () => {
    const work = readInSteps({ ...PLAIN, side: 64, patch: 16 }, 9);
    let steps = 0;
    let step = work.next();
    for (; !step.done; step = work.next()) steps++;
    expect(steps).toBeGreaterThan(100);
    expect(step.value.reads).toHaveLength(80);
  });
  it("counts tokens of real pictures", () => expect([tokensForPicture(1024, 1024, 14), tokensForPicture(1024, 1024, 14, 2), tokensForPicture(1120, 1568, 14, 2)]).toEqual([5476, 1369, 2240]));
});

describe("what the lesson says", () => {
  it("1: more pixels", () => expect([say({ side: 64 }), say({ side: 96 }), say({})].map((r) => r.slice(0, 2))).toEqual([[64, 35], [144, 54], [576, 87]]));
  it("2: larger patches", () => expect([say({ patch: 4 }), say({}), say({ patch: 16 })]).toEqual([[2304, 99, 100], [576, 87, 100], [144, 48, 100]]));
  it("3: merging", () => expect([say({ merge: "average" }), say({ merge: "stack" })]).toEqual([[144, 33, 100], [144, 87, 100]]));
  it("4: tiles", () => {
    expect([say({ views: "tiles" })[2], say({ views: "both" })[2]]).toEqual([13, 100]);
    expect((["whole", "tiles", "both"] as const).map((views) => visionCost({ ...PLAIN, views }).pairs)).toEqual([331776, 82944, 103680]);
  });
  it("5: the question decides", () => expect(say({ side: 64, patch: 16, numbers: 8 })).toEqual([16, 16, 100]));
});

describe("the challenge", () => {
  const passes = (d: VisionDesign, seed = 1) => {
    const c = visionCost(d);
    if (c.tokens > 200 || c.width > 64 || c.pairs > 110_000) return false;
    const r = readPictures(d, seed);
    return r.print >= 0.84 && r.gate >= 0.95;
  };
  it.each([1, 2, 3])("passes with the pictures of seed %i", (seed) => expect(passes(GOOD, seed)).toBe(true));
  it.each([{ side: 64 }, { side: 96 }, { patch: 4 }, { patch: 16 }, { merge: "none" }, { merge: "average" }, { numbers: 4 }, { numbers: 8 }, { numbers: 32 }, { views: "whole" }, { views: "tiles" }] as Partial<VisionDesign>[])("fails with %o", (patch) => expect(passes({ ...GOOD, ...patch })).toBe(false));
  it("has only this answer", () => {
    const found = [];
    for (const side of [64, 96, 192] as const)
      for (const patch of [4, 8, 16] as const)
        for (const merge of ["none", "average", "stack"] as const)
          for (const numbers of [4, 8, 16, 32]) for (const views of side === 192 ? (["whole", "tiles", "both"] as const) : (["whole"] as const)) if (passes({ side, patch, merge, numbers, views })) found.push({ side, patch, merge, numbers, views });
    expect(found).toEqual([GOOD]);
  }, 30_000);
});
