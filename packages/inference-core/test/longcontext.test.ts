import { describe, expect, it } from "vitest";
import raw from "../../../practice/37-long-context/expected.json";
import { directLooks, fewestDirectLooks, fullLooks, keptIn, longCacheGiB, looksIn, nearestSeen, sees, totalKept, totalLooks, traceFact, wayToLast, type LongContextDesign, type LongPattern, type SharedTokens } from "../src/index.js";

const BASE: LongContextDesign = { pattern: "window", window: 8, every: 4, shared: "none", layers: 8, length: 64 };
const CASES: Record<string, Partial<LongContextDesign>> = {
  full: { pattern: "full" },
  window: {},
  "too short": { layers: 4 },
  spread: { pattern: "spread", window: 4 },
  "first shared": { layers: 4, shared: "first" },
  marks: { layers: 4, shared: "marks" },
  mixed: { pattern: "mixed", length: 128 },
};
const atLast = (d: LongContextDesign, fact = 8) => {
  const t = traceFact(d, fact);
  return { stops: t.hops.at(-1)!.at(-1)!, share: t.share.at(-1)!.at(-1)! };
};
const looks = (d: LongContextDesign) => totalLooks(d) / fullLooks(d.layers, d.length);
const kept = (d: LongContextDesign) => totalKept(d) / (d.layers * d.length);
const all: LongContextDesign[] = (["full", "window", "spread", "mixed"] as LongPattern[]).flatMap((pattern) => (["none", "first", "marks"] as SharedTokens[]).map((shared) => ({ ...BASE, pattern, shared })));

describe("practice/37-long-context/expected.json matches inference-core", () => {
  it("covers every case", () => expect(raw.cases.map((c) => c.name)).toEqual(Object.keys(CASES)));
  it.each(raw.cases)("$name", (c) => {
    const d = { ...BASE, ...CASES[c.name] };
    const { stops, share } = atLast(d, c.fact);
    expect(totalLooks(d)).toBe(c.looks);
    expect(stops).toBe(c.stops ?? Infinity);
    expect(share).toBeCloseTo(c.share, 12);
  });
});

describe("masks", () => {
  it("never look ahead, and always see themselves", () => {
    for (const d of all) for (let l = 0; l < 4; l++) for (let q = 0; q < 40; q++) {
      expect(sees(d, l, q, q)).toBe(true);
      expect(sees(d, l, q, q + 1)).toBe(false);
    }
  });
  it("cost n(n+1)/2 looks in a full layer, and a fixed number per token in a window", () => {
    expect(looksIn({ ...BASE, pattern: "full" }, 0)).toBe((64 * 65) / 2);
    expect(looksIn(BASE, 0, 128) - looksIn(BASE, 0, 64)).toBe(64 * 8);
  });
  it("keep exactly what some later token looks at", () => {
    for (const d of all) for (let l = 0; l < 4; l++) {
      const far = Array.from({ length: d.length }, (_, k) => Array.from({ length: 200 }, (_, i) => sees(d, l, d.length + i, k)).some(Boolean));
      expect(keptIn(d, l)).toEqual(far);
    }
  });
  it("a window of w reaches (w - 1) tokens further with every layer", () => {
    for (const [window, layers] of [[4, 5], [8, 3], [12, 2]] as const) {
      const { hops } = traceFact({ ...BASE, window, layers }, 0);
      expect(hops.at(-1)!.filter((h) => h < Infinity).length - 1).toBe(layers * (window - 1));
    }
  });
});

describe("the way of a fact", () => {
  it("only uses looks that the mask allows, and as many as counted", () => {
    for (const d of all) {
      const trace = traceFact(d, 8);
      const way = wayToLast(trace);
      if (!way) {
        expect(trace.hops.at(-1)!.at(-1)).toBe(Infinity);
        continue;
      }
      expect([way[0], way.at(-1), way.length]).toEqual([8, d.length - 1, d.layers + 1]);
      way.slice(1).forEach((to, l) => expect(sees(d, l, to, way[l]!)).toBe(true));
      expect(way.slice(1).filter((to, l) => to !== way[l]).length).toBe(trace.hops.at(-1)!.at(-1));
    }
  });
  it("leaves something exactly where the fact arrives", () => {
    for (const d of all) {
      const { hops, share } = traceFact(d, 8);
      hops.forEach((row, l) => row.forEach((h, i) => expect(share[l]![i]! > 0).toBe(h < Infinity)));
    }
  });
});

describe("what the lesson says", () => {
  const d = (patch: Partial<LongContextDesign>): LongContextDesign => ({ ...BASE, ...patch });
  it("1: the work grows with the square", () => expect([32, 64, 128].map((length) => totalLooks(d({ pattern: "full", length })))).toEqual([4224, 16640, 66048]));
  it("2: four layers are too few, eight just enough", () => {
    expect(traceFact(d({ layers: 4 }), 8).hops.at(-1)!.lastIndexOf(4) - 8).toBe(28);
    expect(atLast(d({ layers: 4 })).stops).toBe(Infinity);
    expect(atLast(d({ layers: 7 })).stops).toBe(Infinity);
    expect(atLast(d({})).stops).toBe(8);
    expect(looks(d({}))).toBeCloseTo(0.233, 3);
  });
  it("3: little is left after many stops", () => {
    expect(1 / atLast(d({})).share / 5.4e8).toBeCloseTo(1, 1);
    expect(atLast(d({ window: 16 }))).toMatchObject({ stops: 4, share: expect.closeTo(0.007, 3) });
    expect(atLast(d({ pattern: "full" }))).toMatchObject({ stops: 1, share: expect.closeTo(0.021, 3) });
  });
  it("4: spread, first tokens and marks", () => {
    const spread = d({ pattern: "spread", window: 4 });
    expect(atLast(spread).stops).toBe(4);
    expect(looks(spread)).toBeCloseTo(0.112, 3);
    expect(nearestSeen(spread)).toBe(1);
    expect(atLast(d({ layers: 4, shared: "first" })).stops).toBe(Infinity);
    expect(atLast(d({ layers: 4, shared: "first" }), 2).stops).toBe(1);
    expect(atLast(d({ layers: 4, shared: "marks" })).stops).toBe(2);
    expect(kept(d({ layers: 4, shared: "marks" }))).toBe(1);
  });
  it("5: a few full layers", () => {
    const [short, long] = [64, 128].map((length) => d({ pattern: "mixed", window: 16, length })) as [LongContextDesign, LongContextDesign];
    expect(atLast(short).stops).toBe(1);
    expect(atLast(long).stops).toBe(1);
    expect(looks(short)).toBeCloseTo(0.576, 3);
    expect(looks(long)).toBeCloseTo(0.425, 3);
    expect((2 * looksIn(long, 3)) / totalLooks(long)).toBeGreaterThan(0.5);
  });
  it("on paper", () => expect([longCacheGiB(131072, 32, 0, 0), longCacheGiB(131072, 8, 24, 4096), longCacheGiB(131072, 0, 32, 4096)]).toEqual([16, 4.375, 0.5]));
});

describe("the challenge", () => {
  const goals = (patch: Partial<LongContextDesign>) => {
    const d = { ...BASE, pattern: "mixed" as LongPattern, ...patch, length: 128 };
    return [fewestDirectLooks(d) >= 2, nearestSeen(d) >= 8, looks(d) <= 0.35, kept(d) <= 0.3, d.layers <= 8];
  };
  const met = (patch: Partial<LongContextDesign>) => goals(patch).filter(Boolean).length;
  it("opens with 2 of 5 goals", () => expect(met({ pattern: "window", window: 4, layers: 12 })).toBe(2));
  it("can be met", () => expect(met({})).toBe(5));
  it.each([{ pattern: "full" }, { pattern: "window" }, { pattern: "spread" }, { window: 4 }, { window: 12 }, { every: 2 }, { every: 6 }, { shared: "first" }, { shared: "marks" }, { layers: 4 }, { layers: 12 }] as Partial<LongContextDesign>[])("fails with %o", (patch) => expect(met(patch)).toBeLessThan(5));
  it("cannot be met with the lesson's examples", () => expect(met({ window: 16 })).toBeLessThan(5));
  it("needs two looks because one full layer gives one", () => expect(directLooks({ ...BASE, pattern: "mixed", layers: 4 }, 0)).toBe(1));
});
