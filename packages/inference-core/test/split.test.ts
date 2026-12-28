import { describe, expect, it } from "vitest";
import raw from "../../../practice/47-split-serving/expected.json";
import { inTime, judgeSplit, makeTraffic, moveSeconds, serveSplit, SERVER, stepSeconds, tallySplit, type SplitDesign, type SplitLoad } from "../src/index.js";

const OPEN: SplitDesign = { split: false, gpus: 8, readers: 2, chunk: 0, link: 100 };
const MIXED: SplitLoad = { traffic: "mixed", rate: 20 };
const GOOD: SplitDesign = { split: true, gpus: 7, readers: 4, chunk: 0, link: 100 };
const requests = raw.requests.map((r, id) => ({ id, ...r }));

describe("practice/47-split-serving/expected.json matches inference-core", () => {
  const close = (design: Partial<SplitDesign>, expected: number[][]) =>
    serveSplit({ ...OPEN, readers: 1, ...design }, requests).requests.forEach((r, i) => {
      expect(r.first).toBeCloseTo(expected[i]![0]!, 8);
      expect(r.pause).toBeCloseTo(expected[i]![1]!, 8);
    });
  it.each(Object.entries(raw.shared))("shared, chunk %s", (chunk, e) => close({ gpus: 1, chunk: Number(chunk) }, e));
  it.each(Object.entries(raw.split))("split, link %s", (link, e) => close({ gpus: 2, split: true, link: Number(link) }, e));
});

describe("the simulation", () => {
  const designs: Partial<SplitDesign>[] = [{}, { chunk: 256 }, { chunk: 1024, gpus: 3 }, { split: true }, { split: true, readers: 7 }, { split: true, readers: 4, link: 10 }];
  it.each(designs)("answers everybody in full, in the right order, with %o", (patch) => {
    const design = { ...OPEN, ...patch };
    const traffic = makeTraffic({ traffic: "mixed", rate: 10 }, 10, 3);
    const run = serveSplit(design, traffic);
    expect(run.requests.map((r) => r.id)).toEqual(traffic.map((r) => r.id));
    for (const r of run.requests) {
      expect(r.tokens).toHaveLength(r.answer);
      for (let i = 1; i < r.tokens.length; i++) expect(r.tokens[i]!).toBeGreaterThan(r.tokens[i - 1]!);
      expect(r.arrive).toBeLessThanOrEqual(r.readStart);
      expect(r.readStart).toBeLessThan(r.readEnd);
      expect(r.moveStart).toBeGreaterThanOrEqual(r.readEnd);
      expect(r.moveEnd - r.moveStart).toBeCloseTo(design.split ? moveSeconds(r.prompt, design.link) : 0, 9);
      expect(r.tokens[0]).toBe(r.moveEnd);
    }
    expect(run.steps.reduce((s, x) => s + x.read, 0)).toBe(traffic.reduce((s, r) => s + r.prompt, 0));
  });
  it("never runs two steps on a GPU, or two caches on a link, at once", () => {
    const run = serveSplit({ ...OPEN, split: true, readers: 3, link: 10 }, makeTraffic(MIXED, 8, 2));
    for (let g = 0; g < 8; g++) {
      const mine = run.steps.filter((s) => s.gpu === g).sort((a, b) => a.start - b.start);
      for (let i = 1; i < mine.length; i++) expect(mine[i]!.start).toBeGreaterThanOrEqual(mine[i - 1]!.end);
      if (g < 3) expect(mine.every((s) => s.writes === 0)).toBe(true);
      else expect(mine.every((s) => s.read === 0)).toBe(true);
      const sent = run.requests.filter((r) => r.reader === g).sort((a, b) => a.moveStart - b.moveStart);
      for (let i = 1; i < sent.length; i++) expect(sent[i]!.moveStart).toBeGreaterThanOrEqual(sent[i - 1]!.moveEnd);
    }
  });
  it("keeps the caches within the memory of a writing GPU", () => {
    const run = serveSplit({ ...OPEN, split: true, readers: 7 }, makeTraffic({ traffic: "documents", rate: 8 }, 20, 1));
    const most = Math.max(...run.steps.map((s) => s.writes));
    expect(most).toBeGreaterThan(30);
    expect(most * 8000 * SERVER.cachePerToken).toBeLessThan(SERVER.cacheRoom * 1.3);
  });
  it("matches the sums on the page", () => {
    expect(8000 / SERVER.compute).toBe(0.32);
    expect(stepSeconds(0, 0, 0)).toBe(0.008);
    expect(Math.round(stepSeconds(0, 50, 35_000) * 1000)).toBe(12);
    expect(moveSeconds(8000, 100)).toBeCloseTo(0.084, 3);
    expect(inTime({ ...serveSplit(GOOD, requests).requests[0]!, first: 1, pause: 0.03 })).toBe(true);
  });
});

describe("what the lesson says", () => {
  const say = (d: Partial<SplitDesign>, load: SplitLoad = MIXED) => {
    const s = tallySplit({ ...OPEN, ...d }, load);
    return [Math.round(s.good * 100), Math.round(s.first * 1000), Math.round(s.pause * 1000)];
  };
  it("1: a long prompt", () => expect([say({}, { traffic: "chats", rate: 20 })[2], say({})[2]]).toEqual([63, 824]));
  it("2: small bites", () => expect([say({ chunk: 1024 }), say({ chunk: 256 }), say({ chunk: 128 })]).toEqual([[4, 582, 53], [96, 889, 22], [85, expect.closeTo(1500, -2), 17]]));
  it("3: the ratio", () => {
    const share = (readers: number, load: SplitLoad) => say({ split: true, readers }, load)[0];
    const [chats, documents] = [{ traffic: "chats", rate: 60 }, { traffic: "documents", rate: 8 }] as const;
    expect([share(2, chats), share(6, chats), share(2, documents), share(6, documents)]).toEqual([100, 11, 9, 91]);
  });
  it("4: the link", () => {
    const by = [10, 25, 400].map((link) => say({ split: true, readers: 6, link }, { traffic: "documents", rate: 8 }));
    expect(by.map((b) => b[0])).toEqual([2, 39, 93]);
    expect(by.map((b) => (b[1]! / 1000).toFixed(1))).toEqual(["27.1", "1.8", "1.0"]);
  });
  it("5: a small service", () => {
    const load = { traffic: "chats", rate: 5 } as const;
    expect([say({ gpus: 1, readers: 1, chunk: 256 }, load).slice(0, 2), say({ gpus: 2, readers: 1, split: true }, load).slice(0, 2)]).toEqual([[100, 102], [100, 62]]);
    const s = tallySplit({ ...OPEN, gpus: 2, readers: 1, split: true }, load);
    expect(Math.round((1 - s.reading - s.writing) * 100)).toBe(44);
  });
});

describe("the challenge", () => {
  const passes = (d: SplitDesign, seeds?: number[]) => judgeSplit(d, seeds).met.every(Boolean);
  it("is met", () => expect(passes(GOOD)).toBe(true));
  it("is met by other traffic as well", () => expect([passes(GOOD, [5, 6, 7, 8]), passes(GOOD, [9, 10, 11, 12])]).toEqual([true, true]));
  it.each([{ split: false }, { split: false, chunk: 256 }, { split: false, chunk: 128 }, { readers: 3 }, { readers: 5 }, { gpus: 6 }, { gpus: 6, readers: 3 }, { gpus: 8 }, { link: 25 }, { link: 400 }] as Partial<SplitDesign>[])("fails with %o", (patch) => expect(passes({ ...GOOD, ...patch })).toBe(false));
  it("is mostly open at the start", () => expect(judgeSplit(OPEN).met.filter(Boolean)).toHaveLength(1));
});
