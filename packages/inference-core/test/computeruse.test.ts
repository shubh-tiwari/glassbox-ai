import { describe, expect, it } from "vitest";
import raw from "../../../practice/49-computer-use/expected.json";
import { aimError, boxesOf, FIELDS, hitChance, readsChance, runComputer, screenTokens, tallyComputer, WANTED, wrongFields, type ComputerDesign, type ComputerWorld, type ScreenState } from "../src/index.js";

const OPEN: ComputerDesign = { sees: "picture", width: 1280, look: "new", wait: "no", zoom: false, ask: false };
const GOOD: ComputerDesign = { sees: "picture", width: 480, look: "always", wait: "still", zoom: true, ask: false };
const WORLD: ComputerWorld = { slow: 2.5, popup: 0.35 };
const CALM: ComputerWorld = { slow: 1, popup: 0 };
const POPS: ComputerWorld = { slow: 1, popup: 1 };
const SLOW: ComputerWorld = { slow: 4, popup: 0 };

const FORM: ScreenState = { page: "form", values: { amount: "", category: "", day: 0, ticked: false }, open: "category", focus: false, banner: true, popup: true };
const under = (x: number, y: number) => [...boxesOf(FORM)].reverse().find((b) => x >= b.x && x < b.x + b.w && y >= b.y && y < b.y + b.h)?.id ?? null;

describe("practice/49-computer-use/expected.json matches inference-core", () => {
  it("chances", () => {
    expect(raw.chances.length).toBeGreaterThan(5);
    for (const c of raw.chances) expect(hitChance(c.w, c.h, c.error)).toBeCloseTo(c.chance, 10);
  });
  it("elements and clicks", () => {
    expect(raw.elements).toEqual(boxesOf(FORM).map(({ id, x, y, w, h }) => ({ id, x, y, w, h })));
    expect(new Set(raw.clicks.map((c) => c.hit)).size).toBeGreaterThan(5);
    for (const c of raw.clicks) expect(under(c.x, c.y)).toBe(c.hit);
  });
});

describe("the model", () => {
  it("knows the size of a picture and the aim in it", () => {
    expect([480, 800, 1280].map(screenTokens)).toEqual([173, 480, 1229]);
    expect(aimError(640)).toBe(8);
    expect(hitChance(16, 16, 0)).toBe(1);
    expect(hitChance(16, 16, aimError(480))).toBeCloseTo(0.2989, 4);
    expect(readsChance(1280)).toBe(1);
  });
  it("adds up: steps follow each other, tokens sum, and the result is what is on the screen", () => {
    for (const look of ["new", "always"] as const)
      for (const sees of ["picture", "list", "both"] as const)
        for (let seed = 0; seed < 25; seed++) {
          const run = runComputer({ ...OPEN, width: 480, look, sees, wait: "still", zoom: seed % 2 === 0 }, WORLD, seed);
          let t = 0;
          for (const s of run.steps) {
            expect(s.from).toBeGreaterThanOrEqual(t - 1e-9);
            expect(s.to).toBeGreaterThanOrEqual(s.from);
            t = s.to;
          }
          expect(run.seconds).toBeCloseTo(t, 9);
          expect(run.steps.reduce((n, s) => n + ("tokens" in s ? s.tokens : 0), 0)).toBe(run.tokens);
          const last = run.screens.at(-1)!.state;
          expect(run.outcome).toBe(last.page !== "sent" ? "stuck" : wrongFields(last.values).length ? "wrong" : "right");
          if (sees === "list") expect(run.outcome).toBe("stuck");
        }
  });
  it("never types into nothing, and only the wanted values count as right", () => {
    expect(wrongFields(WANTED)).toEqual([]);
    expect(wrongFields({ ...WANTED, day: 15, ticked: false })).toEqual(["day", "ticked"]);
    for (let seed = 0; seed < 60; seed++) {
      const run = runComputer({ ...OPEN, look: "always" }, WORLD, seed);
      if (run.outcome === "right") for (const f of FIELDS) expect(run.values[f]).toBe(WANTED[f]);
    }
  });
});

describe("what the lesson says", () => {
  const say = (d: Partial<ComputerDesign>, w: ComputerWorld) => {
    const r = tallyComputer({ ...OPEN, wait: "still", ...d }, w);
    return [Math.round(r.right * 100), Math.round(r.seconds), Math.round(r.tokens)];
  };
  it("1: size of the picture", () => expect([480, 800, 1280].map((width) => say({ width }, CALM))).toEqual([[26, 18, 1637], [65, 17, 2965], [92, 19, 6426]]));
  it("2: close-ups", () => expect(say({ width: 480, zoom: true }, CALM)).toEqual([100, 22, 2555]));
  it("3: looking again", () => expect([say({ width: 800 }, POPS), say({ width: 800, look: "always" }, POPS), say({ width: 800, ask: true }, POPS)]).toEqual([[49, 20, 3303], [100, 34, 8075], [83, 43, 3843]]));
  it("4: waiting", () => expect((["no", "fixed", "still"] as const).map((wait) => say({ look: "always", wait }, SLOW))).toEqual([[100, 31, 17500], [100, 39, 13523], [100, 31, 13459]]));
  it("5: the list", () => expect([say({ width: 800, sees: "list" }, CALM)[0], say({ width: 800, sees: "both" }, CALM)]).toEqual([0, [95, 19, 7072]]));
});

describe("the challenge", () => {
  const passes = (d: ComputerDesign, seed = 1000) => {
    const r = tallyComputer(d, WORLD, 300, seed);
    return r.right >= 0.98 && r.seconds <= 38 && r.tokens <= 5000;
  };
  it("passes, also with other runs", () => expect([1000, 2000, 3000, 4000, 5000].map((s) => passes(GOOD, s))).toEqual([true, true, true, true, true]));
  it.each([{ sees: "list" }, { sees: "both" }, { width: 800 }, { look: "new" }, { wait: "no" }, { wait: "fixed" }, { zoom: false }, { ask: true }] as Partial<ComputerDesign>[])("fails with %o", (patch) => expect(passes({ ...GOOD, ...patch })).toBe(false));
});
