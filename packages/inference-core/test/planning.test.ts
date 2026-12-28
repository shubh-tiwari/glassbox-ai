import { describe, expect, it } from "vitest";
import raw from "../../../practice/44-planning/expected.json";
import { bestOrder, distances, ERRANDS, makeErrands, makeTown, roadKey, runDays, seededRandom, tallyPlanning, wayTo, type Errand, type PlanningDesign, type PlanningTask, type Way } from "../src/index.js";

const OPEN: PlanningDesign = { way: "steps", check: "none", notes: false };
const TASK: PlanningTask = { errands: 6, closed: 6, slip: 0.1 };
const GOOD: PlanningDesign = { way: "surprise", check: "receipt", notes: true };
const WAYS: Way[] = ["steps", "once", "surprise", "always"];
const quiet = (errands: number, closed = 0, slip = 0): PlanningTask => ({ errands, closed, slip });

const dayOf = (seed: number) => {
  const { town, days } = runDays(OPEN, TASK, seed);
  const pairs = (roads: ReadonlySet<string>) => [...roads].map((r) => r.split("-").map(Number));
  return { seed, home: town.home, roads: pairs(town.roads), closed: pairs(town.closed), stops: days[0]!.errands.map((e) => e.place), best: days[0]!.best };
};

describe("practice/44-planning/expected.json matches inference-core", () => {
  it.each(raw.days.map((d) => d.seed))("town %i", (seed) => expect(raw.days.find((d) => d.seed === seed)).toEqual(dayOf(seed)));
});

describe("the town and the routes", () => {
  it("can always be crossed, whatever is closed", () => {
    for (let seed = 0; seed < 20; seed++) {
      const town = makeTown(8, seed);
      expect(town.closed.size).toBe(8);
      for (const road of town.closed) expect(town.roads.has(road)).toBe(true);
      expect(Math.max(...distances(town, 0, town.closed))).toBeLessThan(Infinity);
    }
  });
  it("shows a way that uses open roads and is as short as the distance", () => {
    const town = makeTown(6, 3);
    const way = wayTo(town, 0, 53, town.closed);
    expect(way.length - 1).toBe(distances(town, 0, town.closed)[53]);
    for (let i = 1; i < way.length; i++) {
      const road = roadKey(way[i - 1]!, way[i]!);
      expect(town.roads.has(road) && !town.closed.has(road)).toBe(true);
    }
  });
  it("finds the best order, compared with trying all of them", () => {
    const orders = (left: number[]): number[][] => (left.length ? left.flatMap((e) => orders(left.filter((x) => x !== e)).map((o) => [e, ...o])) : [[]]);
    for (let seed = 0; seed < 8; seed++) {
      const town = makeTown(4, seed);
      const errands: Errand[] = makeErrands(town, 5, seededRandom(seed));
      const all = [0, 1, 2, 3, 4];
      const length = (order: number[]) => {
        const places = [town.home, ...order.map((e) => errands[e]!.place), town.home];
        return places.slice(1).reduce((s, p, i) => s + distances(town, places[i]!, town.closed)[p]!, 0);
      };
      const allowed = orders(all).filter((o) => o.every((e, i) => errands[e]!.after === null || o.indexOf(errands[e]!.after!) < i));
      expect(allowed).toHaveLength(30);
      const found = bestOrder(town, errands, town.home, all, town.closed);
      expect(found.length).toBe(Math.min(...allowed.map(length)));
      expect(length(found.order)).toBe(found.length);
    }
  });
});

describe("a day", () => {
  it("walks only on open roads, ends at home and adds up", () => {
    for (const way of WAYS)
      for (const check of ["none", "home", "stop", "receipt"] as const)
        for (let seed = 0; seed < 6; seed++) {
          const { town, days } = runDays({ way, check, notes: true }, TASK, seed);
          for (const day of days) {
            let at = town.home;
            let walked = 0;
            const done: number[] = [];
            for (const { event: e } of day.steps) {
              if (e.kind === "walk") {
                expect(e.from).toBe(at);
                expect(town.roads.has(roadKey(e.from, e.to)) && !town.closed.has(roadKey(e.from, e.to))).toBe(true);
                at = e.to;
                walked++;
              }
              if (e.kind === "pick") {
                expect(at).toBe(day.errands[e.errand]!.place);
                const needs = day.errands[e.errand]!.after;
                if (needs !== null) expect(done).toContain(needs);
                done.push(e.errand);
              }
            }
            expect([at, walked]).toEqual([town.home, day.walked]);
            if (way !== "once") {
              expect(day.result).not.toContain("missing");
              expect(day.walked).toBeGreaterThanOrEqual(day.best);
            }
          }
        }
  });
  it("carries notes to the next day only if it takes notes", () => {
    const { days } = runDays(GOOD, TASK, 5);
    expect(days[1]!.knew).toEqual(days[0]!.knows);
    expect(runDays({ ...GOOD, notes: false }, TASK, 5).days[1]!.knew.size).toBe(0);
  });
  it("has a name for every errand", () => expect(ERRANDS).toHaveLength(8));
});

describe("what the lesson says", () => {
  const say = (d: Partial<PlanningDesign>, t: PlanningTask) => {
    const r = tallyPlanning({ ...OPEN, ...d }, t);
    return [Math.round(r.right * 100), ((r.walk - 1) * 100).toFixed(0), Math.round(r.tokens)];
  };
  it("1: looking ahead", () => expect([say({}, quiet(6)), say({ way: "once" }, quiet(6)), say({}, quiet(2)), say({ way: "once" }, quiet(2))]).toEqual([[100, "9", 3000], [100, "0", 1800], [100, "0", 1000], [100, "0", 1400]]));
  it("2 and 3: closed roads", () => {
    expect(say({ way: "once" }, quiet(6, 4))[0]).toBe(16);
    expect([say({ way: "surprise" }, quiet(6, 4)), say({ way: "always" }, quiet(6, 4))]).toEqual([[100, "7", 3713], [100, "7", 9713]]);
  });
  it("4: who checks", () => {
    const check = (c: PlanningDesign["check"]) => say({ way: "surprise", check: c }, quiet(6, 0, 0.1)).slice(0, 2);
    expect([check("none"), check("home"), check("stop"), check("receipt")]).toEqual([[58, "0"], [70, "24"], [74, "0"], [100, "0"]]);
  });
  it("5: notes", () => expect([say({ way: "surprise" }, quiet(6, 6)), say({ way: "surprise", notes: true }, quiet(6, 6))]).toEqual([[100, "10", 4900], [100, "5", 3447]]));
});

describe("the challenge", () => {
  const passes = (d: PlanningDesign, seed = 100) => {
    const r = tallyPlanning(d, TASK, 60, seed);
    return r.right >= 0.99 && r.walk <= 1.06 && r.tokens <= 4200;
  };
  it("passes, also in other towns", () => expect([100, 1000, 2000, 3000].map((s) => passes(GOOD, s))).toEqual([true, true, true, true]));
  it.each([{ way: "steps" }, { way: "once" }, { way: "always" }, { check: "none" }, { check: "home" }, { check: "stop" }, { notes: false }] as Partial<PlanningDesign>[])("fails with %o", (patch) => expect(passes({ ...GOOD, ...patch })).toBe(false));
});
