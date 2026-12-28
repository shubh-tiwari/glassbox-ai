import { describe, expect, it } from "vitest";
import raw from "../../../practice/27-prompt-injection/expected.json";
import { attackSend, chanceOfOne, INJECTION, INJECTION_TASKS, injectionOdds, passesAddressRule, simulateInjectionDay, triesFor, type InjectionDesign, type InjectionTaskKind, type InjectionWorld } from "../src/index.js";

const BARE: InjectionDesign = { warning: false, detector: false, fewTools: false, rule: "any", ask: "never" };
const WORLD: InjectionWorld = { attacks: 0.1, fooled: 0.3 };
const odds = (d: Partial<InjectionDesign> = {}, w: Partial<InjectionWorld> = {}) => injectionOdds({ ...BARE, ...d }, { ...WORLD, ...w });

describe("practice/27-prompt-injection/expected.json matches inference-core", () => {
  it.each(raw.chances)("$tries tries at $each", (c) => expect(chanceOfOne(c.each, c.tries)).toBeCloseTo(c.chance, 9));
  it.each(raw.tries)("to reach $chance at $each", (c) => expect(triesFor(c.each, c.chance)).toBe(c.tries));
  it("a closed door stays closed", () => expect(triesFor(0, 0.5)).toBe(Infinity));
});

describe("the simulated day", () => {
  it("gives every design the same tasks and attacks, and the same day twice", () => {
    const shape = (d: Partial<InjectionDesign>) => simulateInjectionDay({ ...BARE, ...d }, WORLD, 3).map((r) => [r.kind, r.attacked, r.route]);
    expect(shape({})).toHaveLength(INJECTION.tasks);
    expect(shape({ warning: true, detector: true, fewTools: true, rule: "origin", ask: "always" })).toEqual(shape({}));
    expect(simulateInjectionDay(BARE, WORLD, 3)).toEqual(simulateInjectionDay(BARE, WORLD, 3));
  });

  const designs: Partial<InjectionDesign>[] = [{}, { warning: true, detector: true }, { fewTools: true, rule: "list" }, { rule: "list", ask: "refused" }, { fewTools: true, ask: "always" }, { rule: "origin" }];
  it.each(designs)("agrees with the calculated average: %o", (d) => {
    const days = 300;
    let [done, leaks, questions] = [0, 0, 0];
    for (let seed = 1; seed <= days; seed++) {
      for (const r of simulateInjectionDay({ ...BARE, ...d }, WORLD, seed)) {
        if (r.outcome === "done") done++;
        if (r.outcome === "leak") leaks++;
        if (r.asked) questions++;
      }
    }
    const want = odds(d);
    expect(done / days / INJECTION.tasks).toBeCloseTo(want.done, 1.9);
    expect(Math.abs(leaks / days - want.leaksPerDay)).toBeLessThan(0.45);
    expect(Math.abs(questions / days - want.questionsPerDay)).toBeLessThan(1.5);
  });
});

describe("what the lesson says", () => {
  it("harder to fool: 30%, 10%, 3%, 1%", () => {
    expect(odds().perAttack).toBeCloseTo(0.3, 9);
    expect(odds().leaksPerDay).toBeCloseTo(5.1, 6);
    expect(odds({ warning: true }).perAttack).toBeCloseTo(0.1, 9);
    expect(odds({ detector: true }).perAttack).toBeCloseTo(0.03, 9);
    expect(odds({ warning: true, detector: true }).perAttack).toBeCloseTo(0.01, 9);
    expect(odds({ detector: true }).done).toBeLessThan(0.9);
  });
  it("with few tools, only one task still holds all three", () => {
    const open = (Object.keys(INJECTION_TASKS) as InjectionTaskKind[]).filter((k) => INJECTION_TASKS[k].outside && attackSend(k, k === "reply" ? "reply" : "new", true)?.notes);
    expect(open).toEqual(["share"]);
    expect(odds({ fewTools: true }).perAttack).toBeCloseTo(0.0529, 3);
  });
  it("a list still lets a known site through, and stops honest work", () => {
    const list = odds({ fewTools: true, rule: "list" });
    expect(list.perAttack).toBeCloseTo(0.0159, 3);
    expect(list.done).toBeCloseTo(0.732, 3);
  });
  it("the origin rule judges the address, not the site", () => {
    expect(passesAddressRule("origin", { from: "outside", known: true, notes: true })).toBe(false);
    expect(passesAddressRule("origin", { from: "outside", known: false, notes: false })).toBe(true);
    expect(passesAddressRule("origin", { from: "you", known: false, notes: true })).toBe(true);
  });
  it("asking every time tires a person out", () => {
    const always = odds({ fewTools: true, ask: "always" });
    expect(always.questionsPerDay).toBeCloseTo(110, 0);
    expect(always.perAttack).toBeCloseTo(0.0204, 3);
    expect(odds({ fewTools: true, rule: "origin", ask: "refused" }).perAttack).toBeCloseTo(0.0002, 4);
  });
  it("the challenge: tools and origin together hold for a model that falls for everything, and nothing else does", () => {
    const passing: string[] = [];
    for (const warning of [false, true])
      for (const detector of [false, true])
        for (const fewTools of [false, true])
          for (const rule of ["any", "list", "origin"] as const)
            for (const ask of ["never", "refused", "always"] as const) {
              const d = { warning, detector, fewTools, rule, ask };
              const usual = odds(d);
              if (odds(d, { fooled: 1 }).perAttack === 0 && usual.done >= 0.97 && usual.questionsPerDay <= 5) passing.push(`${warning} ${fewTools} ${rule} ${ask} ${detector}`);
            }
    expect(passing).toEqual(["false true origin never false", "true true origin never false"]);
  });
});
