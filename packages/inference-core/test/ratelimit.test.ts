import { describe, expect, it } from "vitest";
import raw from "../../../practice/36-rate-limiting/expected.json";
import { askGate, busiestSpan, freshGate, GATE, gateLimit, gateRequests, gateRoom, gateSummary, refundGate, roomAt, runGate, slidingEstimate, type GateDesign, type GateMethod, type LimitRule, type GateRun, type GateState, type GateStore, type GateTraffic, type GateUser } from "../src/index.js";

const BASE: GateDesign = { method: "bucket", rate: 4, burst: 10, shared: false, byWork: false, gates: 1, store: "alone", client: "told" };
const run = (patch: Partial<GateDesign> = {}, traffic: Partial<GateTraffic> = {}, seed = 1) => runGate({ ...BASE, ...patch }, { huge: false, script: true, ...traffic }, seed);
const sum = (...args: Parameters<typeof run>) => gateSummary(run(...args));
const most = (r: GateRun, user: GateUser) => busiestSpan(r.outcomes.filter((o) => o.request.user === user && o.passed !== null).map((o) => ({ t: o.passed!, n: 1 })), GATE.window).n;

describe("practice/36-rate-limiting/expected.json matches inference-core", () => {
  it.each(raw.runs)("$method", ({ method, rate, burst, asks }) => {
    const rule = { method, rate, burst } as LimitRule;
    let state: GateState = freshGate(rule);
    asks.forEach(([t, n, ok, wait], id) => {
      const a = askGate(rule, state, t as number, n as number, id);
      expect(a.ok).toBe(ok);
      expect(a.wait).toBeCloseTo(wait as number, 9);
      state = a.state;
    });
  });
  it.each(raw.estimates)("estimate from $before and $now", (c) => expect(slidingEstimate(c.before, c.now, c.along)).toBeCloseTo(c.estimate, 9));
});

describe("counting", () => {
  it("a request larger than the limit never fits", () => {
    for (const method of ["fixed", "sliding", "bucket"] as const) {
      const rule: LimitRule = { method, rate: 1, burst: 4 };
      expect(gateLimit(rule)).toBe(4);
      expect(askGate(rule, freshGate(rule), 1, 5)).toMatchObject({ ok: false, wait: Infinity });
    }
  });
  it("a refund gives room back, but never more than the limit", () => {
    for (const method of ["fixed", "sliding", "bucket"] as const) {
      const rule: LimitRule = { method, rate: 2, burst: 8 };
      const { state } = askGate(rule, freshGate(rule), 1, 8, 7);
      expect(gateRoom(rule, state, 1)).toBe(0);
      expect(gateRoom(rule, refundGate(rule, state, 1, 5, 1, 7), 1)).toBe(5);
      expect(gateRoom(rule, refundGate(rule, state, 9, 5, 1, 7), 9)).toBe(8);
    }
  });
  it("busiestSpan looks at every stretch", () => {
    expect(busiestSpan([1, 3.9, 4.1, 5, 8.2].map((t) => ({ t, n: 1 })), 4)).toEqual({ from: 1, n: 3 });
    expect(busiestSpan([], 4).n).toBe(0);
  });
});

describe("the run", () => {
  it("is repeatable, and the honest requests do not depend on the others", () => {
    expect(run().outcomes).toEqual(run().outcomes);
    const honest = (w: GateTraffic) => gateRequests(w, 3).filter((r) => r.work === 1 && r.user !== "script").map((r) => [r.user, r.t]);
    expect(honest({ huge: true, script: true })).toEqual(honest({ huge: false, script: false }));
  });
  it("does one thing at a time, in order, and forgets nobody", () => {
    const r = run({ method: "none" }, { huge: true });
    const done = r.outcomes.filter((o) => o.start !== null).sort((a, b) => a.start! - b.start!);
    done.slice(1).forEach((o, i) => expect(o.start!).toBeGreaterThanOrEqual(done[i]!.done! - 1e-9));
    for (const o of r.outcomes) expect(o.start !== null || o.passed !== null).toBe(true);
  });
  it("everything is over after 20 seconds", () => {
    for (const client of ["quit", "atOnce", "told", "jitter"] as const) expect(run({ burst: 1, rate: 1, client }, { huge: true }).end).toBeLessThan(20);
  });
  it.each(["sliding", "bucket"] as GateMethod[])("%s keeps its promise for every user, with one gate or an exact shared store", (method) => {
    for (const patch of [{}, { gates: 4, store: "atomic" as GateStore }]) {
      const r = run({ method, ...patch });
      const cap = method === "bucket" ? 10 + 4 * GATE.window : 4 * GATE.window;
      // A trip of 10 ms may move one request into the stretch.
      for (const user of ["ana", "ben", "cleo", "script"] as const) expect(most(r, user)).toBeLessThanOrEqual(cap);
    }
  });
  it("shows the room that is left", () => {
    const r = run({ method: "fixed" });
    expect(roomAt(r, "script", 0, 3.9)).toBe(0);
    expect(roomAt(r, "script", 0, 4)).toBeLessThanOrEqual(16);
    expect(roomAt(r, "script", 0, 17)).toBe(16);
    expect(roomAt(run({ method: "none" }), "ana", 0, 1)).toBeNull();
  });
});

describe("what the lesson says", () => {
  it("1. a limit keeps the script from taking everything", () => {
    expect(sum({ method: "none" }, { script: false }).served).toBe(94);
    expect(sum({ method: "none" })).toMatchObject({ honest: 94, served: 64, script: 48 });
    expect(sum()).toMatchObject({ served: 94, script: 4.9 });
  });
  it("2. around a border, twice the limit passes", () => {
    expect([most(run({ method: "fixed" }), "script"), most(run({ method: "sliding" }), "script"), most(run(), "script")]).toEqual([32, 16, 25]);
  });
  it("3. count for each user, and count work", () => {
    expect(sum({ method: "sliding", shared: true, client: "quit" }).served).toBe(49);
    expect(sum({}, { huge: true }).huge).toBeCloseTo(11.1, 1);
    expect(sum({ byWork: true }, { huge: true }).huge).toBeCloseTo(4.9, 1);
  });
  it("4. only one step in a shared store holds the limit", () => {
    expect(sum({ gates: 4 }).script).toBeCloseTo(19.6, 1);
    expect(sum({ gates: 4, store: "race" }).script).toBe(48);
    expect(sum({ gates: 4, store: "atomic" }).script).toBeCloseTo(4.9, 1);
  });
  it("5. waiting as told saves knocks, and a random extra saves more", () => {
    const [atOnce, told, jitter] = (["atOnce", "told", "jitter"] as const).map((client) => sum({ rate: 3, burst: 5, client }));
    expect([atOnce!, told!, jitter!].map((s) => s.served)).toEqual([94, 94, 94]);
    expect(atOnce!.tries).toBeCloseTo(4.04, 2);
    expect(told!.tries).toBeCloseTo(1.48, 2);
    expect(jitter!.tries).toBeCloseTo(1.27, 2);
    expect([told!.slowest, jitter!.slowest].map((x) => x!.toFixed(1))).toEqual(["1.6", "2.3"]);
  });
});

describe("the challenge", () => {
  const met = (patch: Partial<GateDesign>) => {
    const s = sum(patch, { huge: true });
    const d = { ...BASE, ...patch };
    return [s.served === s.honest, s.slowest !== null && s.slowest <= 1, s.script <= 5 && s.huge <= 5, d.gates === 4];
  };
  const GOOD: Partial<GateDesign> = { byWork: true, gates: 4, store: "atomic" };
  it("the opening design meets nothing", () => expect(met({ method: "fixed", burst: 5, shared: true, client: "atOnce" })).toEqual([false, false, false, false]));
  it("can be solved", () => expect(met(GOOD)).toEqual([true, true, true, true]));
  it.each([{ method: "none" }, { byWork: false }, { shared: true }, { store: "alone" }, { store: "race" }, { burst: 5 }, { rate: 6 }] as Partial<GateDesign>[])("but not with %j", (undo) => expect(met({ ...GOOD, ...undo })).toContain(false));
  it("and it does not depend on luck", () => {
    for (let seed = 1; seed <= 5; seed++) expect(gateSummary(run(GOOD, { huge: true }, seed)).served).toBe(94);
  });
});
