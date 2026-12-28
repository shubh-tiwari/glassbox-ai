import { describe, expect, it } from "vitest";
import raw from "../../../practice/46-forgetting/expected.json";
import {
  baseNet,
  draw,
  finetune,
  FORGET_WEIGHTS,
  importance,
  judgeAll,
  layerOf,
  meanForgetting,
  mixed,
  oldScore,
  pullCost,
  scores,
  slopes,
  WEIGHTS_TRAINED,
  type ForgetDesign,
} from "../src/index.js";

const PLAIN: ForgetDesign = { rate: 0.01, steps: 300, replay: 0, pull: "none", strength: 1, trained: "all", mix: 1 };
const GOOD: ForgetDesign = { ...PLAIN, replay: 6, pull: "important" };
const last = (a: Float64Array) => a.slice(FORGET_WEIGHTS - WEIGHTS_TRAINED.last);
const close = (a: ArrayLike<number>, b: readonly number[]) => Array.from(a).forEach((v, i) => expect(v).toBeCloseTo(b[i]!, 8));

describe("practice/46-forgetting/expected.json matches inference-core", () => {
  it("has the slopes, weights and importance of network 0", () => {
    raw.xs.forEach((x, i) => close(last(slopes(baseNet(0), x)), raw.slopes[i]!));
    close(last(baseNet(0)), raw.start);
    close(last(importance(0)), raw.matters);
    close(last(finetune(PLAIN, 0, 1).final), raw.trained);
  });
  it("has the pull, the mix and the forgetting", () => {
    expect(pullCost(raw.trained, raw.start, raw.matters, raw.strength)).toBeCloseTo(raw.cost, 8);
    close(mixed(Float64Array.from(raw.start), Float64Array.from(raw.trained), raw.mix), raw.mixed);
    expect(meanForgetting(raw.table)).toBeCloseTo(raw.forgetting, 10);
    expect(raw.forgetting).toBeCloseTo((0.5 + 0.04 + 0.4) / 3, 10);
  });
});

describe("the network", () => {
  it("has slopes that match small changes", () => {
    const w = Float64Array.from(baseNet(1));
    const g = slopes(w, 0.3);
    for (let i = 0; i < FORGET_WEIGHTS; i += 7) {
      const at = w[i]!;
      w[i] = at + 1e-6;
      const up = draw(w, 0.3);
      w[i] = at - 1e-6;
      expect(g[i]).toBeCloseTo((up - draw(w, 0.3)) / 2e-6, 5);
      w[i] = at;
    }
  });
  it.each([0, 3, 6, 9])("network %i knows the old parts perfectly, and not the new one", (seed) => {
    const s = scores(baseNet(seed));
    expect(oldScore(s)).toBe(1);
    expect(s[3]).toBeLessThan(0.5);
  });
  it("only changes the weights that may change", () => {
    const changed = (d: Partial<ForgetDesign>) => {
      const run = finetune({ ...PLAIN, steps: 100, ...d }, 2);
      return new Set([...run.final].flatMap((v, i) => (v !== run.base[i] ? [layerOf(i)] : [])));
    };
    expect(changed({})).toEqual(new Set([0, 1, 2]));
    expect(changed({ trained: "last" })).toEqual(new Set([2]));
    expect(changed({ trained: "addon" })).toEqual(new Set([1]));
  });
  it("adds a matrix of rank 1 as the add-on", () => {
    const run = finetune({ ...PLAIN, steps: 100, trained: "addon" }, 2);
    const d = (j: number, i: number) => run.final[32 + j * 16 + i]! - run.base[32 + j * 16 + i]!;
    for (let j = 1; j < 16; j++) expect(d(0, 0) * d(j, 5)).toBeCloseTo(d(0, 5) * d(j, 0), 10);
  });
  it("starts from the old weights, ends at the trained ones, and mixes them", () => {
    const run = finetune({ ...PLAIN, mix: 0.5 }, 1);
    expect(run.nets).toHaveLength(61);
    expect(run.nets[0]).toEqual(run.base);
    expect(run.final[40]).toBeCloseTo((run.base[40]! + run.nets[60]![40]!) / 2, 12);
  });
});

describe("what the lesson says", () => {
  const say = (d: Partial<ForgetDesign>) => {
    const r = judgeAll({ ...PLAIN, ...d });
    return [Math.round(r.old * 100), Math.round(r.fresh * 100)];
  };
  it("1: forgetting", () => expect([say({}), say({ steps: 100 })[0]]).toEqual([[20, 100], 11]));
  it("2: small steps", () => expect([say({ rate: 0.001 }), say({ rate: 0.001, steps: 1000 })]).toEqual([[13, 49], [20, 100]]));
  it("3: old examples", () => expect([say({ replay: 3 }), say({ replay: 12 })]).toEqual([[59, 100], [100, 100]]));
  it("4: the pull", () => expect([say({ pull: "alike" }), say({ pull: "important" })]).toEqual([[14, 45], [38, 99]]));
  it("5: shortcuts", () => expect([say({ trained: "last" }), say({ mix: 0.5 })]).toEqual([[11, 26], [33, 34]]));
});

describe("the challenge", () => {
  const passes = (d: Partial<ForgetDesign>, from = 0) => {
    const r = judgeAll({ ...GOOD, ...d }, from);
    return r.old >= 0.94 && r.fresh >= 0.95;
  };
  it.each([0, 12, 24])("passes with the networks from %i on", (from) => expect(passes({}, from)).toBe(true));
  it.each([
    { pull: "none" }, { pull: "alike" }, { replay: 0 }, { replay: 3 }, { steps: 100 }, { rate: 0.001 }, { rate: 0.003 }, { trained: "last" }, { trained: "addon" }, { mix: 0.9 }, { strength: 10 },
  ] as Partial<ForgetDesign>[])("fails with %o", (patch) => expect(passes(patch)).toBe(false));
});
