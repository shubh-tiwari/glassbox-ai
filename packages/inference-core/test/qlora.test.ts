import { describe, expect, it } from "vitest";
import raw from "../../../practice/26-qlora/expected.json";
import { BASE_LEVELS, blockScales, GiB, MODEL_PRESETS, NF4_LEVELS, relativeGap, storedBits, storeWeights, transformerParams, TUNE, tuneAdapter, tuneMemory, tuneProblem, type BaseFormat, type BaseStorage, type LoraTarget } from "../src/index.js";

const ALL: readonly LoraTarget[] = ["q", "k", "v", "o"];
const storage = (patch: Partial<BaseStorage> = {}): BaseStorage => ({ format: "nf4", block: 64, double: false, ...patch });
const plain = tuneProblem(1, false);
const huge = tuneProblem(1, true);
const moved = (patch: Partial<BaseStorage>, problem = plain) => relativeGap(storeWeights(problem.base[0], storage(patch)), problem.base[0]);
const after = (patch: Partial<BaseStorage>, rank = 2, problem = plain) => tuneAdapter(problem, storage(patch), rank).errors.at(-1)!;

describe("practice/26-qlora/expected.json matches inference-core", () => {
  it("levels", () => expect(NF4_LEVELS).toEqual(raw.nf4_levels));
  it.each(raw.stored)("stored in blocks of $block, double $double", (c) => {
    storeWeights(raw.weights, storage(c)).forEach((w, i) => expect(w).toBeCloseTo(c.weights[i]!, 9));
  });
  it.each(raw.bits)("bits, block $block, double $double", (c) => expect(storedBits(storage(c))).toBeCloseTo(c.bits, 9));
  it.each(raw.memory)("memory: $name", (c) => {
    const model = MODEL_PRESETS[c.name.startsWith("8B") ? "llama3-8b" : "llama2-70b"];
    const got = tuneMemory(model, storage(c), c.name.startsWith("8B") ? 16 : 32, ALL);
    expect(got.trainable).toBe(c.trainable);
    expect(transformerParams(model).total).toBe(c.quantized + c.kept);
    expect(got.total / GiB).toBeCloseTo(c.gib, 6);
  });
});

describe("storing weights", () => {
  it("keeps the largest weight of every block, and moves the rest by at most half a gap", () => {
    const weights = plain.base[0];
    for (const format of ["int8", "even4", "nf4"] as const) {
      const levels = BASE_LEVELS[format];
      const widest = Math.max(...levels.slice(1).map((v, i) => v - levels[i]!));
      const scales = blockScales(weights, storage({ format }));
      storeWeights(weights, storage({ format })).forEach((w, i) => expect(Math.abs(w - weights[i]!)).toBeLessThanOrEqual((widest / 2) * scales[Math.floor(i / 64)]! + 1e-12));
    }
  });
  it("leaves 16-bit weights and zeros alone", () => {
    expect(storeWeights(plain.base[0], storage({ format: "float16" }))).toEqual(plain.base[0]);
    expect(storeWeights([0, 0, 0], storage({ double: true }))).toEqual([0, 0, 0]);
  });
  it("costs what the paper says: 0.5 bits for scales, or 0.127", () => {
    expect(storedBits(storage())).toBe(4.5);
    expect(storedBits(storage({ double: true }))).toBeCloseTo(4.127, 3);
  });
});

describe("training on top", () => {
  it("gets closer with every one of the first steps", () => {
    const run = tuneAdapter(plain, storage(), 2, 1, 30);
    run.errors.slice(1).forEach((e, i) => expect(e).toBeLessThan(run.errors[i]!));
  });
  it("starts from the stored model and never changes it", () => {
    const run = tuneAdapter(plain, storage(), 2);
    expect(run.adapters[0]!.flat().every((x) => x === 0)).toBe(true);
    expect(run.stored[0]).toEqual(storeWeights(plain.base[0], storage()));
    expect(run.adapters).toHaveLength(TUNE.steps / run.every + 1);
  });
});

describe("what the lesson says", () => {
  it("NF4 beats even levels at the same size", () => {
    expect(moved({ format: "even4" })).toBeCloseTo(0.109, 3);
    expect(moved({})).toBeCloseTo(0.097, 3);
    expect(moved({ format: "int8" })).toBeCloseTo(0.006, 3);
  });
  it("small blocks contain a huge weight", () => {
    expect(moved({ block: 256 }, huge)).toBeCloseTo(0.213, 3);
    expect(moved({}, huge)).toBeCloseTo(0.12, 3);
    expect(moved({ block: 16 }, huge)).toBeCloseTo(0.08, 3);
  });
  it("a wider adapter repairs more of the rounding", () => {
    expect(after({ format: "float16" })).toBeLessThan(0.01);
    expect(after({})).toBeCloseTo(0.084, 3);
    expect(after({}, 4)).toBeCloseTo(0.048, 3);
  });
  it("exactly one design passes the challenge: the paper's", () => {
    const passes: string[] = [];
    for (const format of Object.keys(BASE_LEVELS) as BaseFormat[])
      for (const block of [16, 32, 64, 128, 256])
        for (const double of [false, true])
          for (const rank of [1, 2, 3, 4]) {
            const s = { format, block, double };
            if (tuneMemory(MODEL_PRESETS["llama2-70b"], s, rank * 8, ALL).total / GiB > 36) continue;
            const run = tuneAdapter(huge, s, rank);
            if (run.damage <= 0.16 && run.errors.at(-1)! <= 0.055) passes.push(`${format} ${block} ${double} ${rank}`);
          }
    expect(passes).toEqual(["nf4 64 true 4"]);
  }, 30_000); // tries every design, which takes a while on a busy computer
});
