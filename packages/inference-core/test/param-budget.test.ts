import { describe, expect, it } from "vitest";
import raw from "../../../practice/18-parameter-budget/expected.json";
import { LLAMA_STYLE, MODEL_PRESETS, PARAM_MODELS, paramBudget, transformerParams, widen } from "../src/index.js";

describe("parameter budget", () => {
  it.each(Object.values(PARAM_MODELS))("$name matches its released files exactly", ({ design, published }) => {
    // Files of a tied model may store the shared table twice.
    expect(paramBudget({ ...design, tied: false }).total).toBe(published);
  });

  it("matches practice/18-parameter-budget/expected.json", () => {
    Object.values(PARAM_MODELS).forEach(({ name, design }, i) => {
      const c = raw.models[i]!;
      expect(c.name).toBe(name);
      const { embedding, attention, mlp, small, output, used } = paramBudget(design);
      expect({ embedding, attention, mlp, small, output }).toEqual(c.parts);
      expect(used).toBe(c.used);
    });
  });

  it("agrees with transformerParams for a Llama-style model", () => {
    const m = MODEL_PRESETS["llama2-70b"];
    const design = { hidden: m.hiddenSize, layers: m.numLayers, heads: m.numHeads, kvHeads: m.numKvHeads, headDim: m.headDim, mlp: m.intermediateSize, vocab: m.vocabSize, tied: false, qkNorm: false, experts: 1, active: 1 };
    expect(paramBudget(design).total).toBe(transformerParams(m, LLAMA_STYLE).total);
  });

  it("twice the width makes four times the layer weights, twice the depth only two", () => {
    const m = PARAM_MODELS["llama3.1-8b"].design;
    const layers = (d: typeof m | ReturnType<typeof widen>) => paramBudget(d).attention + paramBudget(d).mlp;
    expect(layers(widen(m, 2)) / layers(m)).toBeCloseTo(4, 10);
    expect(layers({ ...m, layers: 64 }) / layers(m)).toBe(2);
  });
});
