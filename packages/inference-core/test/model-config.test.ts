import { describe, expect, it } from "vitest";
import type { ModelConfig } from "@glassbox/shared-types";
import { MODEL_PRESETS, attentionKind, validateModelConfig } from "../src/index.js";

const base: ModelConfig = MODEL_PRESETS["llama3-8b"];

describe("validateModelConfig", () => {
  it.each(Object.entries(MODEL_PRESETS))("preset %s is valid", (_id, preset) => {
    expect(validateModelConfig(preset).ok).toBe(true);
  });

  it("rejects numKvHeads that do not divide numHeads", () => {
    const r = validateModelConfig({ ...base, numKvHeads: 5 });
    expect(r.ok).toBe(false);
    if (!r.ok) expect(r.errors[0]?.field).toBe("numKvHeads");
  });

  it("rejects numKvHeads > numHeads", () => {
    const r = validateModelConfig({ ...base, numHeads: 8, numKvHeads: 16, hiddenSize: 1024 });
    expect(r.ok).toBe(false);
  });

  it("rejects out-of-range and non-integer values", () => {
    const r = validateModelConfig({ ...base, numLayers: 100, headDim: 96.5, vocabSize: 0, name: " " });
    expect(r.ok).toBe(false);
    if (!r.ok) {
      expect(r.errors.map((e) => e.field).sort()).toEqual(["headDim", "name", "numLayers", "vocabSize"]);
    }
  });

  it("warns (does not fail) when hiddenSize != numHeads × headDim", () => {
    const r = validateModelConfig({ ...base, hiddenSize: 3072 });
    expect(r.ok).toBe(true);
    expect(r.warnings).toHaveLength(1);
  });

  it("Falcon-7B shape's hidden size matches 71 × 64", () => {
    expect(validateModelConfig(MODEL_PRESETS["falcon-7b"]).warnings).toHaveLength(0);
  });
});

describe("attentionKind", () => {
  it("classifies MHA / GQA / MQA", () => {
    expect(attentionKind(32, 32)).toBe("MHA");
    expect(attentionKind(32, 8)).toBe("GQA");
    expect(attentionKind(71, 1)).toBe("MQA");
  });
});
