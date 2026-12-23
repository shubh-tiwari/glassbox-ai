import { describe, expect, it } from "vitest";
import { GiB, MODEL_PRESETS, transformerParams, weightBytes } from "../src/index.js";

describe("transformerParams — matches published model sizes exactly", () => {
  it("Llama-2-7B: 6,738,415,616", () => {
    const p = transformerParams(MODEL_PRESETS["llama2-7b"]);
    expect(p.attention.total).toBe(4 * 4096 * 4096); // q, k, v, o all 4096²
    expect(p.mlp).toBe(3 * 4096 * 11008);
    expect(p.perLayer).toBe(202_383_360);
    expect(p.embedding).toBe(32000 * 4096);
    expect(p.total).toBe(6_738_415_616);
  });

  it("Llama-3-8B (GQA: k and v project to 8 × 128): 8,030,261,248", () => {
    const p = transformerParams(MODEL_PRESETS["llama3-8b"]);
    expect(p.attention.k).toBe(4096 * 1024);
    expect(p.attention.total).toBe(41_943_040);
    expect(p.total).toBe(8_030_261_248);
  });

  it("Llama-2-70B: 68,976,648,192", () => {
    expect(transformerParams(MODEL_PRESETS["llama2-70b"]).total).toBe(68_976_648_192);
  });

  it("parts add up, and the MLP is about two thirds of a block", () => {
    const p = transformerParams(MODEL_PRESETS["llama2-7b"]);
    expect(p.embedding + p.allLayers + p.finalNorm + p.lmHead).toBe(p.total);
    expect(p.mlp / p.perLayer).toBeCloseTo(0.668, 3);
  });

  it("tied embeddings drop the output matrix; a 2-matrix MLP is two thirds of SwiGLU", () => {
    const m = MODEL_PRESETS["llama2-7b"];
    const tied = transformerParams(m, { mlpMatrices: 3, tiedEmbeddings: true });
    expect(tied.lmHead).toBe(0);
    expect(transformerParams(m).total - tied.total).toBe(32000 * 4096);
    expect(transformerParams(m, { mlpMatrices: 2, tiedEmbeddings: false }).mlp).toBe(2 * 4096 * 11008);
  });

  it("rejects malformed shapes", () => {
    expect(() => transformerParams({ ...MODEL_PRESETS["llama2-7b"], hiddenSize: 0 })).toThrow(RangeError);
  });
});

describe("weightBytes", () => {
  it("Llama-2-7B at FP16 is about 12.55 GiB", () => {
    expect(weightBytes(6_738_415_616, "FP16")).toBe(13_476_831_232);
    expect(weightBytes(6_738_415_616, "FP16") / GiB).toBeCloseTo(12.55, 2);
  });
  it("FP32 doubles FP16; INT4 is nominal half a byte per weight", () => {
    expect(weightBytes(1000, "FP32")).toBe(4000);
    expect(weightBytes(1000, "INT4")).toBe(500);
  });
});
