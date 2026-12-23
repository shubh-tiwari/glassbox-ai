import { describe, expect, it } from "vitest";
import type { KvCacheConfig } from "@glassbox/shared-types";
import { GiB, KiB, MiB, estimateKvCache, validateKvCacheConfig, vectorStorage } from "../src/index.js";

const llama2_7b = { numLayers: 32, numKvHeads: 32, headDim: 128 } as const;
const llama3_8b = { numLayers: 32, numKvHeads: 8, headDim: 128 } as const;
const llama2_70b = { numLayers: 80, numKvHeads: 8, headDim: 128 } as const;

function cfg(partial: Partial<KvCacheConfig> & Pick<KvCacheConfig, "numLayers" | "numKvHeads" | "headDim">): KvCacheConfig {
  return { batchSize: 1, contextLength: 4096, precision: "FP16", ...partial };
}

describe("estimateKvCache — float formats (hand-calculated)", () => {
  it("Llama-2-7B shape, FP16: 2·32·32·128·2 = 524,288 B/token = 0.5 MiB", () => {
    const e = estimateKvCache(cfg(llama2_7b));
    expect(e.bytesPerVector).toBe(256); // 128 elements × 2 B
    expect(e.bytesPerTokenPerLayer).toBe(16_384); // 2 × 32 heads × 256
    expect(e.bytesPerToken).toBe(524_288);
    expect(e.bytesPerToken).toBe(0.5 * MiB);
    // 4096 tokens × 0.5 MiB = 2 GiB
    expect(e.totalBytes).toBe(2 * GiB);
    expect(e.bytesPerRequest).toBe(2 * GiB);
    expect(e.bytesPerLayer).toBe((2 * GiB) / 32);
  });

  it("Llama-3-8B shape (GQA, 8 KV heads), FP16: 128 KiB/token, 4× smaller than MHA", () => {
    const gqa = estimateKvCache(cfg(llama3_8b));
    expect(gqa.bytesPerToken).toBe(128 * KiB);
    const mha = estimateKvCache(cfg(llama2_7b));
    expect(mha.totalBytes / gqa.totalBytes).toBe(4);
  });

  it("Llama-2-70B shape, FP16, batch 8, ctx 4096: 2·80·8·4096·8·128·2 = 10,737,418,240 B", () => {
    const e = estimateKvCache(cfg({ ...llama2_70b, batchSize: 8 }));
    expect(e.bytesPerToken).toBe(327_680);
    expect(e.totalBytes).toBe(10_737_418_240);
    expect(e.totalBytes).toBe(10 * GiB);
  });

  it("MQA uses exactly 1/H_kv of MHA for the same shape", () => {
    const mha = estimateKvCache(cfg({ numLayers: 32, numKvHeads: 32, headDim: 64 }));
    const mqa = estimateKvCache(cfg({ numLayers: 32, numKvHeads: 1, headDim: 64 }));
    expect(mha.totalBytes).toBe(32 * mqa.totalBytes);
  });

  it("FP32 is 2× FP16; BF16 equals FP16; floats have no metadata or overhead", () => {
    const fp16 = estimateKvCache(cfg(llama3_8b));
    const fp32 = estimateKvCache(cfg({ ...llama3_8b, precision: "FP32" }));
    const bf16 = estimateKvCache(cfg({ ...llama3_8b, precision: "BF16" }));
    expect(fp32.totalBytes).toBe(2 * fp16.totalBytes);
    expect(bf16.totalBytes).toBe(fp16.totalBytes);
    for (const e of [fp16, fp32, bf16]) {
      expect(e.metadataBytes).toBe(0);
      expect(e.overheadRatio).toBe(0);
      expect(e.totalBytes).toBe(e.nominalBytes);
    }
  });

  it("scales linearly in batch size and context length", () => {
    const base = estimateKvCache(cfg({ ...llama3_8b, batchSize: 1, contextLength: 1024 }));
    const big = estimateKvCache(cfg({ ...llama3_8b, batchSize: 8, contextLength: 4096 }));
    expect(big.totalBytes).toBe(base.totalBytes * 8 * 4);
    expect(big.bytesPerToken).toBe(base.bytesPerToken);
  });

  it("totals are internally consistent", () => {
    const e = estimateKvCache(cfg({ ...llama2_70b, batchSize: 3, contextLength: 1000, precision: "INT4" }));
    const { batchSize: B, contextLength: S, numLayers: L } = e.config;
    expect(e.totalBytes).toBe(e.payloadBytes + e.metadataBytes);
    expect(e.totalBytes).toBe(e.bytesPerRequest * B);
    expect(e.totalBytes).toBe(e.bytesPerLayer * L);
    expect(e.bytesPerRequest).toBe(e.bytesPerToken * S);
  });
});

describe("estimateKvCache — quantized formats include metadata", () => {
  it("INT8 default: 128 B payload + one 2 B FP16 scale per head vector = 130 B", () => {
    const v = vectorStorage("INT8", 128);
    expect(v).toEqual({ payloadBytes: 128, metadataBytes: 2, totalBytes: 130 });

    const e = estimateKvCache(cfg({ ...llama2_7b, precision: "INT8" }));
    expect(e.bytesPerToken).toBe(2 * 32 * 32 * 130); // 266,240
    expect(e.nominalBytes).toBe(GiB); // half of FP16's 2 GiB
    expect(e.totalBytes).toBe(GiB * (130 / 128));
    expect(e.overheadRatio).toBeCloseTo(2 / 128, 12);
  });

  it("INT4 default: 64 B packed + 4 groups × (2 B scale + 2 B zero) = 80 B (25% over nominal)", () => {
    const v = vectorStorage("INT4", 128);
    expect(v).toEqual({ payloadBytes: 64, metadataBytes: 16, totalBytes: 80 });

    const e = estimateKvCache(cfg({ ...llama3_8b, precision: "INT4" }));
    expect(e.bytesPerToken).toBe(2 * 32 * 8 * 80); // 40,960
    expect(e.overheadRatio).toBeCloseTo(0.25, 12);
    // INT4 is NOT 4× smaller than FP16 once metadata is counted: 256/80 = 3.2×
    const fp16 = estimateKvCache(cfg(llama3_8b));
    expect(fp16.totalBytes / e.totalBytes).toBeCloseTo(3.2, 12);
  });

  it("custom scheme: INT8 asymmetric, group 32, FP32 scale + INT8 zero point", () => {
    const e = estimateKvCache(
      cfg({
        ...llama3_8b,
        precision: "INT8",
        quantization: { bitsPerElement: 8, groupSize: 32, scaleBytes: 4, zeroPointBytes: 1 },
      }),
    );
    // 128 payload + 4 groups × 5 B = 148 B per vector
    expect(e.bytesPerVector).toBe(148);
  });

  it("partial final group still carries full metadata; odd sub-byte payload rounds up", () => {
    // headDim 100, INT4 group 32 → 50 B payload, ceil(100/32)=4 groups × 4 B = 16 B
    expect(vectorStorage("INT4", 100)).toEqual({ payloadBytes: 50, metadataBytes: 16, totalBytes: 66 });
    // 3-bit custom over 65 elements → ceil(195/8)=25 B payload
    expect(
      vectorStorage("INT4", 65, { bitsPerElement: 3, groupSize: 65, scaleBytes: 2, zeroPointBytes: 0 }),
    ).toEqual({ payloadBytes: 25, metadataBytes: 2, totalBytes: 27 });
  });

  it("quantization override is ignored for float formats", () => {
    const e = estimateKvCache(
      cfg({ ...llama3_8b, quantization: { bitsPerElement: 4, groupSize: 32, scaleBytes: 2, zeroPointBytes: 2 } }),
    );
    expect(e.bytesPerVector).toBe(256);
  });
});

describe("input validation", () => {
  it("throws on non-positive or non-integer shapes instead of returning a number", () => {
    expect(() => estimateKvCache(cfg({ ...llama3_8b, batchSize: 0 }))).toThrow(RangeError);
    expect(() => estimateKvCache(cfg({ ...llama3_8b, contextLength: 10.5 }))).toThrow(RangeError);
    expect(() => estimateKvCache(cfg({ ...llama3_8b, numKvHeads: -1 }))).toThrow(RangeError);
    expect(() => estimateKvCache(cfg({ ...llama3_8b, headDim: Number.NaN }))).toThrow(RangeError);
  });

  it("throws on an invalid quantization scheme", () => {
    expect(() =>
      estimateKvCache(
        cfg({ ...llama3_8b, precision: "INT8", quantization: { bitsPerElement: 8, groupSize: 0, scaleBytes: 2, zeroPointBytes: 0 } }),
      ),
    ).toThrow(/groupSize/);
  });

  it("validateKvCacheConfig enforces spec control ranges", () => {
    expect(validateKvCacheConfig(cfg(llama3_8b)).ok).toBe(true);
    const bad = validateKvCacheConfig(
      cfg({ numLayers: 8, numKvHeads: 65, headDim: 32, batchSize: 65, contextLength: 65536 }),
    );
    expect(bad.ok).toBe(false);
    if (!bad.ok) {
      expect(bad.errors.map((e) => e.field).sort()).toEqual(
        ["batchSize", "contextLength", "headDim", "numKvHeads", "numLayers"],
      );
    }
  });

  it("accepts range boundaries", () => {
    expect(
      validateKvCacheConfig({ numLayers: 12, numKvHeads: 1, headDim: 64, batchSize: 1, contextLength: 128, precision: "INT4" }).ok,
    ).toBe(true);
    expect(
      validateKvCacheConfig({ numLayers: 80, numKvHeads: 64, headDim: 256, batchSize: 64, contextLength: 32768, precision: "FP32" }).ok,
    ).toBe(true);
  });

  it("largest in-range config stays a safe integer", () => {
    const e = estimateKvCache({ numLayers: 80, numKvHeads: 64, headDim: 256, batchSize: 64, contextLength: 32768, precision: "FP32" });
    expect(Number.isSafeInteger(e.totalBytes)).toBe(true);
    expect(e.totalBytes).toBe(2 * 80 * 64 * 32768 * 64 * 256 * 4);
  });
});
