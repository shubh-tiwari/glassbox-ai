import { describe, expect, it } from "vitest";
import { cfgCombine, compressionRatio, denoiserPasses, ditTokens, latentShape, softmax } from "../src/index.js";

describe("softmax", () => {
  it("sums to 1 and matches a hand calculation", () => {
    const p = softmax([2, 1, 0]);
    expect(p.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
    // e² / (e² + e + 1)
    expect(p[0]).toBeCloseTo(Math.E ** 2 / (Math.E ** 2 + Math.E + 1), 12);
    expect(p[0]).toBeCloseTo(0.665, 3);
  });
  it("low temperature sharpens, high temperature flattens", () => {
    expect(softmax([2, 1, 0], 0.1)[0]).toBeGreaterThan(0.999);
    expect(softmax([2, 1, 0], 100)[0]).toBeCloseTo(1 / 3, 2);
  });
  it("does not overflow on large logits", () => {
    const p = softmax([1000, 999]);
    expect(p[0]).toBeCloseTo(1 / (1 + Math.exp(-1)), 12);
  });
  it("rejects T ≤ 0 and empty input", () => {
    expect(() => softmax([1, 2], 0)).toThrow(RangeError);
    expect(() => softmax([])).toThrow(RangeError);
  });
});

describe("latent diffusion sizes", () => {
  it("SD 1.5: 512² → 4 × 64 × 64, 48 pixel values per latent value", () => {
    const z = latentShape(512, 512, 8, 4);
    expect(z).toEqual({ channels: 4, height: 64, width: 64, values: 16_384 });
    expect(compressionRatio(512, 512, z)).toBe(48);
  });
  it("16-channel latents at 1024²: 16 × 128 × 128, patch 2 → 4,096 tokens", () => {
    const z = latentShape(1024, 1024, 8, 16);
    expect(z.values).toBe(262_144);
    expect(ditTokens(z, 2)).toBe(4096);
    expect(compressionRatio(1024, 1024, z)).toBe(12);
  });
  it("non-square images and bad sizes", () => {
    expect(latentShape(768, 512, 8, 4)).toMatchObject({ width: 96, height: 64 });
    expect(() => latentShape(500, 512, 8, 4)).toThrow(/not divisible/);
    expect(() => ditTokens(latentShape(8 * 63, 512, 8, 16), 2)).toThrow(/patch/);
  });
  it("CFG doubles the denoiser passes", () => {
    expect(denoiserPasses(30, true)).toBe(60);
    expect(denoiserPasses(30, false)).toBe(30);
    expect(() => denoiserPasses(0, true)).toThrow(RangeError);
  });
  it("cfgCombine: ε_u + s(ε_c − ε_u)", () => {
    expect(cfgCombine([0.2], [0.5], 7.5)[0]).toBeCloseTo(2.45, 12);
    expect(cfgCombine([1, 2], [3, 5], 1)).toEqual([3, 5]); // scale 1 = conditional
    expect(cfgCombine([1, 2], [3, 5], 0)).toEqual([1, 2]); // scale 0 = unconditional
    expect(() => cfgCombine([1], [1, 2], 3)).toThrow(RangeError);
  });
});
