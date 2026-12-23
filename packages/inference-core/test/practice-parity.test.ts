import { describe, expect, it } from "vitest";
import type { Precision } from "@glassbox/shared-types";
import raw from "../../../practice/01-kv-cache/expected.json";
import { estimateKvCache, vectorStorage } from "../src/index.js";

/**
 * The Python practice exercises and the site must agree. Both read the same expected.json:
 * this test checks the site's formulas against it, practice/01-kv-cache/test_kv_cache.py checks the Python.
 */
interface Expected {
  sizes: { name: string; layers: number; kv_heads: number; head_dim: number; tokens: number; batch: number; precision: Precision; bytes: number }[];
  vectors: { head_dim: number; precision: Precision; bytes: number }[];
}
const expected = raw as Expected;

describe("practice/01-kv-cache/expected.json matches inference-core", () => {
  it.each(expected.vectors)("$precision vector, D = $head_dim", (c) => {
    expect(vectorStorage(c.precision, c.head_dim).totalBytes).toBe(c.bytes);
  });
  it.each(expected.sizes)("$name", (c) => {
    const estimate = estimateKvCache({ numLayers: c.layers, numKvHeads: c.kv_heads, headDim: c.head_dim, batchSize: c.batch, contextLength: c.tokens, precision: c.precision });
    expect(estimate.totalBytes).toBe(c.bytes);
  });
});
