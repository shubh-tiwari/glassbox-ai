import { describe, expect, it } from "vitest";
import type { Precision } from "@glassbox/shared-types";
import raw from "../../../practice/01-kv-cache/expected.json";
import attentionRaw from "../../../practice/02-attention/expected.json";
import samplingRaw from "../../../practice/03-sampling/expected.json";
import memoryRaw from "../../../practice/04-gpu-memory/expected.json";
import { attend, estimateKvCache, GiB, memoryBudget, previousTokenHead, sampleIndex, softmax, topK, topP, transformerParams, vectorStorage, weightBytes } from "../src/index.js";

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


const close = (got: readonly number[][], want: readonly number[][]) => got.forEach((row, i) => row.forEach((x, j) => expect(x).toBeCloseTo(want[i]![j]!, 9)));

describe("practice/02-attention/expected.json matches inference-core", () => {
  const { q, k, v, weights_causal, output_causal, weights_full, output_full } = attentionRaw.small;
  it("causal attention", () => {
    const got = attend(q, k, v, true);
    close(got.weights, weights_causal);
    close(got.output, output_causal);
  });
  it("unmasked attention", () => {
    const got = attend(q, k, v, false);
    close(got.weights, weights_full);
    close(got.output, output_full);
  });
  it("hand-built previous-token head", () => {
    const c = attentionRaw.previous_token;
    const head = previousTokenHead(c.tokens, c.strength, c.dim);
    const identity = Array.from({ length: c.tokens }, (_, i) => Array.from({ length: c.tokens }, (_, j) => (i === j ? 1 : 0)));
    close(attend(head.q, head.k, identity, true).weights, c.weights);
  });
});

describe("practice/03-sampling/expected.json matches inference-core", () => {
  it.each(samplingRaw.cases)("T = $temperature, k = $k, p = $p", (c) => {
    const got = topP(topK(softmax(samplingRaw.logits, c.temperature), c.k), c.p);
    got.forEach((x, i) => expect(x).toBeCloseTo(c.probs[i]!, 9));
  });
  it.each(samplingRaw.draws_at_temperature_1)("draw at u = $u", (c) => {
    expect(sampleIndex(softmax(samplingRaw.logits), c.u)).toBe(c.index);
  });
});

describe("practice/04-gpu-memory/expected.json matches inference-core", () => {
  const models = new Map(memoryRaw.models.map((m) => [m.name, m]));
  const config = (m: (typeof memoryRaw.models)[number]) => ({ name: m.name, numLayers: m.layers, numHeads: m.heads, numKvHeads: m.kv_heads, headDim: m.head_dim, hiddenSize: m.hidden, intermediateSize: m.mlp, vocabSize: m.vocab, maxContextLength: 8192 });
  it.each(memoryRaw.models)("$name parameter count", (m) => {
    expect(transformerParams(config(m)).total).toBe(m.params);
  });
  it.each(memoryRaw.budgets)("$model, $gpu_gib GiB, $weight_bits-bit weights, $tokens tokens", (c) => {
    const m = models.get(c.model)!;
    const weights = weightBytes(m.params, c.weight_bits === 16 ? "FP16" : "INT4");
    const kv = estimateKvCache({ numLayers: m.layers, numKvHeads: m.kv_heads, headDim: m.head_dim, batchSize: 1, contextLength: c.tokens, precision: "FP16" }).totalBytes;
    expect(weights).toBe(c.weight_bytes);
    expect(kv).toBe(c.kv_bytes_per_request);
    const gpu = c.gpu_gib * GiB;
    expect(memoryBudget({ gpuBytes: gpu, weightBytes: weights, kvPerRequestBytes: kv, batch: 1, reserveBytes: c.reserve_fraction * gpu }).maxBatch).toBe(c.max_requests);
  });
});
