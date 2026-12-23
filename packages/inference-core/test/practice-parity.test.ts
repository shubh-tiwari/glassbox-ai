import { describe, expect, it } from "vitest";
import type { Precision } from "@glassbox/shared-types";
import raw from "../../../practice/01-kv-cache/expected.json";
import attentionRaw from "../../../practice/02-attention/expected.json";
import samplingRaw from "../../../practice/03-sampling/expected.json";
import memoryRaw from "../../../practice/04-gpu-memory/expected.json";
import agentRaw from "../../../practice/05-agent-loop/expected.json";
import retrievalRaw from "../../../practice/06-memory-retrieval/expected.json";
import evalsRaw from "../../../practice/07-evals/expected.json";
import { buildIndex, passAll, rank, retrieve, scoreGaps, simulateAgent, simulateEval, tasksNeeded, terms, wilson, wrongWinnerRate } from "../src/index.js";
import trainerRaw from "../../../practice/08-next-token-trainer/expected.json";
import loraRaw from "../../../practice/09-lora/expected.json";
import { bigramData, entropyFloor, loraForModel, lowRank, lowRankError, MODEL_PRESETS, spectrum, trainBigram, type LoraTarget } from "../src/index.js";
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

describe("practice/05-agent-loop/expected.json matches inference-core", () => {
  const prices = { input: agentRaw.prices.input, cacheRead: agentRaw.prices.cache_read, cacheWrite: agentRaw.prices.cache_write, output: agentRaw.prices.output };
  it.each(agentRaw.runs)("$name", (c) => {
    const a: { fixed: number; output_per_turn: number; result_per_turn: number; turns: number; window: number; caching?: boolean; compact_at?: number; summary_tokens?: number } = c.args;
    const run = simulateAgent({ fixedTokens: a.fixed, outputPerTurn: a.output_per_turn, resultPerTurn: a.result_per_turn, turns: a.turns, window: a.window, caching: a.caching ?? false, compactAt: a.compact_at ?? null, summaryTokens: a.summary_tokens ?? 0, prices });
    expect(run.turns.map((t) => t.input)).toEqual(c.inputs);
    expect(run.turns.filter((t) => t.compacted).map((t) => t.turn)).toEqual(c.compacted_turns);
    expect(run.turns.at(-1)!.cumulativeInput).toBe(c.total_input);
    expect(run.turns.at(-1)!.cumulativeCost).toBeCloseTo(c.total_cost, 6);
    expect(run.failedAt).toBe(c.failed_at);
  });
});

describe("practice/06-memory-retrieval/expected.json matches inference-core", () => {
  const index = buildIndex(retrievalRaw.memories);
  it("idf", () => {
    for (const [term, value] of Object.entries(retrievalRaw.idf)) expect(index.idf.get(term)).toBeCloseTo(value, 9);
  });
  it.each(retrievalRaw.ranked)("$query", (c) => {
    expect(terms(c.query)).toEqual(c.terms);
    const hits = rank(index, c.query).filter((h) => h.score > 0);
    expect(hits.map((h) => h.doc)).toEqual(c.hits.map((h) => h.doc));
    hits.forEach((h, i) => {
      expect(h.score).toBeCloseTo(c.hits[i]!.score, 9);
      expect(h.matched).toEqual(c.hits[i]!.matched);
    });
  });
  it.each(retrievalRaw.retrievals)("retrieve: $query k = $k, min = $min_score", (c) => {
    expect(retrieve(index, c.query, c.k, c.min_score).map((h) => h.doc)).toEqual(c.docs);
  });
});

describe("practice/07-evals/expected.json matches inference-core", () => {
  it.each(evalsRaw.wilson)("Wilson $passes of $n", (c) => {
    const { low, high } = wilson(c.passes, c.n);
    expect(low).toBeCloseTo(c.low, 9);
    expect(high).toBeCloseTo(c.high, 9);
  });
  it.each(evalsRaw.tasks_needed)("tasks needed, $p_a vs $p_b", (c) => expect(tasksNeeded(c.p_a, c.p_b)).toBe(c.tasks));
  it.each(evalsRaw.pass_all)("pass all $k at $p", (c) => expect(passAll(c.p, c.k)).toBeCloseTo(c.value, 9));
  it.each(evalsRaw.simulated)("simulated eval, seed $seed", (c) => expect(simulateEval(c.p, c.n, c.seed).filter(Boolean)).toHaveLength(c.passes));
  it.each(evalsRaw.wrong_winner)("wrong winner, n = $n", (c) => {
    expect(scoreGaps(c.p_better, c.p_worse, c.n, c.runs, c.seed).slice(0, 8)).toEqual(c.first_gaps);
    expect(wrongWinnerRate(c.p_better, c.p_worse, c.n, c.runs, c.seed)).toBeCloseTo(c.rate, 12);
  });
});

describe("practice/08-next-token-trainer/expected.json matches inference-core", () => {
  const train = bigramData(trainerRaw.train.split(" "));
  const heldOut = bigramData(trainerRaw.held_out.split(" "), train.vocab);
  it("data and floor", () => {
    expect(train.vocab).toEqual(trainerRaw.vocab);
    expect(train.pairs).toBe(trainerRaw.pairs);
    expect(entropyFloor(train)).toBeCloseTo(trainerRaw.floor, 9);
  });
  it.each(trainerRaw.runs)("learning rate $learning_rate", (c) => {
    const run = trainBigram(train, heldOut, c.learning_rate, c.steps);
    [0, 1, 10, 50].forEach((step, i) => expect(run.trainLoss[step]).toBeCloseTo(c.losses[i]!, 9));
    expect(run.heldOutLoss[c.steps]).toBeCloseTo(c.held_out, 9);
  });
  it("rejects held-out words outside the vocabulary", () => expect(() => bigramData(["the", "fish"], train.vocab)).toThrow(RangeError));
});

describe("practice/09-lora/expected.json matches inference-core", () => {
  it.each(loraRaw.updates)("update with decay $decay", (c) => {
    const sigmas = spectrum(c.decay);
    close(lowRank(sigmas), c.delta);
    c.errors.forEach((e, i) => expect(lowRankError(sigmas, i + 1)).toBeCloseTo(e, 6));
  });
  it.each(loraRaw.models)("$name, rank $rank", (c) => {
    const model = Object.values(MODEL_PRESETS).find((m) => m.name.startsWith(c.name))!;
    expect(loraForModel(model, c.rank, c.targets as LoraTarget[]).trainable).toBe(c.trainable);
  });
});
