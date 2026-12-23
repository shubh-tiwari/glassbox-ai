import { describe, expect, it } from "vitest";
import {
  MODEL_PRESETS, attend, bigramData, bigramLoss, bigramStep, buildIndex, entropyFloor, loraForModel, loraParams, lowRank, lowRankError, memoryBudget,
  passAll, rank, simulateAgent, simulateEval, spectrum, tasksNeeded, terms, wilson, wrongWinnerRate, zeroLogits, GiB, type AgentRunInput,
} from "../src/index.js";

describe("attend", () => {
  const q = [[2, 0, 0, 0], [0, 2, 0, 0]];
  const k = [[1, 0, 0, 0], [0, 3, 0, 0]];
  const v = [[1, 0], [0, 1]];
  it("scores are q·k ÷ √D and rows are softmaxed", () => {
    const r = attend(q, k, v, false);
    expect(r.scores).toEqual([[1, 0], [0, 3]]); // √4 = 2
    expect(r.weights[0]![0]).toBeCloseTo(Math.E / (Math.E + 1), 12);
    expect(r.output[0]![0]).toBeCloseTo(Math.E / (Math.E + 1), 12); // value 0 is [1, 0]
  });
  it("the causal mask removes later tokens", () => {
    const r = attend(q, k, v, true);
    expect(r.scores[0]).toEqual([1, -Infinity]);
    expect(r.weights[0]).toEqual([1, 0]);
    expect(r.weights[1]![1]).toBeCloseTo(Math.exp(3) / (Math.exp(3) + 1), 12);
  });
  it("rejects mismatched inputs", () => expect(() => attend(q, [k[0]!], v, true)).toThrow(RangeError));
});

describe("bigram training", () => {
  const data = bigramData("a b a b a c".split(" "));
  it("counts pairs", () => {
    expect(data.vocab).toEqual(["a", "b", "c"]);
    expect(data.counts).toEqual([[0, 2, 1], [2, 0, 0], [0, 0, 0]]);
    expect(data.pairs).toBe(5);
  });
  it("an untrained model's loss is ln V", () => expect(bigramLoss(zeroLogits(3), data)).toBeCloseTo(Math.log(3), 12));
  it("the floor is the conditional entropy of the counts", () => {
    // after a: b twice, c once → 3 pairs at entropy H(2/3, 1/3); after b: always a → 0
    const h = -(2 * Math.log(2 / 3) + Math.log(1 / 3)) / 5;
    expect(entropyFloor(data)).toBeCloseTo(h, 12);
  });
  it("the analytic gradient matches a finite difference", () => {
    const w = [[0.3, -0.2, 0.1], [0, 0.5, -0.4], [0, 0, 0]];
    const eps = 1e-6;
    const bumped = w.map((row) => [...row]);
    bumped[0]![1]! += eps;
    const numeric = (bigramLoss(bumped, data) - bigramLoss(w, data)) / eps;
    const analytic = w[0]![1]! - bigramStep(w, data, 1)[0]![1]!; // step with lr 1 moves by the gradient
    expect(analytic).toBeCloseTo(numeric, 5);
  });
  it("gradient descent lowers the loss toward the floor and never below it", () => {
    let w = zeroLogits(3);
    let previous = bigramLoss(w, data);
    for (let i = 0; i < 3000; i++) {
      w = bigramStep(w, data, 2);
      const loss = bigramLoss(w, data);
      expect(loss).toBeLessThanOrEqual(previous + 1e-12);
      previous = loss;
    }
    expect(previous).toBeGreaterThanOrEqual(entropyFloor(data));
    expect(previous - entropyFloor(data)).toBeLessThan(0.01);
  });
});

describe("LoRA", () => {
  it("adapter size is r × (d_in + d_out)", () => expect(loraParams(4096, 4096, 8)).toBe(65_536));
  it("Llama-3-8B, rank 8 on q and v: 3,407,872 trainable (the figure PEFT prints)", () => {
    const r = loraForModel(MODEL_PRESETS["llama3-8b"], 8, ["q", "v"]);
    expect(r.perLayer).toBe(8 * (4096 + 4096) + 8 * (4096 + 1024));
    expect(r.trainable).toBe(3_407_872);
    expect(r.share).toBeCloseTo(3_407_872 / 8_030_261_248, 12);
  });
  it("rank scales it linearly; duplicate targets are not counted twice", () => {
    const m = MODEL_PRESETS["llama2-7b"];
    expect(loraForModel(m, 16, ["q", "v"]).trainable).toBe(2 * loraForModel(m, 8, ["q", "v"]).trainable);
    expect(loraForModel(m, 8, ["q", "q"]).trainable).toBe(loraForModel(m, 8, ["q"]).trainable);
    expect(() => loraForModel(m, 0, ["q"])).toThrow(RangeError);
  });
  it("the rank-r approximation's error is the energy of the dropped singular values", () => {
    const s = spectrum(0.5);
    const full = lowRank(s);
    for (const r of [0, 1, 3, 8]) {
      const approx = lowRank(s, r);
      let diff = 0, norm = 0;
      for (let i = 0; i < 8; i++) for (let j = 0; j < 8; j++) { diff += (full[i]![j]! - approx[i]![j]!) ** 2; norm += full[i]![j]! ** 2; }
      expect(Math.sqrt(diff / norm)).toBeCloseTo(lowRankError(s, r), 10);
    }
    expect(lowRankError(s, 8)).toBe(0);
    expect(lowRankError(s, 0)).toBe(1);
    expect(lowRankError(s, 1)).toBeCloseTo(Math.sqrt((1 / 3) * (1 - 0.25 ** 7) / ((4 / 3) * (1 - 0.25 ** 8))), 10);
  });
});

describe("memoryBudget", () => {
  it("weights once, KV per request", () => {
    const b = memoryBudget({ gpuBytes: 24 * GiB, weightBytes: 15 * GiB, kvPerRequestBytes: GiB, batch: 8 });
    expect(b.kvBytes).toBe(8 * GiB);
    expect(b.fits).toBe(true);
    expect(b.freeBytes).toBe(GiB);
    expect(b.maxBatch).toBe(9);
  });
  it("reports overflow and a reserve", () => {
    const b = memoryBudget({ gpuBytes: 24 * GiB, weightBytes: 15 * GiB, kvPerRequestBytes: GiB, batch: 8, reserveBytes: 2 * GiB });
    expect(b.fits).toBe(false);
    expect(b.maxBatch).toBe(7);
    expect(memoryBudget({ gpuBytes: 8 * GiB, weightBytes: 15 * GiB, kvPerRequestBytes: GiB, batch: 1 }).maxBatch).toBe(0);
  });
});

describe("simulateAgent", () => {
  const base: AgentRunInput = { fixedTokens: 5000, outputPerTurn: 300, resultPerTurn: 1700, turns: 10, window: 200_000, caching: false, compactAt: null, summaryTokens: 2000, prices: { input: 1, cacheRead: 0.1, cacheWrite: 1.25, output: 5 } };
  it("without caching, input tokens grow quadratically: N·F + (o + r)·N(N − 1)/2", () => {
    const run = simulateAgent(base);
    expect(run.failedAt).toBeNull();
    expect(run.turns[9]!.input).toBe(5000 + 9 * 2000);
    expect(run.turns[9]!.cumulativeInput).toBe(10 * 5000 + 2000 * 45);
    expect(run.turns[9]!.cumulativeCost).toBe(140_000 + 10 * 300 * 5);
  });
  it("with caching, each turn re-reads the old context cheaply and writes only what is new", () => {
    const run = simulateAgent({ ...base, caching: true });
    expect(run.turns[0]).toMatchObject({ cacheRead: 0, cacheWrite: 5000 });
    expect(run.turns[1]).toMatchObject({ cacheRead: 5000, cacheWrite: 2000, added: 2000 });
    expect(run.turns[1]!.cost).toBeCloseTo(5000 * 0.1 + 2000 * 1.25 + 300 * 5, 9);
    expect(run.turns[9]!.cumulativeCost).toBeLessThan(simulateAgent(base).turns[9]!.cumulativeCost);
  });
  it("stops when the context no longer fits the window", () => {
    const run = simulateAgent({ ...base, window: 12_000, turns: 20 });
    // turn 4 would send 5000 + 3·2000 = 11,000 and write 300 more: fits. Turn 5 sends 13,000: does not.
    expect(run.failedAt).toBe(5);
    expect(run.turns).toHaveLength(4);
  });
  it("compaction keeps it running and breaks the cache for the history", () => {
    const run = simulateAgent({ ...base, window: 12_000, turns: 20, caching: true, compactAt: 0.8 });
    expect(run.failedAt).toBeNull();
    const first = run.turns.find((t) => t.compacted)!;
    expect(first.turn).toBe(4); // 5000 + 6000 = 11,000 > 9,600
    expect(first).toMatchObject({ history: 2000, input: 7000, cacheRead: 5000, cacheWrite: 2000 });
    expect(Math.max(...run.turns.map((t) => t.input))).toBeLessThanOrEqual(12_000);
  });
});

describe("retrieval", () => {
  it("terms drops stopwords and does not stem", () => expect(terms("The tests are in the Test folder")).toEqual(["tests", "test", "folder"]));
  const index = buildIndex(["cat sat", "dog sat"]);
  it("TF-IDF cosine by hand", () => {
    const hits = rank(index, "cat");
    const idfCat = Math.log(3 / 2) + 1;
    expect(hits[0]).toMatchObject({ doc: 0, matched: ["cat"] });
    expect(hits[0]!.score).toBeCloseTo(idfCat / Math.hypot(idfCat, 1), 12);
    expect(hits[1]).toMatchObject({ doc: 1, score: 0 });
  });
  it("an identical document scores 1; unknown words score 0", () => {
    expect(rank(index, "dog sat")[0]!.score).toBeCloseTo(1, 12);
    expect(rank(index, "automobile").every((h) => h.score === 0)).toBe(true);
  });
});

describe("eval statistics", () => {
  it("Wilson interval matches published values", () => {
    const a = wilson(8, 10);
    expect(a.low).toBeCloseTo(0.4902, 3);
    expect(a.high).toBeCloseTo(0.9433, 3);
    const zero = wilson(0, 10);
    expect(zero.low).toBe(0);
    expect(zero.high).toBeCloseTo(0.2775, 3);
    expect(() => wilson(11, 10)).toThrow(RangeError);
  });
  it("more tasks, narrower interval", () => {
    const small = wilson(80, 100);
    const large = wilson(800, 1000);
    expect(large.high - large.low).toBeLessThan((small.high - small.low) / 3);
  });
  it("pass-all-k and tasks needed", () => {
    expect(passAll(0.9, 8)).toBeCloseTo(0.4305, 4);
    // (1.96 + 0.84)² × (0.21 + 0.1875) ÷ 0.05² = 1246.56
    expect(tasksNeeded(0.7, 0.75)).toBe(1247);
    expect(tasksNeeded(0.7, 0.7)).toBe(Infinity);
  });
  it("simulation is seeded, and small evals often pick the wrong winner", () => {
    expect(simulateEval(0.7, 50, 4)).toEqual(simulateEval(0.7, 50, 4));
    const passes = simulateEval(0.7, 5000, 1).filter(Boolean).length;
    expect(passes / 5000).toBeCloseTo(0.7, 1);
    const small = wrongWinnerRate(0.75, 0.7, 50, 2000, 3);
    const large = wrongWinnerRate(0.75, 0.7, 2000, 2000, 3);
    expect(small).toBeGreaterThan(0.25);
    expect(large).toBeLessThan(0.02);
  });
});
