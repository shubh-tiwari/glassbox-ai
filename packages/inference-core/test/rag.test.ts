import { describe, expect, it } from "vitest";
import { RAG, chunkCount, fusedRank, normalTail, poissonAt, simulateRag, type RagDesign } from "../src/index.js";

const BARE: RagDesign = { chunk: 300, overlap: false, search: "vector", rerank: false, k: 5, mayDecline: false, liveIndex: false };
const FULL: RagDesign = { chunk: 300, overlap: true, search: "hybrid", rerank: true, k: 5, mayDecline: true, liveIndex: true };
const LOAD = { documents: 100_000, exactShare: 0.35, seed: 1 };

describe("RAG pipeline simulation", () => {
  it("normal tail matches published values", () => {
    expect(normalTail(0)).toBeCloseTo(0.5, 7);
    expect(normalTail(1.959964)).toBeCloseTo(0.025, 7);
    expect(normalTail(-1)).toBeCloseTo(0.8413447, 6);
    expect(normalTail(5) / 2.866516e-7).toBeCloseTo(1, 5);
  });

  it("Poisson quantiles average to the mean", () => {
    let sum = 0;
    for (let i = 0; i < 20_000; i++) sum += poissonAt(3.2, (i + 0.5) / 20_000, 0);
    expect(sum / 20_000).toBeCloseTo(3.2, 1);
    expect(poissonAt(0, 0.99, 0)).toBe(0);
  });

  it("fused rank agrees with building both lists and sorting", () => {
    const brute = (a: number, b: number) => {
      const score = (r: number) => (r <= RAG.depth ? 1 / (RAG.fusion + r) : 0);
      const own = score(a) + score(b);
      if (own === 0) return Infinity;
      let ahead = 0;
      for (const mine of [a, b]) for (let r = 1; r <= RAG.depth; r++) if (r !== mine && score(r) > own + 1e-12) ahead++;
      return ahead + 1;
    };
    for (const a of [1, 2, 3, 7, 20, 50, 100, 101, 5000]) for (const b of [1, 2, 5, 19, 60, 99, 100, 400]) expect(fusedRank(a, b), `${a}, ${b}`).toBe(brute(a, b));
  });

  it("counts chunks", () => {
    expect(chunkCount(1000, 300, false)).toBe(4000);
    expect(chunkCount(1000, 300, true)).toBe(5000);
  });

  it("accounts for every question, and is deterministic", () => {
    for (const design of [BARE, FULL]) {
      const r = simulateRag(design, LOAD);
      const total = (o: Record<string, number>) => Object.values(o).reduce((a, b) => a + b, 0);
      expect(total(r.fates)).toBe(RAG.questions);
      expect(total(r.losses)).toBe(RAG.questions);
      expect(r.losses.none).toBe(r.fates.right);
      r.recall.slice(1).forEach((x, i) => expect(x).toBeGreaterThanOrEqual(r.recall[i]!));
      expect(simulateRag(design, LOAD)).toEqual(r);
    }
  });

  it("each part helps with the loss it is for", () => {
    const bare = simulateRag(BARE, LOAD);
    expect(bare.losses.cut / (RAG.questions - bare.losses.absent)).toBeCloseTo(RAG.passageTokens / 300, 1);
    expect(simulateRag({ ...BARE, overlap: true }, LOAD).losses.cut).toBe(0);
    expect(simulateRag({ ...BARE, search: "hybrid" }, LOAD).losses.search).toBeLessThan(bare.losses.search / 4);
    expect(simulateRag({ ...FULL, rerank: false }, LOAD).losses.rank).toBeGreaterThan(2 * simulateRag(FULL, LOAD).losses.rank);
    expect(simulateRag({ ...FULL, mayDecline: false }, LOAD).fates.wrong).toBeGreaterThan(1.8 * simulateRag(FULL, LOAD).fates.wrong);
    expect(simulateRag(BARE, { ...LOAD, documents: 1_000_000 }).recall[4]).toBeLessThan(simulateRag(BARE, { ...LOAD, documents: 1000 }).recall[4]!);
  });
});
