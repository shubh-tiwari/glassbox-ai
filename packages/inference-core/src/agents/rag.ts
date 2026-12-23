import { gaussian, seededRandom } from "../random.js";

/**
 * Questions through a retrieval pipeline: chunk, search, rerank, prompt, answer.
 *
 * Search quality uses the standard signal-in-noise model. Every wrong chunk gets a score from a
 * bell curve with mean 0 and spread 1. The right chunk's score is centred higher; how much higher
 * depends on the search method and the kind of question. Its rank is one more than the number of
 * wrong chunks that happen to beat it, so a bigger library makes the same search worse.
 * All strengths, prices and times below are assumed round numbers.
 */
export const RAG = {
  questions: 1000,
  tokensPerDocument: 1200,
  /** Length of the passage that answers a question. */
  passageTokens: 60,
  /** Share of questions the library cannot answer. */
  unanswerable: 0.08,
  /** Score of the right chunk above the average wrong one, for each search and kind of question. */
  signal: { vector: { meaning: 5.6, exact: 3.2 }, keyword: { meaning: 2.4, exact: 6.2 } },
  /** Some chunks are about nearly the same thing, and score well too. */
  lookalikes: 20,
  lookalikeSignal: 2.8,
  /** Results taken from each search. */
  depth: 100,
  /** Reciprocal rank fusion constant. */
  fusion: 60,
  rerankDepth: 50,
  rerankSignal: 5.4,
  rerankLookalikes: 10,
  /** How chunk size changes the signal: small chunks lack context, large ones mix topics. */
  sizeFactor: { 100: 0.92, 300: 1, 1000: 0.84 },
  overlapTokens: 60,
  /** Share of answers whose document changed since the index was last built. */
  staleNightly: 0.03,
  staleLive: 0.001,
  /** Chance of a right answer with the passage in the prompt, before the loss for every 1,000 tokens around it. */
  readWell: 0.98,
  lossPer1000: 0.012,
  /** Without the passage: chance that the model says so, if told that it may, and otherwise. */
  admitsAllowed: 0.85,
  admitsDefault: 0.15,
  /** Dollars per million tokens, and per question reranked. */
  priceIn: 3,
  priceOut: 15,
  answerTokens: 250,
  instructionTokens: 300,
  priceRerank: 0.001,
  /** Milliseconds. */
  searchTime: 60,
  rerankTime: 200,
  readTimePer1000: 100,
  startTime: 200,
} as const;

export type ChunkSize = keyof typeof RAG.sizeFactor;
export type SearchKind = "vector" | "keyword" | "hybrid";

export interface RagDesign {
  readonly chunk: ChunkSize;
  readonly overlap: boolean;
  readonly search: SearchKind;
  readonly rerank: boolean;
  /** Chunks placed in the prompt. */
  readonly k: number;
  readonly mayDecline: boolean;
  readonly liveIndex: boolean;
}

export interface RagLoad {
  readonly documents: number;
  /** Share of questions about an exact name, number or code; the rest are about a meaning. */
  readonly exactShare: number;
  readonly seed: number;
}

/** Where a question ended up. "declined" is right when the library has no answer and a miss otherwise. */
export type RagFate = "right" | "declinedRightly" | "declined" | "wrong";
/** The first stage that lost the passage. */
export type RagLoss = "none" | "absent" | "cut" | "stale" | "search" | "rank" | "read";

export interface RagQuestion {
  readonly exact: boolean;
  readonly fate: RagFate;
  readonly loss: RagLoss;
  /** Position of the passage in the final list, from 1; Infinity if it was not found. */
  readonly rank: number;
}

export interface RagResult {
  readonly questions: readonly RagQuestion[];
  readonly chunks: number;
  readonly fates: Readonly<Record<RagFate, number>>;
  readonly losses: Readonly<Record<RagLoss, number>>;
  /** recall[k-1]: of the answerable questions, the share whose whole, current passage is in the top k. */
  readonly recall: readonly number[];
  readonly promptTokens: number;
  readonly dollarsPer1000: number;
  /** Until the first word of the answer, ms. */
  readonly firstTokenMs: number;
}

/** Chance that a standard normal draw exceeds x (Numerical Recipes erfc approximation, relative error below 1.2e-7). */
export function normalTail(x: number): number {
  const z = Math.abs(x) / Math.SQRT2;
  const t = 1 / (1 + 0.5 * z);
  const poly = -1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))));
  const half = (t * Math.exp(-z * z + poly)) / 2;
  return x >= 0 ? half : 1 - half;
}

/** The Poisson count at quantile u: how many wrong chunks beat the right one when `mean` are expected to. */
export function poissonAt(mean: number, u: number, z: number): number {
  if (mean > 50) return Math.max(0, Math.round(mean + Math.sqrt(mean) * z));
  let p = Math.exp(-mean);
  let sum = p;
  let count = 0;
  while (u > sum && count < 500) {
    count++;
    p *= mean / count;
    sum += p;
  }
  return count;
}

export const chunkCount = (documents: number, size: ChunkSize, overlap: boolean): number => Math.round((documents * RAG.tokensPerDocument) / (size - (overlap ? RAG.overlapTokens : 0)));

/** Rank after fusing two lists by sum of 1 ÷ (60 + rank), when wrong chunks appear in one list only. */
export function fusedRank(a: number, b: number): number {
  const part = (rank: number) => (rank <= RAG.depth ? 1 / (RAG.fusion + rank) : 0);
  const score = part(a) + part(b);
  if (score === 0) return Infinity;
  const ahead = (own: number) => {
    // Wrong chunks at ranks r with 1 / (60 + r) > score; the right chunk's own place does not count.
    const beaten = Math.min(RAG.depth, Math.max(0, Math.ceil(1 / score - RAG.fusion - 1e-9) - 1));
    return own <= beaten ? beaten - 1 : beaten;
  };
  return 1 + ahead(a) + ahead(b);
}

export function simulateRag(design: RagDesign, load: RagLoad): RagResult {
  const R = RAG;
  const chunks = chunkCount(load.documents, design.chunk, design.overlap);
  const cutChance = design.overlap ? 0 : Math.min(1, R.passageTokens / design.chunk);
  const promptTokens = R.instructionTokens + design.k * design.chunk;
  const readChance = R.readWell - (R.lossPer1000 * (design.k * design.chunk)) / 1000;
  const factor = R.sizeFactor[design.chunk];
  const searchRank = (signal: number, noise: number, u: number, z: number) => {
    const score = signal * factor + noise;
    return 1 + poissonAt(chunks * normalTail(score) + R.lookalikes * normalTail(score - R.lookalikeSignal), u, z);
  };
  const questions = Array.from({ length: R.questions }, (_, i): RagQuestion => {
    const random = seededRandom(load.seed * 1_000_003 + i);
    // Every question uses the same draws whatever the design, so designs can be compared fairly.
    const [typeDraw, hasDraw, cutDraw, staleDraw, readDraw, admitDraw, uv, uk, ur] = Array.from({ length: 9 }, () => random()) as [number, number, number, number, number, number, number, number, number];
    const [nv, nk, nr, zv, zk] = Array.from({ length: 5 }, () => gaussian(random)) as [number, number, number, number, number];
    const exact = typeDraw < load.exactShare;
    const kind = exact ? "exact" : "meaning";
    const vector = searchRank(R.signal.vector[kind], nv, uv, zv);
    const keyword = searchRank(R.signal.keyword[kind], nk, uk, zk);
    const within = (rank: number) => (rank <= R.depth ? rank : Infinity);
    const found = design.search === "vector" ? within(vector) : design.search === "keyword" ? within(keyword) : fusedRank(vector, keyword);
    let rank = found;
    if (design.rerank && found <= R.rerankDepth) {
      const score = R.rerankSignal * factor + nr;
      rank = 1 + poissonAt((R.rerankDepth - 1 - R.rerankLookalikes) * normalTail(score) + R.rerankLookalikes * normalTail(score - R.lookalikeSignal), ur, 0);
    }
    const decline: RagFate = admitDraw < (design.mayDecline ? R.admitsAllowed : R.admitsDefault) ? "declined" : "wrong";
    if (hasDraw < R.unanswerable) return { exact, fate: decline === "declined" ? "declinedRightly" : "wrong", loss: "absent", rank: Infinity };
    if (cutDraw < cutChance) return { exact, fate: decline, loss: "cut", rank: Infinity };
    if (rank > design.k) return { exact, fate: decline, loss: found <= R.depth && Number.isFinite(found) ? "rank" : "search", rank };
    // An outdated passage looks fine to the model, so it answers from it.
    if (staleDraw < (design.liveIndex ? R.staleLive : R.staleNightly)) return { exact, fate: "wrong", loss: "stale", rank };
    return readDraw < readChance ? { exact, fate: "right", loss: "none", rank } : { exact, fate: "wrong", loss: "read", rank };
  });
  const fates: Record<RagFate, number> = { right: 0, declinedRightly: 0, declined: 0, wrong: 0 };
  const losses: Record<RagLoss, number> = { none: 0, absent: 0, cut: 0, stale: 0, search: 0, rank: 0, read: 0 };
  for (const q of questions) {
    fates[q.fate]++;
    losses[q.loss]++;
  }
  const answerable = questions.length - losses.absent;
  return {
    questions,
    chunks,
    fates,
    losses,
    recall: Array.from({ length: 50 }, (_, i) => questions.filter((q) => q.loss !== "absent" && q.rank <= i + 1).length / answerable),
    promptTokens,
    dollarsPer1000: ((promptTokens * R.priceIn + R.answerTokens * R.priceOut) / 1e6 + (design.rerank ? R.priceRerank : 0)) * 1000,
    firstTokenMs: R.searchTime + (design.rerank ? R.rerankTime : 0) + (promptTokens / 1000) * R.readTimePer1000 + R.startTime,
  };
}
