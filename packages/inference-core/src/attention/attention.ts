import { softmax } from "../sampling/softmax.js";

export interface AttentionResult {
  /** q·k ÷ √D, with −∞ where the causal mask applies. */
  readonly scores: number[][];
  /** Row-wise softmax of the scores. */
  readonly weights: number[][];
  /** Weighted sum of value vectors for each query position. */
  readonly output: number[][];
}

const dot = (a: readonly number[], b: readonly number[]) => a.reduce((sum, x, i) => sum + x * b[i]!, 0);

/** Single-head scaled dot-product attention over one sequence. */
export function attend(q: readonly (readonly number[])[], k: readonly (readonly number[])[], v: readonly (readonly number[])[], causal: boolean): AttentionResult {
  if (q.length !== k.length || k.length !== v.length || q.length === 0) throw new RangeError("q, k and v need one row per token");
  const scale = Math.sqrt(q[0]!.length);
  const scores = q.map((qi, i) => k.map((kj, j) => (causal && j > i ? -Infinity : dot(qi, kj) / scale)));
  const weights = scores.map((row) => softmax(row));
  const output = weights.map((row) => v[0]!.map((_, d) => row.reduce((sum, w, j) => sum + w * v[j]![d]!, 0)));
  return { scores, weights, output };
}

/**
 * Queries and keys, written by hand, that make every token attend to the one before it.
 * Key j is one-hot at position j; query i points at position i − 1, scaled by `strength`.
 */
export function previousTokenHead(tokens: number, strength: number, dim = 8): { q: number[][]; k: number[][] } {
  if (tokens > dim) throw new RangeError(`need dim ≥ tokens (got ${tokens} tokens, dim ${dim})`);
  const zeros = () => Array.from({ length: tokens }, () => new Array<number>(dim).fill(0));
  const q = zeros();
  const k = zeros();
  for (let i = 0; i < tokens; i++) {
    k[i]![i] = 1;
    if (i > 0) q[i]![i - 1] = strength;
  }
  return { q, k };
}

export type HeadKind = "previous" | "first" | "same" | "uniform";

/**
 * Four attention heads written by hand, so the pattern each one produces can be read off its queries and keys.
 *  - previous: every token looks at the token before it
 *  - first:    every token looks at the first token
 *  - same:     every token looks at copies of itself (key and query are one-hot on the token id)
 *  - uniform:  all scores are 0, so the weight is spread evenly over the visible tokens
 */
export function handBuiltHead(kind: HeadKind, tokenIds: readonly number[], strength: number, dim = 8): { q: number[][]; k: number[][] } {
  const tokens = tokenIds.length;
  if (kind === "previous") return previousTokenHead(tokens, strength, dim);
  const zeros = () => Array.from({ length: tokens }, () => new Array<number>(dim).fill(0));
  const q = zeros();
  const k = zeros();
  if (kind === "first") {
    k[0]![0] = 1;
    for (let i = 0; i < tokens; i++) q[i]![0] = strength;
  } else if (kind === "same") {
    tokenIds.forEach((id, i) => {
      if (!Number.isInteger(id) || id < 0 || id >= dim) throw new RangeError(`token id ${id} does not fit in dim ${dim}`);
      k[i]![id] = 1;
      q[i]![id] = strength;
    });
  }
  return { q, k };
}
