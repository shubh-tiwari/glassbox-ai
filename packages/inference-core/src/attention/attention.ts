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
