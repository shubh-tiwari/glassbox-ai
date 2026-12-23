const renormalize = (probs: readonly number[], keep: ReadonlySet<number>) => {
  const sum = probs.reduce((total, p, i) => (keep.has(i) ? total + p : total), 0);
  return probs.map((p, i) => (keep.has(i) ? p / sum : 0));
};

/** Indices from most to least likely. Ties keep the lower index first. */
const ranked = (probs: readonly number[]) => probs.map((_, i) => i).sort((a, b) => probs[b]! - probs[a]! || a - b);

/** Top-k: keep the k most likely tokens, zero the rest, renormalize. */
export function topK(probs: readonly number[], k: number): number[] {
  if (!Number.isInteger(k) || k < 1) throw new RangeError(`k must be a positive integer (got ${k})`);
  return renormalize(probs, new Set(ranked(probs).slice(0, k)));
}

/** Top-p (nucleus): keep the smallest set of most-likely tokens whose probability reaches p. */
export function topP(probs: readonly number[], p: number): number[] {
  if (!(p > 0 && p <= 1)) throw new RangeError(`p must be in (0, 1] (got ${p})`);
  const keep = new Set<number>();
  let cumulative = 0;
  for (const i of ranked(probs)) {
    keep.add(i);
    cumulative += probs[i]!;
    if (cumulative >= p - 1e-12) break;
  }
  return renormalize(probs, keep);
}

/** Inverse-CDF draw: the index whose cumulative probability first exceeds u ∈ [0, 1). */
export function sampleIndex(probs: readonly number[], u: number): number {
  let cumulative = 0;
  let last = 0;
  for (let i = 0; i < probs.length; i++) {
    if (probs[i]! <= 0) continue;
    cumulative += probs[i]!;
    last = i;
    if (u < cumulative) return i;
  }
  return last;
}
