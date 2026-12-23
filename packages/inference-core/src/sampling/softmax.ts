/**
 * softmax(z / T): probabilities from logits at temperature T.
 * Subtracts the maximum first so large logits cannot overflow.
 */
export function softmax(logits: readonly number[], temperature = 1): number[] {
  if (logits.length === 0) throw new RangeError("softmax needs at least one logit");
  if (!(temperature > 0)) throw new RangeError(`temperature must be > 0 (got ${temperature}); use argmax for greedy decoding`);
  const scaled = logits.map((z) => z / temperature);
  const peak = Math.max(...scaled);
  const weights = scaled.map((z) => Math.exp(z - peak));
  const sum = weights.reduce((a, b) => a + b, 0);
  return weights.map((w) => w / sum);
}

/** Shannon entropy in bits. 2^entropy is the number of equally likely choices with the same uncertainty. */
export function entropyBits(probs: readonly number[]): number {
  return probs.reduce((sum, p) => (p > 0 ? sum - p * Math.log2(p) : sum), 0);
}
