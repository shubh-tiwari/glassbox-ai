import { softmax } from "../sampling/softmax.js";

/** A corpus reduced to what a bigram model can learn from: how often each token follows each other token. */
export interface BigramData {
  readonly vocab: readonly string[];
  /** counts[a][b] = times token b follows token a. */
  readonly counts: readonly (readonly number[])[];
  readonly pairs: number;
}

/** Pass `vocab` to count held-out text against a vocabulary fixed by the training text. */
export function bigramData(tokens: readonly string[], vocab: readonly string[] = [...new Set(tokens)]): BigramData {
  if (tokens.length < 2) throw new RangeError("need at least two tokens");
  const unknown = tokens.find((t) => !vocab.includes(t));
  if (unknown !== undefined) throw new RangeError(`"${unknown}" is not in the vocabulary`);
  const index = new Map(vocab.map((t, i) => [t, i]));
  const counts = vocab.map(() => vocab.map(() => 0));
  for (let i = 0; i + 1 < tokens.length; i++) counts[index.get(tokens[i]!)!]![index.get(tokens[i + 1]!)!]!++;
  return { vocab, counts, pairs: tokens.length - 1 };
}

export const zeroLogits = (size: number): number[][] => Array.from({ length: size }, () => new Array<number>(size).fill(0));

/** p(next | current) for every current token. */
export const bigramProbs = (logits: readonly (readonly number[])[]): number[][] => logits.map((row) => softmax(row));

/** Mean cross-entropy over all pairs, in nats. */
export function bigramLoss(logits: readonly (readonly number[])[], data: BigramData): number {
  const probs = bigramProbs(logits);
  let total = 0;
  data.counts.forEach((row, a) => row.forEach((count, b) => count && (total -= count * Math.log(probs[a]![b]!))));
  return total / data.pairs;
}

/**
 * One step of full-batch gradient descent.
 * For row a the gradient of the mean loss is (n_a · p_a − counts_a) ÷ pairs, where n_a is how often a occurs as context.
 */
export function bigramStep(logits: readonly (readonly number[])[], data: BigramData, learningRate: number): number[][] {
  const probs = bigramProbs(logits);
  return logits.map((row, a) => {
    const seen = data.counts[a]!.reduce((s, c) => s + c, 0);
    return row.map((w, b) => w - (learningRate * (seen * probs[a]![b]! - data.counts[a]![b]!)) / data.pairs);
  });
}

/** The lowest loss any bigram model can reach on this data: the conditional entropy of the counts. */
export function entropyFloor(data: BigramData): number {
  let total = 0;
  for (const row of data.counts) {
    const seen = row.reduce((s, c) => s + c, 0);
    for (const count of row) if (count) total -= count * Math.log(count / seen);
  }
  return total / data.pairs;
}

export interface TrainingRun {
  /** logits[t] is the model after t steps. */
  readonly logits: readonly (readonly (readonly number[])[])[];
  readonly trainLoss: readonly number[];
  readonly heldOutLoss: readonly number[];
}

/** Gradient descent from all-zero logits, recording the model and both losses after every step. */
export function trainBigram(train: BigramData, heldOut: BigramData, learningRate: number, steps: number): TrainingRun {
  const logits: number[][][] = [zeroLogits(train.vocab.length)];
  for (let t = 0; t < steps; t++) logits.push(bigramStep(logits[t]!, train, learningRate));
  return { logits, trainLoss: logits.map((w) => bigramLoss(w, train)), heldOutLoss: logits.map((w) => bigramLoss(w, heldOut)) };
}
