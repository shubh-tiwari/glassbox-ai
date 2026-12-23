import { softmax } from "../sampling/softmax.js";

/**
 * Fine-tuning a model that can give one of a few fixed answers.
 * The model is a list of scores; softmax(scores) are the answer probabilities. Gradients are exact.
 */
export type Pair = readonly [winner: number, loser: number];

const logSigmoid = (x: number) => (x > 0 ? -Math.log1p(Math.exp(-x)) : x - Math.log1p(Math.exp(x)));

export interface TuneStep {
  readonly scores: readonly number[];
  /** Loss before the step. */
  readonly loss: number;
}

/** Supervised fine-tuning: raise the log-probability of the demonstrated answers. `examples` are shares summing to 1. */
export function sftStep(scores: readonly number[], examples: readonly number[], learningRate: number): TuneStep {
  const p = softmax(scores);
  return {
    scores: scores.map((z, i) => z - learningRate * (p[i]! - examples[i]!)),
    loss: -examples.reduce((sum, e, i) => (e > 0 ? sum + e * Math.log(p[i]!) : sum), 0),
  };
}

export interface DpoOptions {
  readonly reference: readonly number[];
  readonly pairs: readonly Pair[];
  /** Share of labellers who preferred the winner. */
  readonly agreement: number;
  readonly beta: number;
}

/** Direct preference optimization, averaged over the pairs. With no pairs there is nothing to learn. */
export function dpoStep(scores: readonly number[], { reference, pairs, agreement, beta }: DpoOptions, learningRate: number): TuneStep {
  if (pairs.length === 0) return { scores, loss: 0 };
  const gradient = scores.map(() => 0);
  let loss = 0;
  for (const [w, l] of pairs) {
    const margin = beta * (scores[w]! - scores[l]! - (reference[w]! - reference[l]!));
    const s = 1 / (1 + Math.exp(-margin));
    loss -= agreement * logSigmoid(margin) + (1 - agreement) * logSigmoid(-margin);
    gradient[w]! += beta * (s - agreement);
    gradient[l]! -= beta * (s - agreement);
  }
  return { scores: scores.map((z, i) => z - (learningRate * gradient[i]!) / pairs.length), loss: loss / pairs.length };
}

/** KL(p ‖ q) in nats. */
export const klNats = (p: readonly number[], q: readonly number[]): number => p.reduce((sum, x, i) => (x > 0 ? sum + x * Math.log(x / q[i]!) : sum), 0);
