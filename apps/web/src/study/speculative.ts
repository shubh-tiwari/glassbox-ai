import { specTokensPerRound } from "@glassbox/inference-core";
import type { AgentStage } from "./agents";

const perRound = specTokensPerRound(0.8, 4);

export const SPECULATIVE_STAGE: Omit<AgentStage, "id"> & { readonly id: "speculative-decoding" } = {
  id: "speculative-decoding",
  name: "Speculative decoding",
  questions: [
    {
      id: "spec-1",
      kind: "concepts",
      q: "What is speculative decoding, and why is it faster?",
      a: "A small draft model writes k tokens, and the large model checks them all in one pass. That works because generation is limited by memory bandwidth: each pass reads all the weights, and with one token per pass the arithmetic units are mostly idle. Checking k + 1 tokens reads the weights once, so it takes about as long as writing one.",
      follow: ["Why can the large model check k tokens at once, but not write k tokens at once?"],
    },
    {
      id: "spec-2",
      kind: "theory",
      q: "Show that speculative decoding does not change the output distribution.",
      a: "Let p be the large model's odds and q the draft's. A guess x is drawn with q(x) and kept with min(1, p(x)/q(x)), so it is written with probability min(p(x), q(x)). The rest, 1 − Σ min(p, q), is redrawn from max(0, p − q), normalised by that same amount. That adds max(0, p(x) − q(x)). The two sum to p(x) for every x.",
      follow: ["What does the rule become for greedy decoding? (Keep the guess if it is the large model's top token.)"],
    },
    {
      id: "spec-3",
      kind: "systems",
      q: "You turn on speculative decoding in production and throughput drops. Why?",
      a: "Large batches already keep the arithmetic busy, so checking extra tokens is no longer free, and every rejected guess displaces real work. The draft model also takes memory that could hold KV cache, so fewer requests fit. Use it at low load or for latency-critical traffic, and shorten or stop guessing as the batch grows.",
      follow: ["Which metric would you watch to switch it on and off?"],
    },
    {
      id: "spec-4",
      kind: "systems",
      q: "How do you choose the draft model and the number of guesses?",
      a: "Measure the acceptance rate on your own traffic. A guess only counts if all before it survived, so the gain from the k-th guess is aᵏ, while its cost stays the same. Predictable text such as code supports long guesses, open-ended text only a few. Try drafts of several sizes: a larger one is right more often but slower. Adapting k per request usually beats any fixed value.",
      follow: ["Why must the draft normally share the large model's tokenizer?"],
    },
    {
      id: "spec-5",
      kind: "concepts",
      q: "Can you speculate without a separate draft model?",
      a: "Yes. Prompt lookup copies what followed the same few tokens earlier in the context, which is almost free and strong for editing and summarising. Medusa adds extra output heads that predict several positions ahead. EAGLE trains a small layer on the large model's own hidden states. Some models are trained with multi-token prediction heads for this purpose.",
    },
  ],
  compute: [
    {
      id: "spec-c1",
      kind: "theory",
      q: "Each guess survives with chance 0.8 and a round makes 4 guesses. How many tokens does a round write on average?",
      answer: perRound,
      unit: "tokens",
      tolerance: 0.02,
      working: `1 + 0.8 + 0.64 + 0.512 + 0.4096 = ${perRound.toFixed(2)}. The 1 is the large model's own token.`,
    },
    {
      id: "spec-c2",
      kind: "systems",
      q: "In the same setup, one draft pass takes 10% as long as a large pass. How many times faster is this than writing one token per large pass?",
      answer: perRound / 1.4,
      unit: "×",
      tolerance: 0.02,
      working: `A round takes 4 × 0.1 + 1 = 1.4 large passes and writes ${perRound.toFixed(2)} tokens: ${perRound.toFixed(2)} ÷ 1.4 = ${(perRound / 1.4).toFixed(2)}.`,
    },
  ],
};
