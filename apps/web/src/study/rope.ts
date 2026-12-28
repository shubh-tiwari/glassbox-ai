import type { AgentStage } from "./agents";

export const ROPE_STAGE: Omit<AgentStage, "id"> & { readonly id: "position-encoding" } = {
  id: "position-encoding",
  name: "Position encoding (RoPE)",
  questions: [
    {
      id: "rope-1",
      kind: "concepts",
      q: "Why does a transformer need position encoding at all?",
      a: "Attention is a weighted sum over a set. Shuffle the earlier tokens and each one gets the same weight as before, so the result for the last token is the same. A causal mask only limits which tokens are visible, not their order. Something must tie each token to its place: a vector added to the embedding, a bias added to the scores, or a rotation of queries and keys.",
      follow: ["Would a deep causal model without any encoding learn nothing about order? (It can learn some: the mask makes each position see a different number of tokens.)"],
    },
    {
      id: "rope-2",
      kind: "theory",
      q: "Show that RoPE scores depend only on the distance between two tokens.",
      a: "RoPE multiplies the query at position m by a rotation R(m) and the key at n by R(n). The score is (R(m)q)ᵀ(R(n)k) = qᵀR(m)ᵀR(n)k. Rotations in the same plane combine by adding angles, and a transpose turns the other way, so R(m)ᵀR(n) = R(n − m). Only the distance is left. Rotations also keep lengths, so the size of q and k does not change.",
      follow: ["Why are values not rotated? (Position only has to decide where to look, not change what is read.)"],
    },
    {
      id: "rope-3",
      kind: "theory",
      q: "What does the base do, and why do long-context models raise it?",
      a: "Pair i turns by base^(−2i/d) per position, so the base sets how slow the slowest pairs are. If they are too fast for the text, they come round again and far words can look near. A larger base keeps them within one turn over a longer text. The cost is that fewer pairs are left to separate near words, and a model has to be trained, or trained further, with the new base.",
      follow: ["Llama 3 uses 500,000 where Llama 2 used 10,000. Why could it afford that? (Each head has 64 pairs, so many are still fast.)"],
    },
    {
      id: "rope-4",
      kind: "systems",
      q: "Your model was trained on 8,000 tokens. Users want 32,000. What are your options?",
      a: "Without a change, slow pairs reach angles never seen in training and quality collapses. Position interpolation divides all positions by 4, which keeps angles familiar but blurs neighbours, so it needs some fine-tuning. YaRN and Llama 3.1 slow down only the slow pairs, which works better with little training. Then test on long tasks, not just perplexity, and check that KV cache memory allows it.",
      follow: ["Why is a needle-in-a-haystack test not enough?"],
    },
    {
      id: "rope-5",
      kind: "systems",
      q: "A model writes well without a KV cache, but nonsense with one. Where do you look first?",
      a: "At the positions. With a cache, each step feeds only the newest token, and code that counts positions from the start of the input gives it position 0 every time. It must be the number of tokens already cached. Left padding causes a similar bug in batches: positions must skip the padding. A quick test is to compare the scores with and without the cache for one sequence.",
      follow: ["Weights load without an error but the output is still wrong. What about RoPE could differ? (Some code pairs neighbouring numbers, other code pairs the two halves.)"],
    },
  ],
  compute: [
    { id: "rope-c1", kind: "theory", q: "A head has 128 dimensions and base 10,000. How many positions does its fastest pair need for one full turn?", answer: 2 * Math.PI, unit: "positions", tolerance: 0.02, working: "The first pair turns by 10,000⁰ = 1 radian per position, whatever the base or the size. A full turn is 2π ≈ 6.28 radians." },
    { id: "rope-c2", kind: "theory", q: "A pair turns by 0.001 radians per position, and training texts had 4,096 tokens. By what factor do you slow it down so that a 32,768-token text ends at the same angle?", answer: 8, unit: "times", tolerance: 0.01, working: "It reached 0.001 × 4,096 ≈ 4.1 radians in training. For the same angle at 32,768 tokens, the speed must fall by 32,768 ÷ 4,096 = 8." },
  ],
};
