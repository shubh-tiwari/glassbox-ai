import { PARAM_MODELS, paramBudget } from "@glassbox/inference-core";
import type { AgentStage } from "./agents";

const llama = PARAM_MODELS["llama3.1-8b"].design;
const mlpLayer = 3 * llama.hidden * llama.mlp;

export const PARAMETER_STAGE: Omit<AgentStage, "id"> & { readonly id: "parameter-budget" } = {
  id: "parameter-budget",
  name: "Parameter budget",
  questions: [
    {
      id: "pb-1",
      kind: "concepts",
      q: "Where are most of the parameters in a typical language model?",
      a: "In the feed-forward layers: 70% to 80% in the Llama 3.1 models. Attention holds about 17%, and the embedding and output tables hold the rest. In small models the tables take a much larger share, because the vocabulary does not shrink with the model.",
      follow: ["What do the feed-forward layers do that attention cannot?"],
    },
    {
      id: "pb-2",
      kind: "theory",
      q: "You double a model's hidden size. What happens to its parameters, its KV cache and its compute per token?",
      a: "Layer weights grow about four times, because both sides of each matrix double. Compute per token grows with the weights used, so about four times too. The KV cache only doubles, since it stores one key and one value vector per token, and that only if the key/value heads double as well. The vocabulary tables also only double.",
      follow: ["And if you double the number of layers instead?"],
    },
    {
      id: "pb-3",
      kind: "concepts",
      q: "What does it mean to tie the embeddings, and when is it worth it?",
      a: "The output layer reuses the input embedding table instead of having its own. It saves vocabulary × hidden size weights. For a model under a billion parameters that can be a fifth of the total, so it is common there. Large models save only a percent or two and usually keep separate tables, which gives them more freedom.",
    },
    {
      id: "pb-4",
      kind: "systems",
      q: "A mixture-of-experts model has 47 billion parameters and uses 13 billion per token. Which number matters for what?",
      a: "Memory follows the 47 billion: every expert must be loaded, because any token may need any of them. Compute per token follows the 13 billion. So it can generate about as cheaply as a 13B model but needs the memory of a 47B one. It pays off with large batches on many GPUs, where every expert stays busy.",
      follow: ["What goes wrong if the router sends most tokens to the same expert?"],
    },
    {
      id: "pb-5",
      kind: "theory",
      q: "Given a fixed parameter budget, would you make a model wider or deeper?",
      a: "Families usually grow both together. Depth adds steps of processing, but those run one after another, so it adds delay and makes training harder to keep stable. Width runs in parallel and suits GPUs, but its cost grows with the square. Within a sensible range the exact ratio matters less than total size and training data.",
    },
  ],
  compute: [
    { id: "pb-c1", kind: "theory", q: "A layer has hidden size 4,096 and a feed-forward width of 14,336, with three matrices and no biases. How many million weights does its feed-forward part have?", answer: mlpLayer / 1e6, unit: "million", tolerance: 0.02, working: `3 × 4,096 × 14,336 = ${mlpLayer.toLocaleString("en-US")}. Thirty-two of these layers make 5.6 billion, 70% of Llama 3.1 8B.` },
    { id: "pb-c2", kind: "systems", q: "A model has 8.03 billion parameters. How many GB (10⁹ bytes) do its weights take at 4 bits each?", answer: paramBudget(llama).total / 2 / 1e9, unit: "GB", tolerance: 0.02, working: "8.03 billion × 4 bits ÷ 8 = 4.0 GB, before the small overhead of the quantization scales." },
  ],
};
