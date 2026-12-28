import { expertRoom, paramBudget, PARAM_MODELS } from "@glassbox/inference-core";
import type { AgentStage } from "./agents";

const mixtral = PARAM_MODELS["mixtral-8x7b"].design;
const budget = paramBudget(mixtral);
const expert = 3 * mixtral.hidden * mixtral.mlp;

export const MOE_STAGE: Omit<AgentStage, "id"> & { readonly id: "mixture-of-experts" } = {
  id: "mixture-of-experts",
  name: "Mixture of experts",
  questions: [
    {
      id: "moe-1",
      kind: "concepts",
      q: "What does a mixture-of-experts layer replace, and why bother?",
      a: "It replaces the feed-forward layer of a transformer block with several, plus a small router that picks the best few for each token. Attention stays shared. The model can hold many more weights while the work per token stays about the same, so for a fixed training budget it usually reaches a lower loss than a dense model.",
      follow: ["What do you pay for it? (Memory for all experts, communication between GPUs, and harder training.)"],
    },
    {
      id: "moe-2",
      kind: "theory",
      q: "Why do routers collapse onto a few experts, and how do you prevent it?",
      a: "An expert only learns from tokens it receives. One that is slightly better at the start gets more tokens, improves faster, and gets even more. Prevent it with an auxiliary loss that penalises uneven load, noise on the router scores, or a per-expert bias that is raised when the expert has too little work and lowered when it has too much. The bias affects only the choice, so it does not disturb the main loss.",
      follow: ["Perfectly even load is not the aim either. Why? (Some skills are simply needed more often.)"],
    },
    {
      id: "moe-3",
      kind: "systems",
      q: "What is the capacity factor, and what happens to tokens above it?",
      a: "Each expert gets a buffer of fixed size: tokens × experts per token ÷ experts × the factor. Tokens above it are dropped at that expert and pass only through the residual connection. A small factor saves memory and waiting but drops more. A large one wastes both. At inference, many servers avoid dropping altogether, because then the answer to one request would depend on what else is in the batch.",
      follow: ["Why can the same prompt give different outputs in different batches?"],
    },
    {
      id: "moe-4",
      kind: "systems",
      q: "How do you serve a mixture-of-experts model that does not fit on one GPU?",
      a: "Spread the experts over GPUs. For every layer, each GPU sends its tokens to the experts' GPUs and gets the results back, an all-to-all exchange. That needs a fast network and large batches, so that every expert has enough tokens to work efficiently. Copy the most popular experts to several GPUs to even out the load, since the step ends when the slowest is done.",
      follow: ["Why do these models suit large providers better than a single small server?"],
    },
    {
      id: "moe-5",
      kind: "concepts",
      q: "Does each expert become a specialist in a topic, such as maths or law?",
      a: "Mostly not in a way people would recognise. In published studies, experts tend to specialise in tokens and syntax, such as punctuation, numbers or verb endings, and routing is decided early and depends more on the token than on the subject. Finer experts, as in DeepSeek's models, specialise more. So do not expect to remove the 'law expert' and lose only law.",
    },
  ],
  compute: [
    { id: "moe-c1", kind: "theory", q: "Mixtral 8x7B has 32 layers with 8 experts each and uses 2 per token. One expert has 3 matrices of 4,096 × 14,336. How many billion weights sit idle for a given token?", answer: (budget.total - budget.used) / 1e9, unit: "billion", tolerance: 0.02, working: `One expert has 3 × 4,096 × 14,336 = ${(expert / 1e6).toFixed(0)} million weights. Idle: 6 × 32 × ${(expert / 1e6).toFixed(0)} million = ${((budget.total - budget.used) / 1e9).toFixed(1)} billion.` },
    { id: "moe-c2", kind: "systems", q: "A batch has 4,096 tokens. There are 64 experts, 2 per token, and the capacity factor is 1.25. How many tokens fit in one expert's buffer?", answer: expertRoom(4096, 2, 64, 1.25), unit: "tokens", tolerance: 0, working: `4,096 × 2 ÷ 64 = 128 is an even share. 128 × 1.25 = ${expertRoom(4096, 2, 64, 1.25)}.` },
  ],
};
