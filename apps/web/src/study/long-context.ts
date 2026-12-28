import { longCacheGiB } from "@glassbox/inference-core";
import type { AgentStage } from "./agents";

const mixed = longCacheGiB(65536, 8, 40, 2048);

export const LONG_CONTEXT_STAGE: Omit<AgentStage, "id"> & { readonly id: "long-context" } = {
  id: "long-context",
  name: "Long-context attention",
  questions: [
    {
      id: "lc-1",
      kind: "theory",
      q: "A model has 32 layers, and each sees a window of 4,096 tokens. Can it use a fact from 100,000 tokens ago?",
      a: "On paper a path exists: each layer reaches 4,095 tokens further back, so 32 layers cover about 131,000. In practice, hardly. The fact would have to be copied from token to token some 25 times, and every one of those tokens must spend space on it without knowing that it will be needed. The covered distance is an upper limit. How far a model really remembers can only be tested.",
      follow: ["How does one full layer change this? (The token that asks can look straight at the fact.)"],
    },
    {
      id: "lc-2",
      kind: "concepts",
      q: "Why do some models mix window layers with a few full layers?",
      a: "Much of what a layer does is local: grammar, names just mentioned, the current line of code. A window is enough for that, and its cost per token does not grow. Looking something up far back needs a direct view, but not in every layer. A few full layers are enough for it. Spread them over the depth of the model, so that a second lookup can build on the first. For long texts, cost and memory then come almost only from the full layers.",
      follow: ["Which would you make full, early or late layers? (Late ones know the question better, but a chain of lookups needs more than one.)"],
    },
    {
      id: "lc-3",
      kind: "systems",
      q: "A model card says 128,000 tokens of context. How do you find out what it can really use?",
      a: "Hide facts at different depths in texts of different lengths and ask for them. But finding one odd sentence is the easy case. Add facts that must be combined, near copies that mislead, and questions in other words than the text. Then draw accuracy against length and position, and compare with a short prompt that holds only the needed parts. Use the length where quality still holds, not the one where the model stops with an error.",
      follow: ["Positions were stretched so that a model trained on 8,000 tokens accepts 128,000. What can go wrong? (It accepts them, but without training on long texts it may still ignore most of them.)"],
    },
    {
      id: "lc-4",
      kind: "theory",
      q: "A chat runs for hours with a window cache. When the very first tokens drop out, the answers turn to nonsense. Why?",
      a: "Attention weights must add up to 1, even when nothing is worth looking at. Many models learn to put the spare weight on the first tokens, where it does no harm. Once these are gone, that weight lands on tokens with real content and disturbs everything. The cure is cheap: always keep the first few tokens next to the window. That keeps the text fluent. It does not bring back what was dropped.",
      follow: ["Would a model that was trained with windows need this? (Less so, since it never could rely on the first tokens.)"],
    },
    {
      id: "lc-5",
      kind: "systems",
      q: "FlashAttention made long texts practical. Does it make windows unnecessary?",
      a: "No. It calculates exactly the same full attention, but in tiles that fit the GPU's fast memory, and never writes the large table of weights to slow memory. So the memory for that table is gone and it runs much faster. The number of looks still grows with the square of the length, and the cache for keys and values is as large as before. Windows reduce both, but they change the model.",
      follow: ["Can you add a window to a model that was trained with full attention? (You can, but you should expect to train it further.)"],
    },
  ],
  compute: [
    { id: "lc-c1", kind: "systems", q: "A model has 48 layers: 8 are full, 40 see a window of 2,048 tokens. One token takes 4 KiB of keys and values in each layer. How many GiB does a text of 65,536 tokens take?", answer: mixed, unit: "GiB", tolerance: 0.02, working: `Full: 8 × 65,536 × 4 KiB = 2 GiB. Windows: 40 × 2,048 × 4 KiB = 0.31 GiB. Together ${mixed.toFixed(2)} GiB. With 48 full layers it would be 12 GiB.` },
    { id: "lc-c2", kind: "theory", q: "Every layer sees a window of 512 tokens, the token itself included. How many layers does it take at least until a fact can come from 10,000 tokens back?", answer: 20, unit: "layers", tolerance: 0.001, working: "Each layer reaches 511 tokens further back. 10,000 ÷ 511 = 19.6, so 20 layers." },
  ],
};
