import { GiB, storedBits } from "@glassbox/inference-core";
import type { AgentStage } from "./agents";

const doubled = storedBits({ format: "nf4", block: 64, double: true });
const frozen = (32e9 * storedBits({ format: "nf4", block: 64, double: false })) / 8 / GiB;

export const QLORA_STAGE: Omit<AgentStage, "id"> & { readonly id: "qlora" } = {
  id: "qlora",
  name: "QLoRA",
  questions: [
    {
      id: "ql-1",
      kind: "concepts",
      q: "What does QLoRA add to LoRA?",
      a: "LoRA already removes gradients and optimizer state for the frozen weights, so what is left is the frozen weights themselves. QLoRA stores those in 4 bits with NF4 levels, stores the scales in 8 bits, and keeps the adapters in higher precision. The frozen part shrinks about four times, enough to fine-tune a 65B model on one 48 GB GPU.",
      follow: ["What do you pay for it? (Slower steps: the weights are turned back into 16 bits in every pass.)"],
    },
    {
      id: "ql-2",
      kind: "theory",
      q: "Rounding has a gradient of zero almost everywhere. Why can QLoRA still train with backpropagation?",
      a: "Because it never needs the gradient of the rounding. The 4-bit weights are constants. In the backward pass they are turned back into 16 bits and used to carry the error to the layer before, like any frozen matrix. Gradients are only computed for the adapters, which are ordinary floating-point numbers. Training the quantized weights themselves would need a trick such as the straight-through estimator.",
    },
    {
      id: "ql-3",
      kind: "theory",
      q: "Why does NF4 use unevenly spaced levels?",
      a: "Trained weights are roughly bell-shaped around zero. Levels placed at evenly spaced quantiles of a normal distribution are each used about equally often, so all 4 bits carry information. With even spacing the outer levels are nearly empty while many weights crowd onto the few in the middle. The levels are a fixed table of 16 numbers, scaled by each block's largest weight.",
      follow: ["When would even spacing be the better choice? (When values are spread evenly, or the hardware multiplies integers directly.)"],
    },
    {
      id: "ql-4",
      kind: "systems",
      q: "You merge a QLoRA adapter into the original 16-bit model, and answers change slightly. Why, and what can you do?",
      a: "The adapter was trained on top of the rounded weights, and part of what it learned repairs that rounding. On the original weights there is nothing to repair, so the repair becomes a small error. Usually it is harmless, but measure it. You can serve the 4-bit base with the adapter kept separate, or merge into the 4-bit base turned back into 16 bits. If you quantize again after merging, that adds a new rounding error, so test the final file.",
      follow: ["Which version should your evals run on?"],
    },
    {
      id: "ql-5",
      kind: "systems",
      q: "The weights take 6 GiB, yet QLoRA runs out of memory on a 24 GiB GPU. Where do you look?",
      a: "At the activations. Quantizing does nothing for them, and they grow with batch size, sequence length and depth. Turn on gradient checkpointing, use smaller batches with gradient accumulation, and shorten or pack the sequences. Look for one very long example, since peak memory follows the longest batch. Also check that the embeddings and output layer were not converted to 32 bits.",
      follow: ["What does gradient checkpointing cost? (Roughly one more forward pass.)"],
    },
  ],
  compute: [
    { id: "ql-c1", kind: "systems", q: "Weights are stored in 4 bits, with one 8-bit scale per 64 weights and one 32-bit number per 256 scales. How many bits does a weight take in total?", answer: doubled, unit: "bits", tolerance: 0.001, working: `4 + 8 ÷ 64 + 32 ÷ (64 × 256) = 4 + 0.125 + 0.002 = ${doubled.toFixed(3)}. With 32-bit scales it would be 4.5.` },
    { id: "ql-c2", kind: "systems", q: "You store 32 billion weights in 4 bits, with one 32-bit scale per 64 weights. How many GiB is that?", answer: frozen, unit: "GiB", tolerance: 0.02, working: `4 + 32 ÷ 64 = 4.5 bits each. 32 × 10⁹ × 4.5 ÷ 8 ÷ 2³⁰ = ${frozen.toFixed(1)} GiB.` },
  ],
};
