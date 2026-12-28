import type { AgentStage } from "./agents";

const alone = 200e9 / ((70e9 * 4.5) / 8);

export const QUANTIZATION_STAGE: Omit<AgentStage, "id"> & { readonly id: "quantization" } = {
  id: "quantization",
  name: "Quantization",
  questions: [
    {
      id: "qz-1",
      kind: "concepts",
      q: "Why does a 4-bit model write faster than the same model in 16 bits?",
      a: "Because writing one token at a time is limited by memory, not arithmetic. Every token needs every weight, so the chip reads the whole model once per token. At a quarter of the size that takes about a quarter of the time. The arithmetic stays the same, and turning the weights back into 16 bits even adds a little.",
      follow: ["When does this stop working? (With large batches or long prompts, where the arithmetic takes longer than the reading.)"],
    },
    {
      id: "qz-2",
      kind: "theory",
      q: "What does GPTQ do that rounding to nearest does not?",
      a: "Rounding to nearest makes the error of each weight small. GPTQ makes the error of the layer's output small, on example inputs. It rounds the weights one input at a time, and after each one moves the weights that are still free to make up for the error. That works because inputs are correlated: one weight can stand in for part of another. The examples only supply those correlations; nothing is trained by backpropagation.",
      follow: ["Why can it do little for a layer with two unrelated inputs?"],
    },
    {
      id: "qz-3",
      kind: "theory",
      q: "When is a zero point worth it?",
      a: "When the numbers are not spread evenly around zero. Values after ReLU are never negative, so symmetric levels leave half of the codes unused, which wastes a full bit. A zero point shifts the levels to where the numbers are. Weights are roughly symmetric, so they usually go without it: multiplying whole numbers is simpler when the weights have no offset.",
      follow: ["Why should 0 itself always be a level? (Padding and the zeros after ReLU would otherwise carry an error everywhere.)"],
    },
    {
      id: "qz-4",
      kind: "systems",
      q: "A model with 8-bit activations does well in your tests, but gives poor answers to customers writing in another language. What do you suspect?",
      a: "The calibration set. The range of the activations was measured on examples, and text of another kind can produce larger values, which are clipped. Collect examples from real traffic, in all languages and lengths, and calibrate again. Compare the share of clipped values per layer for good and bad requests to confirm it. Setting the range for each request at run time also fixes it, at some cost in speed.",
      follow: ["Why not simply choose a very wide range? (The levels get farther apart, so ordinary values lose precision.)"],
    },
    {
      id: "qz-5",
      kind: "systems",
      q: "Your 3-bit model is slightly too inaccurate, and 4 bits do not fit. What can you try?",
      a: "Spend the bits unevenly. Quantize one layer at a time and measure how much the output changes, then keep the sensitive layers in 8 bits; small ones cost next to nothing. Use finer scales, per row or per group, and count what they add. Use a method that looks at the outputs, such as GPTQ or AWQ. Then test on your own tasks, not only on perplexity: rare skills such as arithmetic or long contexts often suffer first.",
    },
  ],
  compute: [
    { id: "qz-c1", kind: "systems", q: "A 70B model is stored in 4 bits, with a 16-bit scale for every 32 weights. The memory delivers 200 GB/s. How many tokens per second can a single user expect at most?", answer: alone, unit: "tokens/s", tolerance: 0.02, working: `4 + 16 ÷ 32 = 4.5 bits. 70 × 10⁹ × 4.5 ÷ 8 = 39.4 GB per token. 200 ÷ 39.4 = ${alone.toFixed(1)}.` },
    { id: "qz-c2", kind: "systems", q: "A 7B model in 4 bits runs on a chip with 100 GB/s and 1 trillion operations per second. Each token takes 2 operations per weight. From how many answers at once does the arithmetic, not the memory, set the speed?", answer: 1e12 * (3.5e9 / 100e9) / 14e9, unit: "answers", tolerance: 0.02, working: "Reading takes 3.5 GB ÷ 100 GB/s = 35 ms. One answer needs 14 billion operations, so 14 ms. 35 ÷ 14 = 2.5, so from 3 answers on." },
  ],
};
