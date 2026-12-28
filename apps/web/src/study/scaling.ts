import type { AgentStage } from "./agents";

const size = Math.sqrt(1e24 / (6 * 20));
const hours = (6 * 70e9 * 1.4e12) / 4e14 / 3600;

export const SCALING_STAGE: Omit<AgentStage, "id"> & { readonly id: "scaling-laws" } = {
  id: "scaling-laws",
  name: "Scaling laws",
  questions: [
    {
      id: "sl-1",
      kind: "concepts",
      q: "What did the Chinchilla paper change about how models are trained?",
      a: "It asked how to split a fixed training budget between model size and tokens. Earlier models such as GPT-3 and Gopher were made large and read only about 300 billion tokens. Chinchilla found that size and data should grow about equally, near 20 tokens per parameter. Its 70B model read 1.4 trillion tokens on the same budget as the 280B Gopher, and was better at almost everything.",
      follow: ["Why did the earlier law (Kaplan et al. 2020) favour size? (Among other things, every run used the same learning-rate schedule, so short runs were judged too early.)"],
    },
    {
      id: "sl-2",
      kind: "systems",
      q: "You will train a model that millions of people use every day. Do you follow the best split?",
      a: "Usually not. The best split only minimises the cost of training. Every token the model writes later costs about 2 operations per parameter, so with a lot of traffic a smaller model trained on far more tokens is cheaper in total, even though it needs more operations to reach the same quality. That is why models like Llama 3 8B read 15 trillion tokens, about 1,900 per parameter. Estimate the traffic, and choose the size with the lowest cost over the model's whole life.",
      follow: ["What limits how far you can go? (Available text, and the extra training time before you can ship.)"],
    },
    {
      id: "sl-3",
      kind: "theory",
      q: "Why does a tenfold budget go roughly half to size and half to data?",
      a: "At the best split, one more parameter and one more token lower the loss equally per operation. With loss = E + A/N^α + B/D^β and N·D fixed by the budget, this gives N growing like C^(β/(α+β)) and D like C^(α/(α+β)). The fitted exponents are close to each other, about 0.35 and 0.37, so each gets about half: tenfold the budget means about 3.3 times the size and 3.1 times the tokens.",
      follow: ["What happens to the best ratio if data gets better, so that β grows? (Data gets less of each step, and models can be larger.)"],
    },
    {
      id: "sl-4",
      kind: "systems",
      q: "How do you run the small experiments before a big training run, and what can go wrong?",
      a: "Train a few dozen models over a range of sizes and budgets, a hundred to a thousand times smaller than the big run, with the same data mix, tokenizer and architecture. Tune the learning rate for each size, and let each run's schedule end when it does. Fit the law, check it on a run you left out, and only then extrapolate. Errors grow with the distance: noise in the runs, hyperparameters that do not transfer, and a law of the loss says little about specific abilities.",
      follow: ["How would you know the fit is wrong before the big run ends? (Compare the big run's loss curve with the prediction early on.)"],
    },
    {
      id: "sl-5",
      kind: "concepts",
      q: "What do you do when there is no more new text to train on?",
      a: "Read the same text again: up to about four passes is almost as good as new text, after that each pass is worth less. Filter better, so that the tokens you have teach more. Add other languages, code, or text from images and speech. Generate text with other models, carefully, since a model trained on its own output loses variety. And spend the remaining budget on size instead of tokens.",
      follow: ["Why can repeated text hurt a large model more than a small one? (It memorises the repeats.)"],
    },
  ],
  compute: [
    { id: "sl-c1", kind: "theory", q: "A budget of 10²⁴ operations, with training costing 6 operations per parameter per token. At 20 tokens per parameter, how many billion parameters?", answer: size / 1e9, unit: "B", tolerance: 0.02, working: `6 × N × 20 N = 10²⁴, so N = √(10²⁴ ÷ 120) = ${(size / 1e9).toFixed(1)} billion, reading ${((20 * size) / 1e12).toFixed(1)} trillion tokens.` },
    { id: "sl-c2", kind: "systems", q: "A 70B model reads 1.4 trillion tokens. A GPU does 4 × 10¹⁴ useful operations a second. How many GPU hours, in thousands?", answer: hours / 1000, unit: "thousand hours", tolerance: 0.02, working: `6 × 70 × 10⁹ × 1.4 × 10¹² = 5.88 × 10²³ operations. ÷ 4 × 10¹⁴ = 1.47 × 10⁹ seconds = ${Math.round(hours).toLocaleString("en-US")} hours.` },
  ],
};
