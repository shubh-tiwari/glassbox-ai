import { rateAt } from "@glassbox/inference-core";
import type { AgentStage } from "./agents";

const rate = 3e-4 * rateAt("warmupCosine", 5500, 10000, 1000);

export const OPTIMIZERS_STAGE: Omit<AgentStage, "id"> & { readonly id: "optimizers" } = {
  id: "optimizers",
  name: "Optimizers and schedules",
  questions: [
    {
      id: "opt-1",
      kind: "concepts",
      q: "What does Adam do that SGD with momentum does not?",
      a: "Both keep a running mean of the gradients. Adam also keeps a running mean of their squares, and divides each weight's step by its square root. So every weight moves by roughly the learning rate, whether its gradients are tiny or huge. That makes one rate work across layers with very different gradients, and makes the result independent of how the loss is scaled.",
      follow: ["What does it cost? (Two extra numbers per weight, often more memory than the weights themselves.)", "Why divide the means by 1 − βᵗ? (They start at zero and would be too small at first.)"],
    },
    {
      id: "opt-2",
      kind: "theory",
      q: "What is the difference between Adam with L2 regularisation and AdamW?",
      a: "L2 adds a multiple of the weight to its gradient. Adam then divides that by the gradient's typical size, so weights with large gradients are hardly decayed at all. AdamW leaves the gradient alone and shrinks each weight directly, by rate × decay × weight. Every weight decays at the same relative speed, and the decay can be tuned separately from the rest.",
      follow: ["Which parameters do people usually leave out of the decay? (Biases, norms, and sometimes embeddings.)"],
    },
    {
      id: "opt-3",
      kind: "concepts",
      q: "Why do large models start with a warm-up?",
      a: "At the start the weights are random, gradients are large and change direction quickly, and Adam's averages rest on a handful of samples. Full-size steps can push the model into a region it does not recover from. A rate that grows over the first few hundred or thousand steps gets past this phase. The benefit is larger with big batches and high peak rates.",
      follow: ["After resuming from a checkpoint the loss jumps. What may be missing? (The optimizer state, or the step count of the schedule.)"],
    },
    {
      id: "opt-4",
      kind: "systems",
      q: "The loss of a long training run suddenly spikes to NaN. What do you do?",
      a: "Go back to a checkpoint before the spike and look at the gradient norm just before it. A sudden jump suggests a bad batch or a rate that is too high; replay that batch to check. Clip the gradient norm, commonly at 1, and skip steps where it is not finite. If spikes return, lower the peak rate or lengthen the warm-up. Also rule out number format limits, such as overflow in 16-bit floats without loss scaling.",
      follow: ["Should you clip before or after averaging the gradients of all GPUs? (After, so that every GPU takes the same step.)"],
    },
    {
      id: "opt-5",
      kind: "systems",
      q: "You double the batch size. What happens to the learning rate?",
      a: "The gradient gets less noisy, so you can usually take larger steps. For SGD a common rule is to double the rate as well. For Adam, multiplying by √2 is a common start, because the noise falls by that factor. Neither rule holds forever: beyond some batch size the noise no longer limits you, and more data per step gives nothing. Test a few rates on short runs, and keep the warm-up.",
    },
  ],
  compute: [
    { id: "opt-c1", kind: "systems", q: "A model has 13 billion parameters. Adam keeps two 32-bit numbers for each. How many GB is that, with 1 GB = 10⁹ bytes?", answer: 104, unit: "GB", tolerance: 0.01, working: "13 × 10⁹ × 2 × 4 bytes = 104 GB. The weights themselves take 26 GB in 16 bits." },
    {
      id: "opt-c2",
      kind: "theory",
      q: "A run of 10,000 steps warms up over 1,000 steps to a rate of 3 × 10⁻⁴, then falls to zero along a cosine. What is the rate at step 5,500, in units of 10⁻⁴?",
      answer: rate * 1e4,
      unit: "× 10⁻⁴",
      tolerance: 0.01,
      working: "Step 5,500 is (5,500 − 1,000) ÷ 9,000 = half of the way down. (1 + cos(π ÷ 2)) ÷ 2 = 0.5, so the rate is 0.5 × 3 = 1.5.",
    },
  ],
};
