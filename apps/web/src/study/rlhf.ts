import type { AgentStage } from "./agents";

const chosen = 1 / (1 + Math.exp(-(2.1 - 0.6)));
const ratio = Math.exp(1.5 / 0.5);

export const RLHF_STAGE: Omit<AgentStage, "id"> & { readonly id: "rlhf" } = {
  id: "rlhf",
  name: "Reward models and RLHF",
  questions: [
    {
      id: "rl-1",
      kind: "concepts",
      q: "Walk through RLHF from start to end.",
      a: "Start with a model that was fine-tuned on good examples. Let it write several answers per prompt, and have people choose the better one of two. Train a reward model so that chosen answers score higher. Then let the model write new answers, score them, and shift it toward higher scores with a policy gradient method such as PPO. A KL penalty keeps it close to where it started. Finally, judge the result with people or tests, never with the reward it was trained on.",
      follow: ["Why pairs, and not marks from 1 to 10? (People use a scale differently, but they mostly agree on which of two is better.)"],
    },
    {
      id: "rl-2",
      kind: "theory",
      q: "Why does the true quality fall again while the reward keeps rising?",
      a: "The reward model is only an estimate, learned on answers like the ones people compared. Training searches for the answers it scores highest, so it also searches for its mistakes, and these are largest where it saw no data. At first both rise, because the estimate is mostly right. Later the gains come from errors, such as a taste for length or flattery. More labels and larger reward models delay this, but do not remove it.",
      follow: ["How would you notice it without knowing the true quality? (Fresh human comparisons, a second reward model that disagrees, and simple numbers such as answer length.)"],
    },
    {
      id: "rl-3",
      kind: "concepts",
      q: "When would you choose RLHF with a reward model, and when DPO?",
      a: "DPO trains on fixed pairs. It needs no reward model and no sampling, so it is simpler and cheaper, and a good first choice. A reward model pays off when you want feedback on answers the model writes during training, when you can combine it with other signals such as tests or safety scores, or when you want to rank answers at run time. The price is more moving parts: up to four models in memory, and a reward that can be cheated.",
      follow: ["Which four? (The policy, the frozen reference, the reward model and a value model.)"],
    },
    {
      id: "rl-4",
      kind: "systems",
      q: "After a round of RLHF, answers are twice as long and people are not happier. What do you do?",
      a: "Check whether the reward follows length: plot one against the other, and compare long and short answers of equal quality. If so, fix the data first. Collect pairs of similar length, tell labellers that length alone does not count, and label answers from the current model. Then subtract the effect of length from the reward or penalise length, and raise beta or go back to an earlier checkpoint. Judge the result with comparisons at equal length.",
      follow: ["What other shortcuts do reward models learn? (Lists and bold text, a confident tone, agreeing with the user.)"],
    },
    {
      id: "rl-5",
      kind: "theory",
      q: "What does PPO add to a plain policy gradient?",
      a: "It wants to use each batch of answers for several updates, since writing them is the slow part. But after an update, the batch no longer comes from the current model. PPO weights each answer by how much more likely it has become, and clips that ratio, commonly at 0.8 to 1.2, so that nothing is gained by moving further in one go. A value model predicts the expected reward, which makes the gradient less noisy.",
      follow: ["Clipping and the KL penalty both limit movement. What is the difference? (One limits a single update, the other the total distance from the start.)"],
    },
  ],
  compute: [
    { id: "rl-c1", kind: "theory", q: "A reward model gives answer A 2.1 and answer B 0.6. What chance does it give that people choose A, in percent?", answer: chosen * 100, unit: "%", tolerance: 0.01, working: `1 ÷ (1 + e^(−(2.1 − 0.6))) = 1 ÷ (1 + 0.223) = ${(chosen * 100).toFixed(1)}%. Only the difference counts.` },
    { id: "rl-c2", kind: "theory", q: "Two answers are equally likely before training. One has a reward 1.5 points higher, and beta is 0.5. How many times as likely is it after training to the end?", answer: ratio, unit: "times", tolerance: 0.02, working: `With a KL penalty, the best policy is start × e^(reward ÷ beta). The ratio is e^(1.5 ÷ 0.5) = e³ = ${ratio.toFixed(1)}.` },
  ],
};
