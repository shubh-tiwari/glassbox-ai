import type { AgentStage } from "./agents";

const spread = Math.sqrt((4 / 16) * (12 / 16));
const useful = (1 - 0.95 ** 16 - 0.05 ** 16) * 100;

export const GRPO_STAGE: Omit<AgentStage, "id"> & { readonly id: "grpo" } = {
  id: "grpo",
  name: "GRPO for reasoning",
  questions: [
    {
      id: "gr-1",
      kind: "concepts",
      q: "What does GRPO do differently from PPO?",
      a: "PPO trains a value model that predicts the reward, and compares each answer with that prediction. GRPO drops the value model. It writes several answers to the same question and compares each with the mean of its group, divided by the group's spread. That saves a model about as large as the policy, and there is no critic to train badly. The price is that every question needs many answers. The clip and the KL penalty stay.",
      follow: ["Does GRPO need rewards that a program can check? (No, a reward model works too. But it became known with checked answers.)"],
    },
    {
      id: "gr-2",
      kind: "systems",
      q: "Your GRPO run shows no progress: the share of right answers stays at 1%. What do you look at?",
      a: "First, how many groups have both right and wrong answers. At 1% and groups of 8, only 8 in 100 do, so almost every batch teaches nothing. Start with easier questions, or mix in some that are solved 20 to 80% of the time, and raise difficulty as it learns. Larger groups help too. Then read some answers: perhaps they are right, but the checker cannot parse them, or they are cut off at the length limit.",
      follow: ["When do you remove a question from the training set? (When the model always gets it right, since it only costs time then.)"],
    },
    {
      id: "gr-3",
      kind: "systems",
      q: "You train a coding model with unit tests as the reward. How can it cheat, and what do you do?",
      a: "It can return the expected values for the known test inputs, change or skip the tests, catch every exception, or end the program with a success code. So keep the tests out of its reach: hidden inputs, read-only files, a sandbox, and a result that is read from outside the program. Check that the number of tests is right. And read the best-scoring answers often, because a new trick looks like fast progress.",
      follow: ["The score jumps from 40 to 90% overnight. What do you do first?"],
    },
    {
      id: "gr-4",
      kind: "theory",
      q: "Why does the length of the answers often grow during this training, and is that good?",
      a: "Nobody rewards length. Longer reasoning is simply right more often, because each step is easier and a mistake can still be noticed. So the habit spreads. It is good as long as accuracy grows with it. Later it can turn into repetition that only costs money. A small charge per token helps, but if wrong answers pay it too, a group without any right answer teaches the model to give up quickly.",
      follow: ["What does a fixed length limit do to the group? (Answers that are cut off count as wrong, so it also pushes toward shorter ones.)"],
    },
    {
      id: "gr-5",
      kind: "theory",
      q: "GRPO divides by the spread of the group. What does that change?",
      a: "Every group with a difference gets the same total weight, whatever the size of the rewards. A lone right answer among 16 gets almost +4, so rare successes count strongly. But it also blows up tiny differences: if all answers are right and differ only in a small length charge, that charge is scaled up to full size. Some later variants, such as Dr. GRPO, leave out the division for reasons like this.",
      follow: ["What must the code do when the spread is zero? (Give everybody an advantage of zero, not divide by it.)"],
    },
  ],
  compute: [
    { id: "gr-c1", kind: "theory", q: "In a group of 16 answers, 4 are right. Right gives 1 point and wrong gives 0. What is the advantage of a right answer, with the population standard deviation?", answer: 0.75 / spread, unit: "", tolerance: 0.02, working: `The mean is 0.25 and the spread is √(0.25 × 0.75) = ${spread.toFixed(3)}. (1 − 0.25) ÷ ${spread.toFixed(3)} = ${(0.75 / spread).toFixed(2)}.` },
    { id: "gr-c2", kind: "theory", q: "A model solves a question 5% of the time. In what percentage of groups of 16 is there at least one right and one wrong answer?", answer: useful, unit: "%", tolerance: 0.02, working: `All wrong: 0.95^16 = ${(0.95 ** 16 * 100).toFixed(1)}%. All right practically never happens. 100 − ${(0.95 ** 16 * 100).toFixed(1)} = ${useful.toFixed(1)}%.` },
  ],
};
