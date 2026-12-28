import type { AgentStage } from "./agents";

export const DISTILLATION_STAGE: Omit<AgentStage, "id"> & { readonly id: "distillation" } = {
  id: "distillation",
  name: "Distillation",
  questions: [
    {
      id: "di-1",
      kind: "concepts",
      q: "Why does a student learn more from the teacher's chances than from the right answers?",
      a: "A label only says which answer is right. The teacher's chances also say how sure one can be, and which wrong answers are nearly right: this cat looks a bit like a dog, and nothing like a fox. So every example carries more information, and fewer are needed. The teacher's answer is also less noisy than a single label, because it has averaged over many examples. If the teacher is always 100% sure, that advantage is gone.",
      follow: ["When is it enough to use only the teacher's favourite? (With a great many examples, the chances can be seen from the crowd.)"],
    },
    {
      id: "di-2",
      kind: "theory",
      q: "What does the temperature do in distillation, and why is the loss multiplied by T²?",
      a: "Dividing the logits by T before the softmax makes the small chances visible, so the student also learns from differences among the unlikely answers. Teacher and student use the same T in training, and the student goes back to 1 afterwards. The gradient of the softened loss shrinks like 1/T². Multiplying by T² keeps its size, so that the balance with the true labels does not change whenever you change T.",
      follow: ["What does a very high temperature amount to? (Matching the logits themselves, including the parts that never matter.)"],
    },
    {
      id: "di-3",
      kind: "systems",
      q: "You want a small, fast model that sorts support tickets as well as a large one does. How do you go about it?",
      a: "Take real tickets, as many and as varied as those that come in, and let the large model answer them. Keep its chances if you can get them, else its answers. Train the small model on these, with a few hundred tickets checked by people mixed in. Compare both models on checked tickets, not on the teacher's answers, or you will never see its mistakes. Look at rare kinds of tickets separately. And read the licence: some providers do not allow training on their output.",
      follow: ["The student is weak on one kind of ticket. What do you do? (Ask the teacher about more of that kind. Extra questions are cheap.)"],
    },
    {
      id: "di-4",
      kind: "theory",
      q: "Forward or reverse KL: what is the difference for a small language model?",
      a: "Forward KL, teacher against student, punishes the student wherever the teacher says something that it would not say. A small student then spreads out to cover everything and also gives answers that nobody would give. Reverse KL punishes the student for saying what the teacher would not say. It settles for some of the teacher's ways and does them well, at the price of variety. For writing text, the second is often better, since one good answer is enough.",
      follow: ["Ordinary fine-tuning on the teacher's written answers belongs to which of the two? (Forward: it is an estimate of the same thing.)"],
    },
    {
      id: "di-5",
      kind: "systems",
      q: "A student was trained on texts that its teacher wrote. It starts well, but goes wrong in long answers. Why, and what helps?",
      a: "In training it only ever continued the teacher's text. When it writes alone, it makes a small mistake, and then has to go on from a place it has never seen, so mistakes pile up. Let the student write, and have the teacher give its chances for every token of the student's own text. Then the student learns how to go on after its own mistakes. This is called on-policy distillation. It costs more, because new text must be written during training.",
      follow: ["What must teacher and student share to compare chances token by token? (The same vocabulary.)"],
    },
  ],
  compute: [
    { id: "di-c1", kind: "theory", q: "A teacher gives two answers the logits 6 and 2. What chance does the second one get at temperature 4, in percent?", answer: 100 / (1 + Math.E), unit: "%", tolerance: 0.02, working: "The difference shrinks from 4 to 1. 1 ÷ (1 + e¹) = 26.9%. At temperature 1 it would be 1 ÷ (1 + e⁴) = 1.8%." },
    { id: "di-c2", kind: "systems", q: "A teacher with 70 billion parameters answers a request for 0.60 cents, and a student with 7 billion for a tenth of that. Building the student costs 5,400 dollars. After how many million requests has it paid for itself?", answer: 1, unit: "million", tolerance: 0.01, working: "Each request saves 0.60 − 0.06 = 0.54 cents. 540,000 cents ÷ 0.54 = 1,000,000 requests." },
  ],
};
