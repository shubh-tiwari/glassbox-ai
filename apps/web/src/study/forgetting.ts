import type { AgentStage } from "./agents";

export const FORGETTING_STAGE: Omit<AgentStage, "id"> & { readonly id: "forgetting" } = {
  id: "forgetting",
  name: "Forgetting",
  questions: [
    {
      id: "fg-1",
      kind: "concepts",
      q: "Why does a model get worse at old tasks when it is fine-tuned on a new one?",
      a: "All tasks share the same weights. Fine-tuning moves the weights to wherever the loss on the new data falls, and that loss says nothing about the old tasks. So a move that ruins an old skill costs nothing. The knowledge is not pushed out because the model is full. Usually there are weights that serve both, but nothing leads the training there. That is why a few old examples help so much: they make the damage visible to the loss.",
      follow: ["Does a larger model forget less? (Mostly yes. It needs to move less to learn the new task, since it already knows something similar.)"],
    },
    {
      id: "fg-2",
      kind: "systems",
      q: "You fine-tuned a chat model on legal texts. It is now good at law, but its code and its manners got worse. What do you do?",
      a: "First make it visible: a fixed set of old tasks, such as code, maths, chat and safety, measured before and after each training. Then mix general examples into the training data, often a few percent up to a third. If you do not have the original data, let the old model write answers to general prompts and use those. Lower the learning rate, stop when the legal score levels off, or train a LoRA adapter that you load only for legal questions. Last, try mixing old and new weights, which costs no training.",
      follow: ["Why test safety as well? (Refusing is a learned skill too, and fine-tuning on harmless data can weaken it.)"],
    },
    {
      id: "fg-3",
      kind: "theory",
      q: "How does elastic weight consolidation work, and when does it fail?",
      a: "After the old task, it estimates how important each weight is: the average squared slope of the model's log-likelihood, the diagonal of the Fisher information. During the new task it adds a penalty: importance times the squared distance from the old value. So unimportant weights are free to learn. It treats every weight on its own and assumes that the loss looks like a bowl around the old values. If the weights must move far, or if they only matter in combination, that picture is wrong and it still forgets.",
      follow: ["What does it cost? (Two extra numbers per weight, and one pass over old data before you give it away.)"],
    },
    {
      id: "fg-4",
      kind: "theory",
      q: "Averaging the weights of the old and the fine-tuned model often gives a model that is good at both. Why can that work at all?",
      a: "Fine-tuning a large model moves its weights only a little, and both ends lie in the same valley of the loss. On a straight line between them, the loss stays low, so the middle inherits something from both. It fails if the two are far apart: then the middle is a network that nobody has trained. Two models with different random starts can never be mixed like that, since their neurons do not correspond. In practice you try several shares and choose with a test for both tasks.",
      follow: ["How could you merge several fine-tuned versions of one model? (Add up their differences from the common start, each with a weight.)"],
    },
    {
      id: "fg-5",
      kind: "systems",
      q: "New facts arrive every week. Would you fine-tune the model on them each time?",
      a: "Rarely. Facts change, and every round of training risks old skills and has to be tested. Put facts into a search index and give the model what it needs in the prompt. Then an update takes minutes, can be undone, and you can show the source. Fine-tune for things that stay: a format, a tone, a way of working. If you do train again and again, always start from the same base with all the data so far, rather than from last week's model, so that damage does not pile up.",
      follow: ["When would you train on facts after all? (A large, stable body of knowledge in a language or field that the model hardly knows. Then with a lot of data, mixed with general text.)"],
    },
  ],
  compute: [
    { id: "fg-c1", kind: "systems", q: "To protect a model with 8 billion weights, you store an importance and the old value for each weight, 2 bytes each. How many GB is that, with 10⁹ bytes in a GB?", answer: 32, unit: "GB", tolerance: 0.01, working: "8 billion × 2 numbers × 2 bytes = 32 GB, on top of the model itself." },
    { id: "fg-c2", kind: "theory", q: "The new task pulls on a weight with a loss of (w − 5)². The old value is 1, and the penalty is 3 × (w − 1)². At which w does the sum have its minimum?", answer: 2, unit: "", tolerance: 0.01, working: "2(w − 5) + 6(w − 1) = 0, so 8w = 16 and w = 2. The weight ends at (1 × 5 + 3 × 1) ÷ 4: an average, weighted by both." },
  ],
};
