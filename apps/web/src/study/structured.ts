import type { AgentStage } from "./agents";

export const STRUCTURED_STAGE: Omit<AgentStage, "id"> & { readonly id: "structured-output" } = {
  id: "structured-output",
  name: "Structured output",
  questions: [
    {
      id: "so-1",
      kind: "concepts",
      q: "How can a model be made to return valid JSON every time?",
      a: "Turn the schema into a state machine or grammar. Before each token is chosen, work out which tokens can follow in the current state, set the scores of all others to minus infinity, and sample from the rest. The end token is only allowed once the JSON is complete. This guarantees the shape as long as the answer is not cut off by a length limit. A good prompt still matters, because the rules only remove options and do not make the model understand the task.",
      follow: ["What does this guarantee about the values? (Only their type and form, not that they are true.)"],
    },
    {
      id: "so-2",
      kind: "theory",
      q: "Is masking tokens the same as sampling from the model's answers and keeping only the valid ones?",
      a: "No. Masking decides one token at a time and cannot see what lies ahead. Suppose a start is likely, but nearly all of its natural endings are invalid. Asking again would throw most of those answers away. Masking has already committed to that start and is squeezed into an ending the model finds unlikely. So the mix of answers is different, and sometimes worse. A schema close to what the model would write anyway keeps the difference small.",
      follow: ["How could you get closer to the true mix? (Draw several constrained answers and weight them by the chance that was left at each step.)"],
    },
    {
      id: "so-3",
      kind: "systems",
      q: "After you switch on a strict schema, no answer fails to parse any more, but customers report more wrong data. What happened?",
      a: "Errors that used to be visible are now hidden. Before, a model in doubt wrote “unknown” and the parser complained. Now it must choose an allowed value. Add null or an “other” option to fields that may be missing, and a field for reasoning before the answers. Then measure whether values are right against labelled examples, not whether they parse. Also look at how much chance the rules removed: a high share is a good warning sign.",
      follow: ["Which fields would you check in code afterwards? (Totals, dates, IDs that must exist.)"],
    },
    {
      id: "so-4",
      kind: "systems",
      q: "The vocabulary has 128,000 tokens and the mask must be ready within a millisecond. How?",
      a: "Do not test every token at every step. The set of allowed tokens depends only on the state, so compute it once per state and look it up. Store the vocabulary as a tree by first letters, so that tokens with the same start are checked together. For nested grammars, most tokens can be decided without the stack, and only the rest are checked live. Compile each schema once and keep it, and build the next mask while the GPU computes the scores.",
      follow: ["Requests in one batch have different schemas. Is that a problem? (No, each row of scores gets its own mask.)"],
    },
    {
      id: "so-5",
      kind: "theory",
      q: "Tokens do not line up with the parts of JSON. Why does this matter?",
      a: "One token may hold a quotation mark, a comma and the start of the next key. If the rules allow only tokens that stay within one part, the model is pushed to cut its text in ways it hardly saw in training, and quality can drop. So follow every symbol inside a token through the state machine, across parts. The same care is needed when text is skipped: join it with the text before and cut both into tokens again, so that the model sees what it is used to.",
      follow: ["What is this repair called? (Token healing.)"],
    },
  ],
  compute: [
    { id: "so-c1", kind: "systems", q: "Without rules, 26% of the answers fit the schema. You ask again until one fits. How many answers does this take on average?", answer: 1 / 0.26, unit: "answers", tolerance: 0.03, working: "On average 1 ÷ 0.26 = 3.8 answers." },
    { id: "so-c2", kind: "systems", q: "An answer has 60 tokens. 36 of them are fixed by the schema and are written without the model. A model call takes 20 ms. How many milliseconds does the answer take, if the fixed text costs nothing?", answer: 24 * 20, unit: "ms", tolerance: 0.01, working: "60 − 36 = 24 calls, and 24 × 20 = 480 ms instead of 1,200 ms. In practice, reading the fixed text into the cache costs a little." },
  ],
};
