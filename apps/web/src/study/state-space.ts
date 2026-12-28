import { realStateMiB } from "@glassbox/inference-core";
import type { AgentStage } from "./agents";

const state = realStateMiB(48, 4096, 16);

export const STATE_SPACE_STAGE: Omit<AgentStage, "id"> & { readonly id: "state-space" } = {
  id: "state-space",
  name: "State space models",
  questions: [
    {
      id: "sm-1",
      kind: "concepts",
      q: "What does a state space model do differently from attention, and what does it gain?",
      a: "Attention keeps a key and a value for every token and compares each new token with all of them. A state space model keeps a state of fixed size and updates it with every token: it keeps a part of the old value and adds a part of the new one. So memory and work per written token stay the same, however long the text is, and reading a text costs work in proportion to its length, not to its square. The price is that it cannot look back at a token. It only has what is left in the state.",
      follow: ["When does this pay off most? (Long inputs, streams such as audio, and many users at once, since each one needs so little memory.)"],
    },
    {
      id: "sm-2",
      kind: "theory",
      q: "Old recurrent networks also had a fixed state. Why were they slow to train, and why is this one not?",
      a: "An LSTM puts its state through a nonlinear function at each step, so step 1,000 has to wait for step 999. Here the update is linear in the state: keep times h, plus something. Two such updates in a row are again one of the same kind, so stretches of text can be joined in any grouping. That takes a number of rounds that grows with the logarithm of the length. If the cells do not choose, the whole thing is a convolution, which can also be done with a Fourier transform.",
      follow: ["The amount to keep may depend on the input. Why is it still parallel? (It depends on the token, not on the state, so all of them are known in advance.)"],
    },
    {
      id: "sm-3",
      kind: "theory",
      q: "What did Mamba add, and why does it matter for language?",
      a: "Selection. In earlier state space models, every token was taken in with the same fixed weights, which suits smooth signals such as sound. In text, one name can matter more than the next hundred words. In Mamba, the step size and the weights in and out of the state are calculated from the token itself. So it can hold the state still during filler and open it for something important. That gives up the plain convolution, so it uses a parallel scan written for GPUs.",
      follow: ["What can selection never do? (Bring back something that seemed unimportant when it was read.)"],
    },
    {
      id: "sm-4",
      kind: "systems",
      q: "Your state space model writes well, but often gets phone numbers and quotes from a long document wrong. What do you do?",
      a: "This is the typical weakness: exact copying needs every symbol, and the state blends them. First measure it, with documents of rising length and a rising number of items to copy. If it depends on the number of items, the state is full. Then use a hybrid with a few attention layers, which can look up exact tokens, or fetch the relevant passage and put it right before the question. It also helps to ask the question before the document, because then the model knows what to keep.",
      follow: ["Why does the order of question and document matter less with attention?"],
    },
    {
      id: "sm-5",
      kind: "systems",
      q: "You serve a state space model. What becomes easier, and what becomes harder than with a KV cache?",
      a: "Easier: each chat needs a small state of known size, so many more fit on a GPU, there is no memory to run out of in the middle of an answer, and moving a chat to another server is quick. Harder: a state cannot be cut. With a KV cache you can drop the last tokens or reuse any shared start. Here you must have saved the state at exactly that point. So for prefix caching you store snapshots, for example after the system prompt, and speculative decoding needs a copy to return to.",
      follow: ["How many snapshots would you keep for a chat? (One per message is usually enough, since that is where chats branch.)"],
    },
  ],
  compute: [
    { id: "sm-c1", kind: "systems", q: "A model has 48 layers with 4,096 channels each, and 16 numbers of state per channel, in 16 bits. How many MiB of state does one chat need?", answer: state, unit: "MiB", tolerance: 0.02, working: `48 × 4,096 × 16 × 2 bytes = ${state} MiB, for a text of any length.` },
    { id: "sm-c2", kind: "theory", q: "A cell keeps 99% of its value at each token. After how many tokens is half of it left?", answer: Math.log(0.5) / Math.log(0.99), unit: "tokens", tolerance: 0.02, working: `0.99ⁿ = 0.5, so n = ln 0.5 ÷ ln 0.99 = ${(Math.log(0.5) / Math.log(0.99)).toFixed(0)}.` },
  ],
};
