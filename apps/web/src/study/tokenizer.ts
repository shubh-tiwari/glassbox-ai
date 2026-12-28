import type { AgentStage } from "./agents";

export const TOKENIZER_STAGE: Omit<AgentStage, "id"> & { readonly id: "tokenizer" } = {
  id: "tokenizer",
  name: "Tokenizer trainer",
  questions: [
    {
      id: "tok-1",
      kind: "concepts",
      q: "How does byte-pair encoding learn its vocabulary, and how does it cut up new text?",
      a: "Training starts from single bytes. It counts all neighbouring pairs, joins the most frequent one into a new token, and repeats until the vocabulary is full. The result is an ordered list of merges. New text is cut into bytes, and the merges are applied to it in that same order. The order matters: always applying the longest match instead would give other tokens than the model saw in training.",
      follow: ["Why start from bytes and not from characters? (256 symbols cover every text, so nothing is ever unknown.)"],
    },
    {
      id: "tok-2",
      kind: "concepts",
      q: "Why do language models find it hard to count the letters in a word?",
      a: "They never see the letters. A common word is one token, so one number, and nothing in it says how it is spelled. The model can only know the spelling from texts that talk about it. It gets easier when the word is written with spaces between the letters, because then each letter is a token.",
      follow: ["Would a model that reads bytes solve this? What would it cost? (Sequences several times longer.)"],
    },
    {
      id: "tok-3",
      kind: "systems",
      q: "Users who write in Thai complain about high bills and answers that stop early. What do you check?",
      a: "Count tokens per character, or better for the same content in several languages. If Thai needs several times more, those users pay more, hit the output limit sooner and fit less into the context. In the short run, set limits by content and not by tokens, and choose a model with a better tokenizer for that language. If you train your own, add Thai to the tokenizer's training text and check that the rule for cutting words handles its vowel signs.",
      follow: ["Can you simply add Thai tokens to an existing model? (Yes, but their rows start untrained, so you must train the model further.)"],
    },
    {
      id: "tok-4",
      kind: "systems",
      q: "A user types the text of a special token, such as an end-of-text marker, into a chat. What must happen?",
      a: "It must be treated as ordinary characters. Special tokens are not made by merges; they are inserted by your own code to mark where messages begin and end. If user text could turn into them, someone could end their message early and forge a system message. So encode user text with special tokens switched off, and add the real ones afterwards as numbers, not by joining strings.",
      follow: ["Where else can this go wrong? (Documents and tool results that are put into the prompt.)"],
    },
    {
      id: "tok-5",
      kind: "theory",
      q: "What speaks for a larger vocabulary, and what against it?",
      a: "For it: fewer tokens per text, so shorter sequences, faster generation and more content in the context. Against it: the tables for input and output grow with it, the softmax over all tokens gets slower, and rare tokens are seen too rarely in training to mean anything. The gain also shrinks, since the frequent pairs are joined first. Large multilingual models tend to use 100,000 to 250,000 tokens.",
      follow: ["What is a glitch token? (One that was in the tokenizer's text but almost never in the model's, so its row is close to random.)"],
    },
  ],
  compute: [
    { id: "tok-c1", kind: "systems", q: "A model has 128,000 tokens and 4,096 numbers per token, stored in 16 bits. Input and output each have their own table. How many GB do both take, with 1 GB = 10⁹ bytes?", answer: (2 * 128000 * 4096 * 2) / 1e9, unit: "GB", tolerance: 0.02, working: "128,000 × 4,096 × 2 bytes = 1.05 GB for one table, so 2.1 GB for both." },
    { id: "tok-c2", kind: "systems", q: "A document has 60,000 characters. In English a token covers about 4 characters, in another language 1.5. How many more tokens does the other language need?", answer: 60000 / 1.5 - 60000 / 4, unit: "tokens", tolerance: 0.01, working: "60,000 ÷ 1.5 = 40,000 against 60,000 ÷ 4 = 15,000. That is 25,000 more, or 2.7 times as many." },
  ],
};
