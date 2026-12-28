import { PREFIX_TOKEN_BYTES } from "@glassbox/inference-core";
import type { AgentStage } from "./agents";

const stored = (6000 * PREFIX_TOKEN_BYTES * 200) / 1024 ** 3;
const matched = Math.floor(5900 / 128) * 128;

export const PREFIX_STAGE: Omit<AgentStage, "id"> & { readonly id: "prefix-caching" } = {
  id: "prefix-caching",
  name: "Prefix caching",
  questions: [
    {
      id: "px-1",
      kind: "concepts",
      q: "What does a prefix cache store, and does it change the answers?",
      a: "It stores the keys and values that each layer computed for the tokens of a prompt. When a later prompt starts with the same tokens, the model loads them and reads only the rest. The answers do not change, since the numbers are the same as if they were computed again. It saves time before the first token, not while the answer is written.",
      follow: ["How is this different from storing finished answers? (That needs the whole question to repeat. This needs only the same start.)"],
    },
    {
      id: "px-2",
      kind: "theory",
      q: "Two prompts contain the same long document, but one has an extra sentence before it. Why can the document not be reused?",
      a: "In every layer, a token's key and value are computed from what that token has gathered from all tokens before it. An extra sentence at the front changes those numbers for every later token, and it shifts all positions. So the stored values belong to a different text. Only the part in front of the first difference is safe to reuse.",
      follow: ["What does that mean for the order of a prompt? (What never changes goes first, what changes most goes last.)"],
    },
    {
      id: "px-3",
      kind: "systems",
      q: "After a release, the share of reused tokens drops from 80% to 5%. Nobody touched the servers. Where do you look?",
      a: "At the first tokens of the prompts. Take two prompts that should share a start and find the first token that differs. Usual causes are a date, a request ID or a user name near the top, tool definitions or JSON keys in a changing order, or old messages that get trimmed or summarised on every turn. Then add a test that builds two prompts and compares their starts, and an alarm on the share of reused tokens.",
      follow: ["You must shorten long chats. How do you do it without losing the cache each turn? (Cut a large part at once, and rarely.)"],
    },
    {
      id: "px-4",
      kind: "systems",
      q: "You run 20 model servers behind a load balancer. How do you keep the cache useful?",
      a: "Send a request where its start is already stored. A router can hash the start of the prompt or a chat ID, or keep a rough copy of what each server stores. But the best match must not always win: a popular start would send everyone to one server. So weigh the tokens saved against the line there, and let popular starts exist on several servers. Watch reuse and waiting time together.",
      follow: ["A server restarts with an empty cache. What happens to its share of the requests?"],
    },
    {
      id: "px-5",
      kind: "systems",
      q: "Is it safe to share cached prefixes between customers?",
      a: "The values never show up in anyone's answer, but the time does. A quick first token tells the sender that this start was seen before. By guessing piece by piece, someone could learn what another customer sent. So keep the cache apart: mix a customer ID or a secret into the first hash, and share only what is public anyway, such as your own instructions. Separate caches reuse less, and that is the price.",
      follow: ["How would you share the public instructions but nothing after them? (Mix in the customer ID from the first private block on.)"],
    },
  ],
  compute: [
    { id: "px-c1", kind: "systems", q: "A model with 32 layers has 8 key-value heads of 128 numbers each, in 16 bits. How many GiB do the blocks of 200 chats take, with 6,000 tokens each and nothing shared?", answer: stored, unit: "GiB", tolerance: 0.02, working: `2 × 32 × 8 × 128 × 2 bytes = 128 KiB per token. 200 × 6,000 × 128 KiB = ${stored.toFixed(1)} GiB.` },
    { id: "px-c2", kind: "systems", q: "A prompt has 6,400 tokens. Its first 5,900 are the same as in a stored prompt. Blocks have 128 tokens, and the GPU reads 8,000 tokens per second. How many milliseconds of reading are left?", answer: ((6400 - matched) / 8000) * 1000, unit: "ms", tolerance: 0.02, working: `5,900 ÷ 128 = 46.1, so 46 full blocks match: ${matched.toLocaleString("en-US")} tokens. 6,400 − ${matched.toLocaleString("en-US")} = ${6400 - matched} tokens are left, and ${6400 - matched} ÷ 8,000 = ${(((6400 - matched) / 8000) * 1000).toFixed(0)} ms.` },
  ],
};
