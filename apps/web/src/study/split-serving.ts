import type { AgentStage } from "./agents";

const move = (16_000 * 131_072 * 8) / 200e9;

export const SPLIT_SERVING_STAGE: Omit<AgentStage, "id"> & { readonly id: "split-serving" } = {
  id: "split-serving",
  name: "Splitting prefill and decode",
  questions: [
    {
      id: "sv-1",
      kind: "concepts",
      q: "Why would you run prefill and decode on different GPUs?",
      a: "They are different kinds of work. Prefill calculates thousands of tokens at once and is limited by arithmetic. Decode makes one token per answer and step, and is limited by how fast weights and caches come out of memory. On one GPU they disturb each other: a long prompt holds up everybody who is waiting for the next token. Apart, each group can have its own size, batch rules and even its own kind of GPU. The price is that the KV cache must be moved.",
      follow: ["Which hardware suits which? (Much arithmetic for prefill, fast and large memory for decode.)"],
    },
    {
      id: "sv-2",
      kind: "systems",
      q: "Chunked prefill also shortens the pauses. When is it enough, and when do you split?",
      a: "Chunked prefill needs no second group and no transfer, so try it first. It is enough when traffic is small, prompts are mostly short, or limits are loose. Its weakness is that both goals pull on one number: small chunks keep the writing smooth but make first tokens late, and each chunk also carries the fixed cost of a step. If you cannot find a chunk size that meets both limits with the GPUs you can pay for, splitting is worth its extra parts.",
      follow: ["How would you decide? (Replay real traffic against both, and compare requests in time per GPU.)"],
    },
    {
      id: "sv-3",
      kind: "systems",
      q: "How do you choose the number of prefill and decode GPUs, and what do you do when the traffic changes?",
      a: "Start on paper. Prompt tokens per second divided by what one GPU reads gives the readers. Tokens in caches and answer tokens per second give the writers. Leave room for bursts, then test with real traffic. The mix changes over the day, so watch the prompt queue and the writers' step time. If one group is overloaded, let GPUs change their job, which is quick because both jobs use the same weights. Changing too often is bad as well, so wait until the trend is clear.",
      follow: ["Which signal comes first when there are too few writers? (Steps get longer, and caches wait for room.)"],
    },
    {
      id: "sv-4",
      kind: "systems",
      q: "Moving the KV cache takes too long. What can you do about it?",
      a: "Send it while it is made: as soon as a layer has read the prompt, its part can go, so most of it has arrived when the last layer is done. Use direct GPU-to-GPU transfer instead of copying through the CPU, and put readers and writers that work together close to each other. Make the cache smaller, with fewer key and value heads or fewer bits per number. And do not send what the other side already has, such as a shared system prompt.",
      follow: ["When is reading the prompt again on the writer better? (For short prompts on a slow link.)"],
    },
    {
      id: "sv-5",
      kind: "concepts",
      q: "Why count requests in time, instead of tokens per second?",
      a: "Tokens per second can look great while people are unhappy: a server gets more of them by making batches larger, and then everybody waits longer. What counts is how many requests get their first token soon enough and then flow without long pauses. This is often called goodput. It also lets you compare designs fairly: the better one serves more requests in time with the same GPUs. The limits come from the product, since a chat needs others than a nightly summary.",
      follow: ["What would the limits be for a voice assistant? (A very early first token, then only as fast as speech.)"],
    },
  ],
  compute: [
    { id: "sv-c1", kind: "systems", q: "A prompt has 16,000 tokens, and its cache takes 128 KiB per token. How many milliseconds does it take to send it over a link with 200 Gbit per second?", answer: move * 1000, unit: "ms", tolerance: 0.03, working: `16,000 × 131,072 bytes = 2.10 GB. 200 Gbit/s are 25 GB per second. 2.10 ÷ 25 = ${(move * 1000).toFixed(0)} ms.` },
    { id: "sv-c2", kind: "systems", q: "15 requests arrive each second, with 6,000 prompt tokens each. One GPU reads 25,000 tokens per second and should be busy at most 60% of the time. How many GPUs do you need for reading?", answer: 6, unit: "GPUs", tolerance: 0.001, working: "15 × 6,000 = 90,000 tokens a second. 25,000 × 0.6 = 15,000 per GPU. 90,000 ÷ 15,000 = 6." },
  ],
};
