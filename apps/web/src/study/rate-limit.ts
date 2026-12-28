import { slidingEstimate } from "@glassbox/inference-core";
import type { AgentStage } from "./agents";

const estimate = slidingEstimate(80, 30, 0.25);

export const RATE_LIMIT_STAGE: Omit<AgentStage, "id"> & { readonly id: "rate-limiting" } = {
  id: "rate-limiting",
  name: "Rate limiting",
  questions: [
    {
      id: "rate-1",
      kind: "systems",
      q: "Token bucket, fixed window or sliding window: which do you choose?",
      a: "A token bucket for most APIs. It needs two numbers per user, and it sets the steady rate and the allowed burst apart from each other. A fixed window is simplest, but twice the limit can pass around a border, and everybody who was refused comes back at the same moment. A sliding window is exact and suits hard rules such as five login attempts in ten minutes. It must remember every request, so at high limits people estimate it from two counts.",
      follow: ["How large should the burst be? (As large as an honest client's: for example all the calls that opening one page makes.)"],
    },
    {
      id: "rate-2",
      kind: "systems",
      q: "How do you enforce one limit across many gateway servers?",
      a: "Keep the counts in a shared store such as Redis, and check and change them in one atomic step, for example a small script that runs inside the store. A read followed by a write lets everything through that arrives together. The store costs a round trip per request. If that is too much, let each server take a batch of tokens at a time and spend them locally: a little less exact, much cheaper.",
      follow: ["One user causes most of the traffic to one key. What now?", "Why not send every user to a fixed gateway? (It works until gateways are added or fail, and then the counts move.)"],
    },
    {
      id: "rate-3",
      kind: "systems",
      q: "The store that holds the counts goes down. Let requests through or refuse them?",
      a: "Usually let them through: the limiter is there to protect the service, and must not become the reason that it is down. But not without any protection. Fall back to a rough limit in each gateway's own memory, and have the servers refuse work when their own queue gets long. For login attempts or paid actions, refusing is the safer choice. Decide this for each limit in advance, use a short timeout, and raise an alarm.",
      follow: ["How would you test this? (Switch the store off on purpose, at a quiet time.)"],
    },
    {
      id: "rate-4",
      kind: "systems",
      q: "How do you limit an API for a language model, where one call can cost a thousand times as much as another?",
      a: "Count tokens as well as requests. At the start you know the input, but not how long the answer will be. So reserve the input plus the largest allowed output, and give back what was not used when the answer is complete. Also limit how many calls a user may have running at once, because long answers hold memory on the GPU the whole time. Tell the client what is left in the response headers.",
      follow: ["What if clients always ask for the largest output? (They use up their own limit by reserving it, so they have a reason to ask for less.)"],
    },
    {
      id: "rate-5",
      kind: "concepts",
      q: "What should a refusal look like, and what should a good client do with it?",
      a: "Status 429 with a Retry-After header, sent before any expensive work is done. It is not a 500, because nothing is broken, and monitoring should be able to tell the two apart. The client waits at least as long as it was told, adds a random extra so that not everybody returns together, and gives up after a few tries. Even better, it slows down before it is refused, by watching how much is left.",
      follow: ["A customer says your limit is too low. Which numbers do you look at?"],
    },
  ],
  compute: [
    { id: "rate-c1", kind: "systems", q: "A token bucket holds 50 tokens and fills by 10 per second. It is full. A client sends 30 requests every second. After how many seconds is the first one refused? Treat it as a steady flow.", answer: 2.5, unit: "s", tolerance: 0.02, working: "Each second takes 30 and brings 10, so the bucket loses 20. 50 ÷ 20 = 2.5 s." },
    { id: "rate-c2", kind: "systems", q: "A sliding window of one minute is estimated from two counts. The last full minute had 80 requests, the current one has 30 so far, and 15 seconds of it have passed. What is the estimate?", answer: estimate, unit: "requests", tolerance: 0.01, working: `15 of 60 seconds have passed, so 75% of the last minute still counts: 80 × 0.75 + 30 = ${estimate}.` },
  ],
};
