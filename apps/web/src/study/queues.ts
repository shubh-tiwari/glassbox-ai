import { drainSeconds } from "@glassbox/inference-core";
import type { AgentStage } from "./agents";

export const QUEUES_STAGE: Omit<AgentStage, "id"> & { readonly id: "message-queues" } = {
  id: "message-queues",
  name: "Message queues and retries",
  questions: [
    {
      id: "mq-1",
      kind: "systems",
      q: "When do you put a queue between two services, and what does it cost?",
      a: "When the caller does not need the result right away, and the work is slow, comes in bursts, or depends on something that can fail. The queue absorbs the burst, lets each side scale and restart on its own, and keeps work through an outage. The price: the caller only hears “accepted”, so you need another way to report the result. You also have to handle duplicates, order, and a backlog that can hide a problem.",
      follow: ["Which number do you put an alarm on? (The age of the oldest message: it tells you what users feel, whatever the traffic.)"],
    },
    {
      id: "mq-2",
      kind: "systems",
      q: "Can a queue deliver each message exactly once?",
      a: "Not across a crash in general. A worker can die after the work but before it confirms, and the queue cannot tell that from dying before the work. So you choose: confirm first and risk losing it, or confirm last and risk repeating it. In practice you deliver at least once and make repeats harmless. Systems that promise exactly once do this inside one store, for example by saving the result and the position in the log in one transaction.",
      follow: ["The work is sending an email, and the mail service takes no key. What do you do?"],
    },
    {
      id: "mq-3",
      kind: "concepts",
      q: "What is an idempotency key, and how do you implement one?",
      a: "An ID for the intention, made once by the caller and sent again with every retry. The receiver saves the key together with the result in the same transaction as the effect, under a unique constraint. A repeat finds the key and returns the saved answer. If two arrive together, the constraint lets only one through. Take the key from the order, not from the attempt, and keep it for longer than any retry can take.",
      follow: ["The same key arrives with a different amount. What should happen? (Reject it: the caller has a bug.)"],
    },
    {
      id: "mq-4",
      kind: "systems",
      q: "How long should a taken message stay hidden from other workers?",
      a: "Longer than nearly all jobs take, otherwise slow jobs run twice, and the extra work can slow everything down further. But every crash costs that whole time before someone else picks the job up. If job times vary a lot, use a short time and let the worker extend it while it is alive. Give jobs an upper limit too, so that a stuck worker does not extend forever.",
      follow: ["A slow worker finishes after its message went to someone else. What must its confirmation do?"],
    },
    {
      id: "mq-5",
      kind: "systems",
      q: "The dead-letter queue suddenly holds 5,000 messages. What do you do?",
      a: "Find out what they have in common. If they are all recent and of every kind, something they depend on was down and the retries ended too early. Once it is back, put them in again, slowly, since the workers must also handle live traffic. If they share a type or a sender, fix the bug first, or they will just return. Afterwards: alarm on the first dead letter, retry with growing pauses, and treat errors that can never succeed differently from ones that pass.",
      follow: ["Why is it safe to put them in again? (Only if the work is idempotent.)"],
    },
  ],
  compute: [
    { id: "mq-c1", kind: "systems", q: "Normally 6 orders arrive each second. For 5 seconds it is 24. Eight workers need 0.8 s per order. How long after the burst is the line empty again, in seconds?", answer: drainSeconds(6, 24, 5, 8, 0.8), unit: "s", tolerance: 0.02, working: "Capacity is 8 ÷ 0.8 = 10 a second. In the burst (24 − 10) × 5 = 70 orders pile up. Afterwards 10 − 6 = 4 a second are left over for them: 70 ÷ 4 = 17.5 s." },
    { id: "mq-c2", kind: "systems", q: "A worker tries a message at once, then pauses 1 s, 2 s, 4 s and so on, doubling each time. A service is down for one minute. How many tries must you allow to get through? Ignore the time of the tries and any randomness.", answer: 7, unit: "tries", tolerance: 0, working: "After k pauses, 2ᵏ − 1 seconds have passed. Five pauses give 31 s and six give 63 s. Six pauses lie between seven tries." },
  ],
};
