import { chunkCount, judged, planCapacity, serversNeeded } from "@glassbox/inference-core";
import type { AgentStage } from "./agents";

type SystemStage = Omit<AgentStage, "id"> & { readonly id: "agent-harness" | "serving-stack" | "rag-system" | "eval-pipeline" | "load-balancer" };

const cached = planCapacity("large", 30, true);

export const SYSTEM_STAGES: readonly SystemStage[] = [
  {
    id: "agent-harness",
    name: "Agent harness",
    questions: [
      {
        id: "ah-1",
        kind: "systems",
        q: "Design a harness that runs thousands of long agent tasks a day. What are the main parts?",
        a: "A queue in front of stateless workers. Each worker runs the loop: load state, call the model, check policy, run the tool in a sandbox, save state. Around it: a durable store of messages and tool results, limits on turns, time and money, an approval service for risky actions, and traces of every step. Because state lives in the store, any worker can continue any run.",
        follow: ["What do you save, and when?", "How do you deploy a new version while runs are in progress?"],
      },
      {
        id: "ah-2",
        kind: "systems",
        q: "Each step of an agent succeeds 95% of the time. Why is that not good enough?",
        a: "Errors compound. Over 15 steps, 0.95¹⁵ ≈ 46% of runs finish; over 40 steps, 13%. So long tasks need recovery, not just accuracy: retry errors that pass, return other errors to the model so it can adapt, and save progress so a failure costs one step instead of the whole run.",
      },
      {
        id: "ah-3",
        kind: "systems",
        q: "A worker dies after a tool ran but before its result was saved. What happens on restart, and how do you make that safe?",
        a: "The restarted run does not know the tool ran, so it calls it again. For reads that is harmless. For a payment or an email it is not. Record the intent with a unique ID before the call and pass that ID to the tool, so a repeat is recognised and returns the first result. Where a tool cannot do that, check the outside state before repeating.",
        follow: ["Why is exactly-once delivery not something you can simply switch on?"],
      },
      {
        id: "ah-4",
        kind: "systems",
        q: "How do you stop an agent from doing something harmful?",
        a: "In layers, because each one misses something. Give it the fewest permissions the task needs. Run tools in a sandbox with restricted network and files. Require approval for actions that cannot be undone. Treat text from web pages and tool results as untrusted, since it may contain instructions. Enforce all this in the harness, not in the prompt, which the model may ignore.",
        follow: ["What is prompt injection, and which of these layers helps against it?"],
      },
      {
        id: "ah-5",
        kind: "systems",
        q: "Why not ask a person to approve every action?",
        a: "It is slow, it needs many people, and it stops working: someone who sees hundreds of harmless requests starts approving without reading. Ask rarely, about actions that matter, and show what will change. Let safe actions through by rule, and let the sandbox handle the middle ground.",
      },
      {
        id: "ah-6",
        kind: "systems",
        q: "Your agent fleet suddenly has a long queue, but traffic has not changed. Where do you look?",
        a: "At how long runs hold a worker. A few hung tool calls, looping runs or runs waiting for approval can take most of the capacity while everything else looks normal. Check the oldest running tasks first. The fixes are timeouts, turn limits, and freeing the worker while a run waits.",
        follow: ["Why can adding retries make this worse?"],
      },
    ],
    compute: [
      { id: "ah-c1", kind: "systems", q: "A run makes 20 tool calls, and each fails 5% of the time. With no retries, one failure ends the run. What percentage of runs get through all 20?", answer: 0.95 ** 20 * 100, unit: "%", tolerance: 0.03, working: `0.95²⁰ = ${(0.95 ** 20 * 100).toFixed(0)}%. With 3 retries a call fails only if all 4 tries do: 0.05⁴ ≈ 0.000006, so nearly every run gets through.` },
      { id: "ah-c2", kind: "systems", q: "150 tasks arrive per hour. 1 in 14 hangs and holds its worker for an hour; the rest take 2 minutes. How many workers are busy on average?", answer: 150 * (1 / 14 + (13 / 14) * (2 / 60)), unit: "workers", tolerance: 0.03, working: `Arrivals × average time: 150 × (1/14 × 1 h + 13/14 × 1/30 h) = ${(150 / 14).toFixed(1)} + ${((150 * 13) / 14 / 30).toFixed(1)} = ${(150 * (1 / 14 + (13 / 14) * (2 / 60))).toFixed(1)}. Hung runs take over two thirds of the fleet.` },
    ],
  },
  {
    id: "serving-stack",
    name: "LLM serving stack",
    questions: [
      {
        id: "ss-1",
        kind: "systems",
        q: "Design a service that answers 1,000 LLM requests per second. Where do you start?",
        a: "With numbers: prompt and output lengths, how much of the prompt is shared, the latency targets, and how traffic varies over a day. From those, estimate the GPU time per request and the size of the fleet. Then the path: gateway with limits, router, load balancer that knows about prefix caches, model servers with continuous batching, and streaming back. Finish with what happens when a part fails or traffic triples.",
        follow: ["Which number would change your design most?"],
      },
      {
        id: "ss-2",
        kind: "systems",
        q: "Your dashboard says the GPUs are 100% utilised. Do you need more?",
        a: "You cannot tell from that. The usual utilisation figure only says that some work was running, so a GPU serving one request can read 100%. Look at queue length, waiting time, batch size against its limit, and how full the KV cache is. Add GPUs when requests wait while batches or caches are full.",
        follow: ["Which metric would you scale on automatically?"],
      },
      {
        id: "ss-3",
        kind: "systems",
        q: "How does prefix caching change the way you balance load?",
        a: "A request is much cheaper on a server that already holds its prefix, so sending it to a random or least-busy server wastes the cache. Prefer servers with the longest matching prefix, but cap how much busier they may be, or one popular prompt overloads one machine. It also changes how you write prompts: fixed parts first, variable parts last.",
      },
      {
        id: "ss-4",
        kind: "systems",
        q: "Traffic triples within a minute. Autoscaling takes several minutes. What do you do in between?",
        a: "Protect what you have. Cap the queue and reject early with a clear retry message, since a request that waits a minute is usually abandoned anyway. Serve paying or interactive traffic first and pause batch jobs. Degrade gracefully: a smaller model, shorter outputs. Keep some spare capacity warm, because loading a large model onto a GPU is slow.",
        follow: ["Why can client retries turn a short spike into a long outage?"],
      },
      {
        id: "ss-5",
        kind: "systems",
        q: "How would you build and check a router between a small and a large model?",
        a: "Start with a simple rule or a small classifier trained on examples where the small model did as well as the large one. Tune the threshold on cost against quality. Then keep checking: send a sample of routed requests to both models and compare. The costly mistake is a hard request sent to the small model, so watch that rate rather than overall accuracy.",
        follow: ["What is a cascade, and when is it better than a router?"],
      },
    ],
    compute: [
      { id: "ss-c1", kind: "systems", q: "One request keeps a GPU busy for 0.3 s in total. 40 requests arrive per second. How many GPUs do you need if you keep 20% of each one free?", answer: (40 * 0.3) / 0.8, unit: "GPUs", tolerance: 0.02, working: "40 × 0.3 = 12 GPUs of work per second. 12 ÷ 0.8 = 15." },
      { id: "ss-c2", kind: "systems", q: `A request reads ${Math.round(cached.read)} tokens at 0.1 ms each and writes ${cached.output} at 0.5 ms each. Each step also costs a fixed 30 ms, shared by a batch of 64. How many ms of GPU time does the request use?`, answer: cached.secondsPerRequest * 1000, unit: "ms", tolerance: 0.03, working: `${(cached.readSeconds * 1000).toFixed(0)} to read + ${(cached.writeSeconds * 1000).toFixed(0)} to write + ${cached.output} × 30 ÷ 64 = ${(cached.stepSeconds * 1000).toFixed(0)} for the steps, so ${(cached.secondsPerRequest * 1000).toFixed(0)} ms.` },
    ],
  },
  {
    id: "rag-system",
    name: "RAG system",
    questions: [
      {
        id: "rg-1",
        kind: "systems",
        q: "Users say your RAG assistant gives wrong answers. How do you find the cause?",
        a: "Collect real failures and check each stage in order. Is the answer in the documents at all, and current? Is it whole in one chunk? Is that chunk in the search results, and is it in the prompt? If it is, the model misread it. Count failures by stage and fix the largest group first. Changing the prompt will not help if retrieval lost the passage.",
        follow: ["How would you build a test set for the retrieval step alone?"],
      },
      {
        id: "rg-2",
        kind: "systems",
        q: "Why combine keyword and embedding search?",
        a: "They fail on different questions. Embeddings match meaning but blur rare exact strings, such as error codes, product numbers and names. Keyword search matches those exactly but misses rephrasings. Running both and merging by rank covers most of each one's gaps. Merge by rank, because the raw scores are on different scales.",
        follow: ["What does the constant 60 in reciprocal rank fusion do?"],
      },
      {
        id: "rg-3",
        kind: "systems",
        q: "Models now accept a million tokens. Do you still need retrieval?",
        a: "Often, yes. Most libraries are larger than any window, you pay for every token on every question, and long prompts are slower to start. Accuracy can also drop when the answer sits among a lot of unrelated text. For a small, fixed set of documents, sending all of them with prompt caching is simpler and works well.",
      },
      {
        id: "rg-4",
        kind: "systems",
        q: "Some documents are confidential. How do you make sure RAG respects permissions?",
        a: "Store access rights with each chunk and filter inside the search, using the identity of the person asking. Do not search everything and hide results afterwards: that leaks through answers, and it can leave too few results. Update the rights when they change, include them in any cache key, and never rely on the prompt to keep secrets.",
        follow: ["What goes wrong if you cache answers across users?"],
      },
      {
        id: "rg-5",
        kind: "systems",
        q: "How do you choose a chunk size?",
        a: "By measuring recall and answer quality on your own questions. Small chunks match precisely but lose context, and an answer may be spread over several. Large ones mix topics and fill the prompt. Splitting along headings and paragraphs with some overlap is a good start. A common refinement is to search small chunks but give the model the larger section around them.",
      },
      {
        id: "rg-6",
        kind: "systems",
        q: "Your RAG demo worked well on 500 documents and poorly on 500,000. Why?",
        a: "The right chunk has the same score as before, but now competes with a thousand times as many wrong ones, and some of those score higher by chance. Near-duplicates and old versions make it worse. Narrow the search first with filters such as product, date or team, then use hybrid search and a reranker, and remove duplicates.",
      },
    ],
    compute: [
      { id: "rg-c1", kind: "systems", q: "10,000 documents of 1,200 tokens each are split into 300-token chunks that overlap by 60 tokens. About how many chunks are there?", answer: chunkCount(10_000, 300, true), unit: "chunks", tolerance: 0.03, working: "Each chunk adds 300 − 60 = 240 new tokens. 10,000 × 1,200 ÷ 240 = 50,000." },
      { id: "rg-c2", kind: "systems", q: "Search finds the right chunk for 90% of questions, reranking keeps it in the prompt 95% of the time, and the model then answers correctly 96% of the time. What percentage of answers are right?", answer: 0.9 * 0.95 * 0.96 * 100, unit: "%", tolerance: 0.02, working: `0.90 × 0.95 × 0.96 = ${(0.9 * 0.95 * 0.96 * 100).toFixed(0)}%. Three good stages in a row still lose nearly one question in five.` },
    ],
  },
  {
    id: "eval-pipeline",
    name: "Eval pipeline",
    questions: [
      {
        id: "ep-1",
        kind: "systems",
        q: "Design the process that decides whether a new prompt or model reaches your users.",
        a: "Run the new and the current version on the same tasks, with a judge that has been checked against people. Block on any must-pass failure, and on a drop in the score. Release to a small share of users and compare live results. Then release to everyone, monitor graded samples, and roll back automatically. Add every failure found on the way to the test set.",
        follow: ["Which of these steps would you build first with one week of time?"],
      },
      {
        id: "ep-2",
        kind: "systems",
        q: "How do you know that a model judge can be trusted?",
        a: "Have people label a sample of answers and compare. Look at how often the judge accepts good answers and how often it rejects bad ones, not only at agreement: if 90% of answers are good, always saying “good” agrees 90% of the time. Kappa corrects for that. Check again when the judge, its prompt or the product changes.",
        follow: ["The judge prefers longer answers. How would you notice?"],
      },
      {
        id: "ep-3",
        kind: "systems",
        q: "Your offline scores keep rising but users are no happier. What could be wrong?",
        a: "The test set may no longer look like real use, or you have tuned to it. The judge may reward something users do not care about, such as length. Or the gains are in areas few people use. Compare offline and online results for past releases, refresh the tasks from production, keep a held-out set, and check the judge against people again.",
      },
      {
        id: "ep-4",
        kind: "systems",
        q: "Should a release have to prove that it is better, or only that it is not worse?",
        a: "It depends on the cost of each mistake. Demanding proof stops most harm, but it also blocks many small real improvements, because proving a one-point gain takes thousands of tasks. Blocking only drops moves faster and relies on the canary and monitoring to catch the rest. Use the strict rule for costly or risky changes, such as a more expensive model.",
        follow: ["What is a non-inferiority margin?"],
      },
      {
        id: "ep-5",
        kind: "systems",
        q: "What should you monitor in production, when nobody tells you which answers are right?",
        a: "Grade a random sample with the same judge as offline, and have people check some of it. Add signals from users: thumbs down, retries, edits, giving up, asking for a person. Watch cost, delay, tool errors and refusals too, since they move at once. Split by user group and task type, because an average can hide one group that got much worse.",
      },
      {
        id: "ep-6",
        kind: "systems",
        q: "The provider updates the model behind your product and you changed nothing. How do you protect yourself?",
        a: "Pin an exact model version where you can, and treat a new version like any other release: tests, canary, monitoring. Run the test set on a schedule as well, so you notice changes you did not make. Keep the old version, or a second provider, ready to switch back to, and record the model version with every logged answer.",
      },
    ],
    compute: [
      { id: "ep-c1", kind: "systems", q: "A new version raises the true share of good answers from 70% to 80%. The judge is right 90% of the time, for good and bad answers alike. How many points does the judged score rise?", answer: (judged(0.8, 0.9) - judged(0.7, 0.9)) * 100, unit: "points", tolerance: 0.02, working: "Judged score = 0.9 × true + 0.1 × (1 − true). 70% reads as 66% and 80% as 74%. The gap shrinks by 2 × 0.9 − 1 = 0.8, to 8 points." },
      { id: "ep-c2", kind: "systems", q: "Two versions run on the same tasks. Only the new one passes 30 of them, and only the old one passes 18. What is the z-score?", answer: (30 - 18) / Math.sqrt(30 + 18), unit: "z", tolerance: 0.03, working: `(30 − 18) ÷ √(30 + 18) = ${(12 / Math.sqrt(48)).toFixed(2)}. That is below 1.96, so a difference this large could still be chance.` },
    ],
  },
  {
    id: "load-balancer",
    name: "Load balancer",
    questions: [
      {
        id: "lb-1",
        kind: "systems",
        q: "Round robin or least connections: when does the choice matter?",
        a: "When requests differ in cost or servers differ in speed. Round robin evens out the number of requests, which is fine if they are all alike. If some take ten times longer, or one server has slowed down, queues build up behind them and round robin keeps adding more. Least connections notices, because a slow server holds on to its requests. It needs fresh load numbers and a way to spot dead servers.",
        follow: ["What if the servers have different sizes?"],
      },
      {
        id: "lb-2",
        kind: "systems",
        q: "A server starts failing instantly, and your error rate jumps far above its share of traffic. Why?",
        a: "It fails so fast that it always looks idle, so a least-loaded balancer sends it more and more. This is often called a black hole. Take servers out on failed health checks and on their real error rate, count recent errors as load, and retry failed requests elsewhere. Put a limit on how many servers can be taken out at once, so a faulty check cannot empty the fleet.",
        follow: ["What should a health check test, and what should it not?"],
      },
      {
        id: "lb-3",
        kind: "systems",
        q: "Why pick the better of two random servers instead of the best of all?",
        a: "With many balancers, load numbers are always a little old. If everyone picks the best, everyone picks the same server, and it is swamped before the next report. Two random choices spread the decision, yet still avoid busy servers. The fullest server ends up only slightly above the average, far better than one random choice, and each decision needs just two numbers.",
      },
      {
        id: "lb-4",
        kind: "systems",
        q: "Traffic spiked for a few seconds and is normal again, but the service stays down. What is happening?",
        a: "Something keeps the overload going, most often retries. Requests time out and are sent again, so servers see several times the real traffic and spend their time on answers nobody waits for. To recover, cut the load: drop requests, turn off retries, and let the queues empty. To prevent it, use retry budgets, growing and random waits between retries, short queues, and deadlines that let a server skip work whose client has gone.",
        follow: ["Three services call each other in a chain, and each one tries three times. How many calls can reach the last?"],
      },
      {
        id: "lb-5",
        kind: "systems",
        q: "The load balancer itself can fail. How do you deal with that?",
        a: "Run several. DNS or a shared address announced from several machines spreads clients over them, and a standby can take over an address within seconds. Keep balancers stateless, or share as little state as possible, so that any of them can take any request. Another choice is to balance in the client or a sidecar, which removes the middle box but means every client must learn about servers and health.",
        follow: ["What is the difference between balancing connections and balancing requests?"],
      },
    ],
    compute: [
      { id: "lb-c1", kind: "systems", q: "500 requests arrive each second and each takes 0.12 s of work. A server works on 8 at once. How many servers do you need to keep them at most 60% busy, with one more in case of a failure?", answer: serversNeeded(500, 0.12, 8, 0.6, 1), unit: "servers", tolerance: 0.001, working: "500 × 0.12 = 60 requests in progress. 60 ÷ 8 = 7.5 servers, ÷ 0.6 = 12.5, rounded up to 13. One spare makes 14." },
      { id: "lb-c2", kind: "systems", q: "A service calls a second one, which calls a third. When a call fails, each caller makes up to 3 attempts. The third service is down. How many calls can one request cause there?", answer: 3 * 3, unit: "calls", tolerance: 0.001, working: "The second service tries 3 times for each call it gets, and the first one calls it 3 times. 3 × 3 = 9." },
    ],
  },
];

export const systemStage = (id: SystemStage["id"]): SystemStage => SYSTEM_STAGES.find((stage) => stage.id === id)!;
