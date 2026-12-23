import type { AgentStage } from "./agents";

type SystemStage = Omit<AgentStage, "id"> & { readonly id: "agent-harness" };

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
];

export const systemStage = (id: SystemStage["id"]): SystemStage => SYSTEM_STAGES.find((stage) => stage.id === id)!;
