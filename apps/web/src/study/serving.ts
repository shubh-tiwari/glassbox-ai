import { STEP_COST } from "@glassbox/inference-core";
import type { AgentStage } from "./agents";

const stepMs = (read: number, write: number) => STEP_COST.step + STEP_COST.read * read + STEP_COST.write * write;

export const BATCHING_STAGE: Omit<AgentStage, "id"> & { readonly id: "continuous-batching" } = {
  id: "continuous-batching",
  name: "Continuous batching",
  questions: [
    {
      id: "cb-1",
      kind: "systems",
      q: "Why does static batching waste so much of the GPU when serving an LLM?",
      a: "Output lengths differ a lot and are not known in advance. A static batch runs until its longest answer is done, so slots whose request finished early do no useful work, and new requests cannot start. Continuous batching schedules at every step: finished requests leave and waiting ones take their slots.",
      follow: ["When is static batching good enough? (Offline jobs with similar lengths.)"],
    },
    {
      id: "cb-2",
      kind: "systems",
      q: "What limits the batch size in continuous batching?",
      a: "Usually KV cache memory: every running request holds a cache that grows with each token. The scheduler must also decide what to do when memory runs out mid-run. The common choices are to evict a request and recompute its prompt later, or to swap its cache to CPU memory.",
      follow: ["How does paged KV memory help?"],
    },
    {
      id: "cb-3",
      kind: "systems",
      q: "Users report that streaming text sometimes freezes for half a second. What is a likely cause, and the fix?",
      a: "A long prompt being read in the same step as everyone else's decode. The step takes as long as the whole prefill, so all streams pause. Chunked prefill splits the prompt over several steps and mixes it with decode. The alternative is to run prefill and decode on separate machines and move the cache between them.",
      follow: ["What does chunking do to the long request's own first-token time?"],
    },
    {
      id: "cb-4",
      kind: "systems",
      q: "Which latency numbers do you track for a streaming LLM service?",
      a: "Time to first token, which covers queueing and prefill, and time between tokens, which covers decode speed and stalls. Report high percentiles as well as averages, because queueing and long prompts hurt a minority badly. Alongside them, track throughput that still meets the latency targets, often called goodput.",
    },
    {
      id: "cb-5",
      kind: "systems",
      q: "Requests arrive faster than the service can finish them. What happens, and what can you do?",
      a: "The queue grows without limit and so does the wait; no scheduler can fix that. Add capacity, or reduce work per request with smaller models, shorter outputs or prefix caching. Meanwhile, protect the service by capping the queue and rejecting early, or by serving important traffic first.",
      follow: ["Why does latency climb steeply before 100% utilisation?"],
    },
  ],
  compute: [
    { id: "cb-c1", kind: "systems", q: "One step takes 20 ms, plus 0.1 ms per prompt token read, plus 0.5 ms per request that is writing. Eight requests are writing and none are reading. How many tokens per second does the engine produce?", answer: 8000 / stepMs(0, 8), unit: "tokens/s", tolerance: 0.02, working: `The step takes 20 + 8 × 0.5 = ${stepMs(0, 8)} ms and yields 8 tokens: 8 ÷ 0.024 = ${(8000 / stepMs(0, 8)).toFixed(0)}.` },
    { id: "cb-c2", kind: "systems", q: "Same step costs. With eight requests writing, a new request brings a 6,000-token prompt, read in one step. How long is that step, in ms?", answer: stepMs(6000, 8), unit: "ms", tolerance: 0.02, working: `20 + 6,000 × 0.1 + 8 × 0.5 = ${stepMs(6000, 8)} ms. All eight streams pause for that long.` },
  ],
};
