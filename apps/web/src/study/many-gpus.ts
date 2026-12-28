import { bestSaveInterval, hoursToFailure } from "@glassbox/inference-core";
import type { AgentStage } from "./agents";

const ring = (2 * 15 * (16e9 / 16)) / 50e9;
const every = bestSaveInterval(5 / 60, hoursToFailure(10_000)) * 60;

export const MANY_GPUS_STAGE: Omit<AgentStage, "id"> & { readonly id: "many-gpus" } = {
  id: "many-gpus",
  name: "Training on many GPUs",
  questions: [
    {
      id: "mg-1",
      kind: "concepts",
      q: "Data, tensor and pipeline parallelism: what does each split, and what does it cost?",
      a: "Data parallelism gives every group of GPUs a full copy of the model and other data. It must sum the gradients once per step, and it stores everything several times. Tensor parallelism cuts every matrix. It saves memory, but the GPUs must talk inside every layer, so it needs very fast links. Pipeline parallelism gives each GPU some of the layers. It sends little, but GPUs wait at the start and end of each step. Large runs combine all three.",
      follow: ["Which of them helps when the model does not fit on one GPU? (Tensor and pipeline. Data parallelism only does if the stored parts are shared out.)"],
    },
    {
      id: "mg-2",
      kind: "systems",
      q: "You have machines with 8 GPUs and slower links between them. How do you place a large model?",
      a: "Give the fastest links to those who talk most. So cut the matrices over the 8 GPUs of one machine, and not over more. If the model still does not fit, split its layers over a few machines, since only the results between layers travel there. Use what is left for copies with other data, which exchange gradients once per step. Then measure: look at how much of the time goes to sending and to waiting.",
      follow: ["What would you change if the links between machines were as fast as those inside? (Matrices could be cut over more GPUs, until the pieces get too small.)"],
    },
    {
      id: "mg-3",
      kind: "theory",
      q: "Why does a ring sum take about the same time for 8 GPUs as for 800?",
      a: "Each GPU cuts its numbers into n chunks and always sends one chunk to its neighbour. It sends 2(n − 1) chunks of size 1/n, so in total just under twice the data, whatever n is. All links are busy at once and nobody is a bottleneck. What does grow is the number of rounds, so the short delay before each message adds up. For small messages or very many GPUs, a tree or a two-level sum is better.",
      follow: ["What if one link in the ring is slow? (Every round waits for it, so the whole sum takes its speed.)"],
    },
    {
      id: "mg-4",
      kind: "systems",
      q: "Training runs out of memory. You may not add GPUs. What do you try, and in which order?",
      a: "First find out what fills the memory. If it is the optimizer state, share it out over the copies, as in ZeRO: with the same total sent, this is almost free. If it is the numbers kept for the way back, use smaller pieces, then recompute them, which costs up to a third more computing. If it is still too much, share out the weights as well, as in FSDP, and pay with more sending. Cutting matrices or layers changes the code most, so it comes last.",
      follow: ["Why do smaller pieces not change the result? (The gradients of all pieces are added before the weights change.)"],
    },
    {
      id: "mg-5",
      kind: "systems",
      q: "A run on 10,000 GPUs keeps stopping. How do you design for that?",
      a: "Expect failures, since with this many parts something breaks every few hours. Save weights, optimizer state, the position in the data and the random state together, and write them in the background, so that training does not wait. Choose how often by the time a save costs and how often things fail. Keep spare machines, find the broken one automatically and restart without a person. Also watch for GPUs that are slow or give wrong numbers without an error, because everybody waits for the slowest.",
      follow: ["The loss jumps right after a restart. What was probably not saved? (The optimizer state or the place in the data.)"],
    },
  ],
  compute: [
    { id: "mg-c1", kind: "systems", q: "16 GPUs sum gradients of 16 GB each around a ring. Every GPU sends 50 GB per second. How many seconds does it take, without delays?", answer: ring, unit: "s", tolerance: 0.02, working: `2 × 15 rounds with 16 ÷ 16 = 1 GB each: 30 GB ÷ 50 GB per second = ${ring.toFixed(1)} s.` },
    { id: "mg-c2", kind: "systems", q: "One GPU fails every 50,000 hours on average, and you use 10,000. A save takes 5 minutes. Use √(2 × time to save × time between failures): how many minutes should lie between saves?", answer: every, unit: "min", tolerance: 0.03, working: `50,000 ÷ 10,000 = 5 hours = 300 minutes between failures. √(2 × 5 × 300) = ${every.toFixed(0)} minutes.` },
  ],
};
