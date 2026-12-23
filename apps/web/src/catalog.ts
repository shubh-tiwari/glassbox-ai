/**
 * Everything on the site, by topic. Only built pages are links;
 * what comes next is listed as plain text, never as a dead link.
 */
export type TopicId = "architecture" | "training" | "finetuning" | "inference" | "agents" | "system-design";

export interface CatalogItem {
  readonly name: string;
  readonly blurb: string;
  readonly href: string;
  readonly kind: "Map" | "Visualizer";
  /** Which of the extra tabs this page has so far. */
  readonly has: readonly ("Learn" | "Code" | "Practice" | "Questions")[];
}

export interface Topic {
  readonly id: TopicId;
  readonly name: string;
  readonly about: string;
  /** What you do at this point in a model's life, in two or three words. */
  readonly verb: string;
  readonly items: readonly CatalogItem[];
  readonly next: readonly string[];
}

export const TOPICS: readonly Topic[] = [
  {
    id: "architecture",
    name: "Model architecture",
    about: "What is inside a text model and an image model, stage by stage.",
    verb: "Design it",
    items: [
      { name: "Text model map", blurb: "An LLM on one screen: tokenizer, transformer block, output layer, sampling and the loop. 12 stages, each with its sizes for the model you pick.", href: "#/text", kind: "Map", has: ["Questions"] },
      { name: "Image model map", blurb: "A diffusion pipeline on one screen: text encoder, noise, the denoising loop and the VAE. 9 stages, with a toy model you can run.", href: "#/image", kind: "Map", has: ["Questions"] },
      { name: "Attention", blurb: "Watch one token read the others. Four hand-built heads, a sharpness dial, and a mask you can switch off to see what it hides.", href: "#/attention", kind: "Visualizer", has: ["Learn", "Code", "Practice"] },
    ],
    next: ["Parameter budget"],
  },
  {
    id: "training",
    name: "Training",
    about: "How a model learns from data: the loss, the gradient step, and what the curves mean.",
    verb: "Teach it",
    items: [
      { name: "Next-token trainer", blurb: "Train a tiny language model in your browser. Watch the loss fall, the table fill in, and the text improve, then push it into overfitting.", href: "#/next-token-trainer", kind: "Visualizer", has: ["Learn", "Code", "Practice"] },
      { name: "Diffusion training", blurb: "Hide data in noise and train a model to point back to it. The whole model is one coloured map you can watch fill in.", href: "#/diffusion-training", kind: "Visualizer", has: ["Learn", "Code", "Practice"] },
    ],
    next: [],
  },
  {
    id: "finetuning",
    name: "Fine-tuning",
    about: "Adapting a trained model cheaply: adapters, preference tuning, and what each changes.",
    verb: "Adapt it",
    items: [
      { name: "LoRA", blurb: "See how much of a weight change two thin matrices can capture, and what that saves when training a real model.", href: "#/lora", kind: "Visualizer", has: ["Learn", "Code", "Practice"] },
      { name: "SFT vs. DPO", blurb: "Tune a small model with example answers, with comparisons, or with both. See what each can teach and what it cannot.", href: "#/sft-vs-dpo", kind: "Visualizer", has: ["Learn", "Code", "Practice"] },
    ],
    next: [],
  },
  {
    id: "inference",
    name: "Inference",
    about: "What happens when a model answers a request: memory, speed and cost.",
    verb: "Run it",
    items: [
      { name: "KV cache", blurb: "A machine you operate: one drawer per request, one pair of cards per token. See why memory grows with context and batch.", href: "#/kv-cache", kind: "Visualizer", has: ["Learn", "Code", "Practice"] },
      { name: "Sampling", blurb: "From scores to one chosen token. Turn temperature, top-k and top-p, then draw tokens and watch the same random numbers land differently.", href: "#/sampling", kind: "Visualizer", has: ["Learn", "Code", "Practice"] },
      { name: "GPU memory budget", blurb: "How many requests fit on one GPU? Weights once, a cache per request. Add requests until it overflows, then quantize and try again.", href: "#/gpu-memory", kind: "Visualizer", has: ["Learn", "Code", "Practice"] },
      { name: "Diffusion sampler", blurb: "Follow 260 points from noise to data. Compare solvers, change the step count, and bend the paths with a prompt.", href: "#/diffusion-sampler", kind: "Visualizer", has: ["Learn", "Code", "Practice"] },
      { name: "Continuous batching", blurb: "Serve the same 16 requests two ways on one clock. See slots sit idle, the queue build up, and one huge prompt freeze everyone.", href: "#/continuous-batching", kind: "Visualizer", has: ["Learn", "Code", "Practice"] },
    ],
    next: [],
  },
  {
    id: "agents",
    name: "AI agents",
    about: "The harness around a model: the tool loop, the context window, memory, and how to evaluate it.",
    verb: "Give it tools",
    items: [
      { name: "Agent loop and context", blurb: "Step through a run turn by turn. See the context grow, what caching saves, and what happens when the window runs out.", href: "#/agent-loop", kind: "Visualizer", has: ["Learn", "Code", "Practice"] },
      { name: "Memory retrieval", blurb: "Ask a question and see how twelve saved notes are scored, why each one matched, and which reach the prompt.", href: "#/memory-retrieval", kind: "Visualizer", has: ["Learn", "Code", "Practice"] },
      { name: "Evals", blurb: "Set the true quality of two models, run an eval, and find out how often it picks the wrong winner.", href: "#/evals", kind: "Visualizer", has: ["Learn", "Code", "Practice"] },
    ],
    next: [],
  },
  {
    id: "system-design",
    name: "System design",
    about: "Putting the pieces together under load: serving stacks, agent harnesses and retrieval systems, with their trade-offs.",
    verb: "Scale it",
    items: [
      { name: "Agent harness", blurb: "Send 400 tasks through an agent system where tools hang, workers crash and models loop. Add safeguards until it meets every goal.", href: "#/agent-harness", kind: "Visualizer", has: ["Learn", "Code", "Practice"] },
      { name: "LLM serving stack", blurb: "Serve 30 requests a second through a gateway, a router and two groups of GPUs. Meet five goals for the lowest price.", href: "#/serving-stack", kind: "Visualizer", has: ["Learn", "Code", "Practice"] },
      { name: "RAG system", blurb: "Follow 1,000 questions through chunking, search, reranking and the prompt. See where each one is lost, and fix that stage.", href: "#/rag-system", kind: "Visualizer", has: ["Learn", "Code", "Practice"] },
    ],
    next: ["Eval pipeline"],
  },
];

/** Which topic a page belongs to, for highlighting the navigation. */
export const TOPIC_OF_PAGE: Readonly<Record<string, TopicId>> = { text: "architecture", image: "architecture", attention: "architecture", "kv-cache": "inference", sampling: "inference", "gpu-memory": "inference", "agent-loop": "agents", "memory-retrieval": "agents", evals: "agents", "next-token-trainer": "training", lora: "finetuning", "diffusion-training": "training", "diffusion-sampler": "inference", "continuous-batching": "inference", "sft-vs-dpo": "finetuning", "agent-harness": "system-design", "serving-stack": "system-design", "rag-system": "system-design" };
