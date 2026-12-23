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
    ],
    next: ["Attention", "Parameter budget"],
  },
  {
    id: "training",
    name: "Training",
    about: "How a model learns from data: the loss, the gradient step, and what the curves mean.",
    verb: "Teach it",
    items: [],
    next: ["Next-token trainer", "Diffusion training"],
  },
  {
    id: "finetuning",
    name: "Fine-tuning",
    about: "Adapting a trained model cheaply: adapters, preference tuning, and what each changes.",
    verb: "Adapt it",
    items: [],
    next: ["LoRA", "SFT vs. DPO"],
  },
  {
    id: "inference",
    name: "Inference",
    about: "What happens when a model answers a request: memory, speed and cost.",
    verb: "Run it",
    items: [{ name: "KV cache", blurb: "A machine you operate: one drawer per request, one pair of cards per token. See why memory grows with context and batch.", href: "#/kv-cache", kind: "Visualizer", has: ["Learn", "Code", "Practice"] }],
    next: ["Sampling", "Diffusion sampler", "GPU memory budget", "Continuous batching"],
  },
  {
    id: "agents",
    name: "AI agents",
    about: "The harness around a model: the tool loop, the context window, memory, and how to evaluate it.",
    verb: "Give it tools",
    items: [],
    next: ["Agent loop and context", "Memory retrieval", "Evals"],
  },
  {
    id: "system-design",
    name: "System design",
    about: "Putting the pieces together under load: serving stacks, agent harnesses and retrieval systems, with their trade-offs.",
    verb: "Scale it",
    items: [],
    next: ["LLM serving stack", "Agent harness", "Retrieval (RAG) system", "Eval pipeline"],
  },
];

/** Which topic a page belongs to, for highlighting the navigation. */
export const TOPIC_OF_PAGE: Readonly<Record<string, TopicId>> = { text: "architecture", image: "architecture", "kv-cache": "inference" };
