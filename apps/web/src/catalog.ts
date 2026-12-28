/**
 * Everything on the site, by topic. Only built pages are links;
 * what comes next is listed as plain text, never as a dead link.
 */
export type TopicId = "architecture" | "training" | "finetuning" | "inference" | "agents" | "system-design";

export interface CatalogItem {
  readonly name: string;
  /** One short line, shown on the home page. */
  readonly blurb: string;
  readonly href: string;
}

export interface Topic {
  readonly id: TopicId;
  readonly name: string;
  readonly about: string;
  /** What you do at this point in a model's life, in two or three words. */
  readonly verb: string;
  readonly items: readonly CatalogItem[];
  /** Planned pages, not built yet. */
  readonly next: readonly Pick<CatalogItem, "name" | "blurb">[];
}

export const TOPICS: readonly Topic[] = [
  {
    id: "architecture",
    name: "Model architecture",
    about: "What is inside a text model and an image model, stage by stage.",
    verb: "Design it",
    items: [
      { name: "Text model map", blurb: "An LLM on one screen, in 12 stages.", href: "#/text" },
      { name: "Image model map", blurb: "A diffusion pipeline on one screen, in 9 stages.", href: "#/image" },
      { name: "Attention", blurb: "Watch one token read the others.", href: "#/attention" },
      { name: "Position encoding (RoPE)", blurb: "Turn vectors so the model knows word order.", href: "#/position-encoding" },
      { name: "Parameter budget", blurb: "See where 8 billion weights go.", href: "#/parameter-budget" },
      { name: "Mixture of experts", blurb: "Watch a router send each token to two experts.", href: "#/mixture-of-experts" },
      { name: "Long-context attention", blurb: "Look at a window instead of every token.", href: "#/long-context" },
      { name: "State space models", blurb: "Read a sequence with a memory of fixed size.", href: "#/state-space" },
      { name: "Vision-language models", blurb: "Turn a picture into tokens a text model can read.", href: "#/vision-language" },
    ],
    next: [],
  },
  {
    id: "training",
    name: "Training",
    about: "How a model learns from data: the loss, the gradient step, and what the curves mean.",
    verb: "Teach it",
    items: [
      { name: "Tokenizer trainer", blurb: "Merge letters into tokens, pair by pair.", href: "#/tokenizer" },
      { name: "Next-token trainer", blurb: "Train a tiny language model live.", href: "#/next-token-trainer" },
      { name: "Backpropagation", blurb: "Follow one error back through a small network.", href: "#/backpropagation" },
      { name: "Optimizers and schedules", blurb: "Race SGD, momentum and Adam down one slope.", href: "#/optimizers" },
      { name: "Diffusion training", blurb: "Teach a model to turn noise into data.", href: "#/diffusion-training" },
      { name: "Scaling laws", blurb: "Spend a fixed budget on size or on data.", href: "#/scaling-laws" },
      { name: "Training on many GPUs", blurb: "Split the data, the layers or the matrices.", href: "#/many-gpus" },
    ],
    next: [],
  },
  {
    id: "finetuning",
    name: "Fine-tuning",
    about: "Adapting a trained model cheaply: adapters, preference tuning, and what each changes.",
    verb: "Adapt it",
    items: [
      { name: "LoRA", blurb: "Capture a big change with two thin matrices.", href: "#/lora" },
      { name: "QLoRA", blurb: "Fine-tune a 4-bit model on one GPU.", href: "#/qlora" },
      { name: "SFT vs. DPO", blurb: "Tune with examples, comparisons, or both.", href: "#/sft-vs-dpo" },
      { name: "Reward models and RLHF", blurb: "Learn a reward from choices, then watch it get cheated.", href: "#/rlhf" },
      { name: "GRPO for reasoning", blurb: "Learn from which tries got the answer right.", href: "#/grpo" },
      { name: "Distillation", blurb: "Teach a small model with a large one.", href: "#/distillation" },
      { name: "Forgetting", blurb: "See what a model loses as it learns a task.", href: "#/forgetting" },
    ],
    next: [],
  },
  {
    id: "inference",
    name: "Inference",
    about: "What happens when a model answers a request: memory, speed and cost.",
    verb: "Run it",
    items: [
      { name: "KV cache", blurb: "See why memory grows with every token.", href: "#/kv-cache" },
      { name: "Prefix caching", blurb: "Share the work of prompts that start the same.", href: "#/prefix-caching" },
      { name: "Sampling", blurb: "Turn scores into one chosen token.", href: "#/sampling" },
      { name: "Structured output", blurb: "Allow only the tokens that keep the JSON valid.", href: "#/structured-output" },
      { name: "Speculative decoding", blurb: "Let a small model guess and a large one check.", href: "#/speculative-decoding" },
      { name: "GPU memory budget", blurb: "Add requests until the GPU overflows.", href: "#/gpu-memory" },
      { name: "Quantization", blurb: "Store weights in fewer bits and see what breaks.", href: "#/quantization" },
      { name: "Diffusion sampler", blurb: "Follow 260 points from noise to data.", href: "#/diffusion-sampler" },
      { name: "Continuous batching", blurb: "Serve 16 requests without idle slots.", href: "#/continuous-batching" },
      { name: "Splitting prefill and decode", blurb: "Read prompts on some GPUs and write on others.", href: "#/split-serving" },
    ],
    next: [],
  },
  {
    id: "agents",
    name: "AI agents",
    about: "The harness around a model: the tool loop, the context window, memory, and how to evaluate it.",
    verb: "Give it tools",
    items: [
      { name: "Agent loop and context", blurb: "Step through a run as its context grows.", href: "#/agent-loop" },
      { name: "Planning and reflection", blurb: "See when a plan or a second look pays off.", href: "#/planning" },
      { name: "Memory retrieval", blurb: "See which saved notes reach the prompt.", href: "#/memory-retrieval" },
      { name: "Tool selection", blurb: "Find the right tool among hundreds.", href: "#/tool-selection" },
      { name: "Computer use", blurb: "Follow an agent that sees a screen and clicks.", href: "#/computer-use" },
      { name: "Evals", blurb: "Find out how often a test picks the wrong model.", href: "#/evals" },
      { name: "MCP and A2A", blurb: "Read the messages agents send to tools and to each other.", href: "#/agent-protocols" },
      { name: "Multi-agent teams", blurb: "Split a task, and pay for the coordination.", href: "#/agent-teams" },
      { name: "Prompt injection", blurb: "Watch a web page try to take over an agent.", href: "#/prompt-injection" },
    ],
    next: [],
  },
  {
    id: "system-design",
    name: "System design",
    about: "Putting the pieces together under load: serving stacks, agent harnesses and retrieval systems, with their trade-offs.",
    verb: "Scale it",
    items: [
      { name: "Agent harness", blurb: "Keep 400 tasks alive through crashes and hangs.", href: "#/agent-harness" },
      { name: "LLM serving stack", blurb: "Serve 30 requests a second for the lowest price.", href: "#/serving-stack" },
      { name: "RAG system", blurb: "Find where 1,000 questions lose their answers.", href: "#/rag-system" },
      { name: "Eval pipeline", blurb: "Let good changes ship and stop the bad ones.", href: "#/eval-pipeline" },
      { name: "Load balancer", blurb: "Spread requests over servers that slow down and fail.", href: "#/load-balancer" },
      { name: "Caching", blurb: "Pick what to keep, for how long, and what to do when it is stale.", href: "#/caching" },
      { name: "Message queues and retries", blurb: "Survive a crash without doing the work twice.", href: "#/message-queues" },
      { name: "Database scaling", blurb: "Add replicas, then shards, and see what breaks.", href: "#/database-scaling" },
      { name: "Rate limiting", blurb: "Let bursts through and stop floods.", href: "#/rate-limiting" },
    ],
    next: [],
  },
];

/** Which topic a page belongs to, for highlighting the navigation. */
export const TOPIC_OF_PAGE: Readonly<Record<string, TopicId>> = { text: "architecture", image: "architecture", attention: "architecture", "kv-cache": "inference", sampling: "inference", "gpu-memory": "inference", "agent-loop": "agents", "memory-retrieval": "agents", evals: "agents", "next-token-trainer": "training", lora: "finetuning", "diffusion-training": "training", "diffusion-sampler": "inference", "continuous-batching": "inference", "sft-vs-dpo": "finetuning", "agent-harness": "system-design", "serving-stack": "system-design", "rag-system": "system-design", "eval-pipeline": "system-design", "load-balancer": "system-design", "parameter-budget": "architecture", "agent-protocols": "agents", "backpropagation": "training", "position-encoding": "architecture", "speculative-decoding": "inference", "caching": "system-design", "mixture-of-experts": "architecture", "qlora": "finetuning", "prompt-injection": "agents", "message-queues": "system-design", "optimizers": "training", "quantization": "inference", "tool-selection": "agents", "database-scaling": "system-design", "tokenizer": "training", "rlhf": "finetuning", "prefix-caching": "inference", "rate-limiting": "system-design", "long-context": "architecture", "scaling-laws": "training", "grpo": "finetuning", "structured-output": "inference", "state-space": "architecture", "many-gpus": "training", "distillation": "finetuning", "planning": "agents", "vision-language": "architecture", "forgetting": "finetuning", "split-serving": "inference", "agent-teams": "agents", "computer-use": "agents" };
