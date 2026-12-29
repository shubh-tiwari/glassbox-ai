/**
 * Every page is its own file, fetched when someone goes there (or points at a link to it),
 * so a first visit does not download the whole site.
 */
import type * as React from "react";

/** `route` is the part after the page's name: a tab, a stage or a topic. */
type Page = React.ComponentType<{ route: string | null }>;

const LOADERS = {
  "text": () => import("../pages/TextMapPage").then((m) => ({ route }) => <m.TextMapPage stage={route} />),
  "image": () => import("../pages/ImageMapPage").then((m) => ({ route }) => <m.ImageMapPage stage={route} />),
  "attention": () => import("../pages/AttentionPage").then((m) => ({ route }) => <m.AttentionPage tab={route} />),
  "kv-cache": () => import("../pages/KvCachePage").then((m) => ({ route }) => <m.KvCachePage tab={route} />),
  "sampling": () => import("../pages/SamplingPage").then((m) => ({ route }) => <m.SamplingPage tab={route} />),
  "gpu-memory": () => import("../pages/GpuMemoryPage").then((m) => ({ route }) => <m.GpuMemoryPage tab={route} />),
  "agent-loop": () => import("../pages/AgentLoopPage").then((m) => ({ route }) => <m.AgentLoopPage tab={route} />),
  "memory-retrieval": () => import("../pages/MemoryRetrievalPage").then((m) => ({ route }) => <m.MemoryRetrievalPage tab={route} />),
  "evals": () => import("../pages/EvalsPage").then((m) => ({ route }) => <m.EvalsPage tab={route} />),
  "next-token-trainer": () => import("../pages/TrainerPage").then((m) => ({ route }) => <m.TrainerPage tab={route} />),
  "lora": () => import("../pages/LoraPage").then((m) => ({ route }) => <m.LoraPage tab={route} />),
  "diffusion-sampler": () => import("../pages/DiffusionSamplerPage").then((m) => ({ route }) => <m.DiffusionSamplerPage tab={route} />),
  "diffusion-training": () => import("../pages/DiffusionTrainingPage").then((m) => ({ route }) => <m.DiffusionTrainingPage tab={route} />),
  "continuous-batching": () => import("../pages/BatchingPage").then((m) => ({ route }) => <m.BatchingPage tab={route} />),
  "sft-vs-dpo": () => import("../pages/SftDpoPage").then((m) => ({ route }) => <m.SftDpoPage tab={route} />),
  "agent-harness": () => import("../pages/HarnessPage").then((m) => ({ route }) => <m.HarnessPage tab={route} />),
  "serving-stack": () => import("../pages/ServingStackPage").then((m) => ({ route }) => <m.ServingStackPage tab={route} />),
  "rag-system": () => import("../pages/RagPage").then((m) => ({ route }) => <m.RagPage tab={route} />),
  "eval-pipeline": () => import("../pages/EvalPipelinePage").then((m) => ({ route }) => <m.EvalPipelinePage tab={route} />),
  "load-balancer": () => import("../pages/LoadBalancerPage").then((m) => ({ route }) => <m.LoadBalancerPage tab={route} />),
  "backpropagation": () => import("../pages/BackpropPage").then((m) => ({ route }) => <m.BackpropPage tab={route} />),
  "position-encoding": () => import("../pages/RopePage").then((m) => ({ route }) => <m.RopePage tab={route} />),
  "speculative-decoding": () => import("../pages/SpeculativePage").then((m) => ({ route }) => <m.SpeculativePage tab={route} />),
  "caching": () => import("../pages/CachingPage").then((m) => ({ route }) => <m.CachingPage tab={route} />),
  "mixture-of-experts": () => import("../pages/MoePage").then((m) => ({ route }) => <m.MoePage tab={route} />),
  "qlora": () => import("../pages/QloraPage").then((m) => ({ route }) => <m.QloraPage tab={route} />),
  "prompt-injection": () => import("../pages/InjectionPage").then((m) => ({ route }) => <m.InjectionPage tab={route} />),
  "message-queues": () => import("../pages/QueuesPage").then((m) => ({ route }) => <m.QueuesPage tab={route} />),
  "optimizers": () => import("../pages/OptimizersPage").then((m) => ({ route }) => <m.OptimizersPage tab={route} />),
  "quantization": () => import("../pages/QuantizationPage").then((m) => ({ route }) => <m.QuantizationPage tab={route} />),
  "tool-selection": () => import("../pages/ToolsPage").then((m) => ({ route }) => <m.ToolsPage tab={route} />),
  "database-scaling": () => import("../pages/DatabasePage").then((m) => ({ route }) => <m.DatabasePage tab={route} />),
  "tokenizer": () => import("../pages/TokenizerPage").then((m) => ({ route }) => <m.TokenizerPage tab={route} />),
  "rlhf": () => import("../pages/RlhfPage").then((m) => ({ route }) => <m.RlhfPage tab={route} />),
  "prefix-caching": () => import("../pages/PrefixPage").then((m) => ({ route }) => <m.PrefixPage tab={route} />),
  "rate-limiting": () => import("../pages/RateLimitPage").then((m) => ({ route }) => <m.RateLimitPage tab={route} />),
  "long-context": () => import("../pages/LongContextPage").then((m) => ({ route }) => <m.LongContextPage tab={route} />),
  "scaling-laws": () => import("../pages/ScalingPage").then((m) => ({ route }) => <m.ScalingPage tab={route} />),
  "grpo": () => import("../pages/GrpoPage").then((m) => ({ route }) => <m.GrpoPage tab={route} />),
  "structured-output": () => import("../pages/StructuredPage").then((m) => ({ route }) => <m.StructuredPage tab={route} />),
  "state-space": () => import("../pages/StateSpacePage").then((m) => ({ route }) => <m.StateSpacePage tab={route} />),
  "many-gpus": () => import("../pages/ManyGpusPage").then((m) => ({ route }) => <m.ManyGpusPage tab={route} />),
  "distillation": () => import("../pages/DistillationPage").then((m) => ({ route }) => <m.DistillationPage tab={route} />),
  "planning": () => import("../pages/PlanningPage").then((m) => ({ route }) => <m.PlanningPage tab={route} />),
  "vision-language": () => import("../pages/VisionLanguagePage").then((m) => ({ route }) => <m.VisionLanguagePage tab={route} />),
  "forgetting": () => import("../pages/ForgettingPage").then((m) => ({ route }) => <m.ForgettingPage tab={route} />),
  "split-serving": () => import("../pages/SplitServingPage").then((m) => ({ route }) => <m.SplitServingPage tab={route} />),
  "agent-teams": () => import("../pages/AgentTeamsPage").then((m) => ({ route }) => <m.AgentTeamsPage tab={route} />),
  "computer-use": () => import("../pages/ComputerUsePage").then((m) => ({ route }) => <m.ComputerUsePage tab={route} />),
  "parameter-budget": () => import("../pages/ParameterBudgetPage").then((m) => ({ route }) => <m.ParameterBudgetPage tab={route} />),
  "agent-protocols": () => import("../pages/ProtocolsPage").then((m) => ({ route }) => <m.ProtocolsPage tab={route} />),
  "questions": () => import("../pages/PracticePage").then((m) => ({ route }) => <m.PracticePage about={route} />),
} satisfies Record<string, () => Promise<Page>>;

export type PageId = keyof typeof LOADERS;

/** The page an address names, or null for the home page. "#/practice" is an older address that still works. */
export const pageId = (name: string): PageId | null => (name === "practice" ? "questions" : Object.hasOwn(LOADERS, name) ? (name as PageId) : null);

const loaded = new Map<PageId, Page>();
const loading = new Map<PageId, Promise<void>>();

export const loadedPage = (id: PageId): Page | undefined => loaded.get(id);

/** Fetches a page once. After a failure, the next call tries again. */
export function loadPage(id: PageId): Promise<void> {
  if (loaded.has(id)) return Promise.resolve();
  let wait = loading.get(id);
  if (!wait) {
    wait = LOADERS[id]()
      .then((page) => void loaded.set(id, page))
      .finally(() => loading.delete(id));
    loading.set(id, wait);
  }
  return wait;
}
