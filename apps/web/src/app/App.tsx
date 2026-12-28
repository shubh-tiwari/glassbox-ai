import * as React from "react";
import { TOPICS, TOPIC_OF_PAGE } from "../catalog";
import { NextPage, Pager, PathStrip, neighbours } from "../components/Path";
import { AgentLoopPage } from "../pages/AgentLoopPage";
import { AttentionPage } from "../pages/AttentionPage";
import { BatchingPage } from "../pages/BatchingPage";
import { DiffusionSamplerPage } from "../pages/DiffusionSamplerPage";
import { DiffusionTrainingPage } from "../pages/DiffusionTrainingPage";
import { SftDpoPage } from "../pages/SftDpoPage";
import { HarnessPage } from "../pages/HarnessPage";
import { LoadBalancerPage } from "../pages/LoadBalancerPage";
import { VisionLanguagePage } from "../pages/VisionLanguagePage";
import { ForgettingPage } from "../pages/ForgettingPage";
import { SplitServingPage } from "../pages/SplitServingPage";
import { AgentTeamsPage } from "../pages/AgentTeamsPage";
import { ComputerUsePage } from "../pages/ComputerUsePage";
import { StateSpacePage } from "../pages/StateSpacePage";
import { ManyGpusPage } from "../pages/ManyGpusPage";
import { DistillationPage } from "../pages/DistillationPage";
import { PlanningPage } from "../pages/PlanningPage";
import { LongContextPage } from "../pages/LongContextPage";
import { ScalingPage } from "../pages/ScalingPage";
import { GrpoPage } from "../pages/GrpoPage";
import { StructuredPage } from "../pages/StructuredPage";
import { TokenizerPage } from "../pages/TokenizerPage";
import { RlhfPage } from "../pages/RlhfPage";
import { PrefixPage } from "../pages/PrefixPage";
import { RateLimitPage } from "../pages/RateLimitPage";
import { OptimizersPage } from "../pages/OptimizersPage";
import { QuantizationPage } from "../pages/QuantizationPage";
import { ToolsPage } from "../pages/ToolsPage";
import { DatabasePage } from "../pages/DatabasePage";
import { MoePage } from "../pages/MoePage";
import { QloraPage } from "../pages/QloraPage";
import { InjectionPage } from "../pages/InjectionPage";
import { QueuesPage } from "../pages/QueuesPage";
import { BackpropPage } from "../pages/BackpropPage";
import { RopePage } from "../pages/RopePage";
import { SpeculativePage } from "../pages/SpeculativePage";
import { CachingPage } from "../pages/CachingPage";
import { ServingStackPage } from "../pages/ServingStackPage";
import { RagPage } from "../pages/RagPage";
import { EvalPipelinePage } from "../pages/EvalPipelinePage";
import { EvalsPage } from "../pages/EvalsPage";
import { GpuMemoryPage } from "../pages/GpuMemoryPage";
import { HomePage } from "../pages/HomePage";
import { ImageMapPage } from "../pages/ImageMapPage";
import { KvCachePage } from "../pages/KvCachePage";
import { LoraPage } from "../pages/LoraPage";
import { MemoryRetrievalPage } from "../pages/MemoryRetrievalPage";
import { ParameterBudgetPage } from "../pages/ParameterBudgetPage";
import { PracticePage } from "../pages/PracticePage";
import { ProtocolsPage } from "../pages/ProtocolsPage";
import { SamplingPage } from "../pages/SamplingPage";
import { TextMapPage } from "../pages/TextMapPage";
import { TrainerPage } from "../pages/TrainerPage";
import { useRoute } from "../study/route";

type Theme = "dark" | "light";

const PAGES = ["text", "image", "attention", "kv-cache", "sampling", "gpu-memory", "agent-loop", "memory-retrieval", "evals", "next-token-trainer", "lora", "diffusion-sampler", "diffusion-training", "continuous-batching", "sft-vs-dpo", "agent-harness", "serving-stack", "rag-system", "eval-pipeline", "load-balancer", "backpropagation", "position-encoding", "speculative-decoding", "caching", "mixture-of-experts", "qlora", "prompt-injection", "message-queues", "optimizers", "quantization", "tool-selection", "database-scaling", "tokenizer", "rlhf", "prefix-caching", "rate-limiting", "long-context", "scaling-laws", "grpo", "structured-output", "state-space", "many-gpus", "distillation", "planning", "vision-language", "forgetting", "split-serving", "agent-teams", "computer-use", "parameter-budget", "agent-protocols", "questions"] as const;

export function App() {
  const [theme, setTheme] = React.useState<Theme>("dark");
  const route = useRoute();
  // Kept here so the flow stays the way it was left while moving between pages.
  const [expanded, setExpanded] = React.useState(false);
  // "#kv-cache" and "#/practice" are older addresses that still work.
  const name = route.page === "practice" ? "questions" : route.page;
  const page = PAGES.find((p) => p === name) ?? "home";
  // On the Questions page the address may name a topic or a page to filter by.
  const about = page === "questions" ? (route.stage ?? "") : page;
  const topic = TOPIC_OF_PAGE[about] ?? TOPICS.find((t) => t.id === about)?.id ?? null;

  const next = React.useMemo(() => neighbours(page, route.stage).next, [page, route.stage]);

  // A new page starts at its top; moving between tabs or stages of one page does not jump.
  React.useEffect(() => {
    if (page !== "home") window.scrollTo(0, 0);
  }, [page]);

  return (
    <div className="iso shell" data-theme={theme}>
      <header className="topbar">
        {/* Home opens at the step you are in. */}
        <a className="brand" href={topic ? `#/topic/${topic}` : "#/"}>
          GLASSBOX
        </a>
        <nav aria-label="Site">
          <a href={topic ? `#/topic/${topic}` : "#/"} aria-current={page === "home" ? "page" : undefined}>
            Topics
          </a>
          <a href="#/questions" aria-current={page === "questions" ? "page" : undefined}>
            Questions
          </a>
        </nav>
        <button type="button" className="theme" onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}>
          {theme === "dark" ? "Light" : "Dark"} theme
        </button>
      </header>
      <main>
        {page === "home" ? <HomePage focus={route.page === "topic" ? route.stage : null} /> : null}
        {page !== "home" && page !== "questions" ? <PathStrip page={page} tab={route.stage} expanded={expanded} onExpand={setExpanded} /> : null}
        <NextPage.Provider value={next}>
          {page === "text" ? <TextMapPage stage={route.stage} /> : null}
          {page === "image" ? <ImageMapPage stage={route.stage} /> : null}
          {page === "attention" ? <AttentionPage tab={route.stage} /> : null}
          {page === "kv-cache" ? <KvCachePage tab={route.stage} /> : null}
          {page === "sampling" ? <SamplingPage tab={route.stage} /> : null}
          {page === "gpu-memory" ? <GpuMemoryPage tab={route.stage} /> : null}
          {page === "agent-loop" ? <AgentLoopPage tab={route.stage} /> : null}
          {page === "memory-retrieval" ? <MemoryRetrievalPage tab={route.stage} /> : null}
          {page === "evals" ? <EvalsPage tab={route.stage} /> : null}
          {page === "next-token-trainer" ? <TrainerPage tab={route.stage} /> : null}
          {page === "lora" ? <LoraPage tab={route.stage} /> : null}
          {page === "diffusion-sampler" ? <DiffusionSamplerPage tab={route.stage} /> : null}
          {page === "diffusion-training" ? <DiffusionTrainingPage tab={route.stage} /> : null}
          {page === "continuous-batching" ? <BatchingPage tab={route.stage} /> : null}
          {page === "sft-vs-dpo" ? <SftDpoPage tab={route.stage} /> : null}
          {page === "agent-harness" ? <HarnessPage tab={route.stage} /> : null}
          {page === "serving-stack" ? <ServingStackPage tab={route.stage} /> : null}
          {page === "rag-system" ? <RagPage tab={route.stage} /> : null}
          {page === "eval-pipeline" ? <EvalPipelinePage tab={route.stage} /> : null}
          {page === "load-balancer" ? <LoadBalancerPage tab={route.stage} /> : null}
          {page === "vision-language" ? <VisionLanguagePage tab={route.stage} /> : null}
          {page === "forgetting" ? <ForgettingPage tab={route.stage} /> : null}
          {page === "split-serving" ? <SplitServingPage tab={route.stage} /> : null}
          {page === "agent-teams" ? <AgentTeamsPage tab={route.stage} /> : null}
          {page === "computer-use" ? <ComputerUsePage tab={route.stage} /> : null}
          {page === "state-space" ? <StateSpacePage tab={route.stage} /> : null}
          {page === "many-gpus" ? <ManyGpusPage tab={route.stage} /> : null}
          {page === "distillation" ? <DistillationPage tab={route.stage} /> : null}
          {page === "planning" ? <PlanningPage tab={route.stage} /> : null}
          {page === "long-context" ? <LongContextPage tab={route.stage} /> : null}
          {page === "scaling-laws" ? <ScalingPage tab={route.stage} /> : null}
          {page === "grpo" ? <GrpoPage tab={route.stage} /> : null}
          {page === "structured-output" ? <StructuredPage tab={route.stage} /> : null}
          {page === "tokenizer" ? <TokenizerPage tab={route.stage} /> : null}
          {page === "rlhf" ? <RlhfPage tab={route.stage} /> : null}
          {page === "prefix-caching" ? <PrefixPage tab={route.stage} /> : null}
          {page === "rate-limiting" ? <RateLimitPage tab={route.stage} /> : null}
          {page === "optimizers" ? <OptimizersPage tab={route.stage} /> : null}
          {page === "quantization" ? <QuantizationPage tab={route.stage} /> : null}
          {page === "tool-selection" ? <ToolsPage tab={route.stage} /> : null}
          {page === "database-scaling" ? <DatabasePage tab={route.stage} /> : null}
          {page === "mixture-of-experts" ? <MoePage tab={route.stage} /> : null}
          {page === "qlora" ? <QloraPage tab={route.stage} /> : null}
          {page === "prompt-injection" ? <InjectionPage tab={route.stage} /> : null}
          {page === "message-queues" ? <QueuesPage tab={route.stage} /> : null}
          {page === "backpropagation" ? <BackpropPage tab={route.stage} /> : null}
          {page === "position-encoding" ? <RopePage tab={route.stage} /> : null}
          {page === "speculative-decoding" ? <SpeculativePage tab={route.stage} /> : null}
          {page === "caching" ? <CachingPage tab={route.stage} /> : null}
          {page === "parameter-budget" ? <ParameterBudgetPage tab={route.stage} /> : null}
          {page === "agent-protocols" ? <ProtocolsPage tab={route.stage} /> : null}
          {page === "questions" ? <PracticePage about={route.stage} /> : null}
        </NextPage.Provider>
        <Pager page={page} tab={route.stage} />
      </main>
    </div>
  );
}
