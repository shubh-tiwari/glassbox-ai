/** The practice exercises' own files, shown on the Code and Practice tabs exactly as they are on disk. */
import * as React from "react";

export interface Exercise {
  readonly folder: string;
  readonly testFile: string;
}

export const EXERCISES = {
  kvCache: { folder: "01-kv-cache", testFile: "test_kv_cache.py" },
  attention: { folder: "02-attention", testFile: "test_attention.py" },
  sampling: { folder: "03-sampling", testFile: "test_sampling.py" },
  gpuMemory: { folder: "04-gpu-memory", testFile: "test_gpu_memory.py" },
  agentLoop: { folder: "05-agent-loop", testFile: "test_agent_loop.py" },
  memoryRetrieval: { folder: "06-memory-retrieval", testFile: "test_memory_retrieval.py" },
  evals: { folder: "07-evals", testFile: "test_evals.py" },
  trainer: { folder: "08-next-token-trainer", testFile: "test_next_token_trainer.py" },
  lora: { folder: "09-lora", testFile: "test_lora.py" },
  diffusionSampler: { folder: "10-diffusion-sampler", testFile: "test_diffusion_sampler.py" },
  diffusionTraining: { folder: "11-diffusion-training", testFile: "test_diffusion_training.py" },
  continuousBatching: { folder: "12-continuous-batching", testFile: "test_continuous_batching.py" },
  sftVsDpo: { folder: "13-sft-vs-dpo", testFile: "test_sft_vs_dpo.py" },
  agentHarness: { folder: "14-agent-harness", testFile: "test_agent_harness.py" },
  servingStack: { folder: "15-serving-stack", testFile: "test_serving_stack.py" },
  ragSystem: { folder: "16-rag-system", testFile: "test_rag_system.py" },
  evalPipeline: { folder: "17-eval-pipeline", testFile: "test_eval_pipeline.py" },
  parameterBudget: { folder: "18-parameter-budget", testFile: "test_parameter_budget.py" },
  agentProtocols: { folder: "19-agent-protocols", testFile: "test_agent_protocols.py" },
  loadBalancer: { folder: "20-load-balancer", testFile: "test_load_balancer.py" },
  backpropagation: { folder: "21-backpropagation", testFile: "test_backpropagation.py" },
  positionEncoding: { folder: "22-position-encoding", testFile: "test_position_encoding.py" },
  speculativeDecoding: { folder: "23-speculative-decoding", testFile: "test_speculative_decoding.py" },
  caching: { folder: "24-caching", testFile: "test_caching.py" },
  mixtureOfExperts: { folder: "25-mixture-of-experts", testFile: "test_mixture_of_experts.py" },
  qlora: { folder: "26-qlora", testFile: "test_qlora.py" },
  promptInjection: { folder: "27-prompt-injection", testFile: "test_prompt_injection.py" },
  messageQueues: { folder: "28-message-queues", testFile: "test_message_queues.py" },
  optimizers: { folder: "29-optimizers", testFile: "test_optimizers.py" },
  quantization: { folder: "30-quantization", testFile: "test_quantization.py" },
  toolSelection: { folder: "31-tool-selection", testFile: "test_tool_selection.py" },
  databaseScaling: { folder: "32-database-scaling", testFile: "test_database_scaling.py" },
  tokenizer: { folder: "33-tokenizer", testFile: "test_tokenizer.py" },
  rlhf: { folder: "34-rlhf", testFile: "test_rlhf.py" },
  prefixCaching: { folder: "35-prefix-caching", testFile: "test_prefix_caching.py" },
  rateLimiting: { folder: "36-rate-limiting", testFile: "test_rate_limiting.py" },
  longContext: { folder: "37-long-context", testFile: "test_long_context.py" },
  scalingLaws: { folder: "38-scaling-laws", testFile: "test_scaling_laws.py" },
  grpo: { folder: "39-grpo", testFile: "test_grpo.py" },
  structuredOutput: { folder: "40-structured-output", testFile: "test_structured_output.py" },
  stateSpace: { folder: "41-state-space", testFile: "test_state_space.py" },
  manyGpus: { folder: "42-many-gpus", testFile: "test_many_gpus.py" },
  distillation: { folder: "43-distillation", testFile: "test_distillation.py" },
  planning: { folder: "44-planning", testFile: "test_planning.py" },
  visionLanguage: { folder: "45-vision-language", testFile: "test_vision_language.py" },
  forgetting: { folder: "46-forgetting", testFile: "test_forgetting.py" },
  splitServing: { folder: "47-split-serving", testFile: "test_split_serving.py" },
  agentTeams: { folder: "48-agent-teams", testFile: "test_agent_teams.py" },
  computerUse: { folder: "49-computer-use", testFile: "test_computer_use.py" },
  textModel: { folder: "50-text-model", testFile: "test_text_model.py" },
  imageModel: { folder: "51-image-model", testFile: "test_image_model.py" },
} satisfies Record<string, Exercise>;

export interface ExerciseFiles {
  readonly readme: string;
  readonly solution: string;
  readonly starter: string;
  readonly tests: string;
  /** The numbers the tests expect, and the notebook's charts. Not every exercise has them. */
  readonly expected: string;
  readonly extras: string;
}

/** All files of all exercises, each fetched only when it is asked for. */
const FILES = import.meta.glob<string>("../../../practice/*/{README.md,*.py,expected.json}", { query: "?raw", import: "default" });

const read = (path: string) => FILES[`../../../practice/${path}`]?.() ?? Promise.reject(new Error(`practice/${path} is missing`));

const readIfThere = (path: string) => FILES[`../../../practice/${path}`]?.() ?? Promise.resolve("");

const cache = new Map<string, ExerciseFiles>();

/** An exercise's files, or null until they are there. Fetched once `wanted` is true. */
export function useExerciseFiles({ folder, testFile }: Exercise, wanted: boolean): { files: ExerciseFiles | null; failed: boolean } {
  const [, show] = React.useReducer((n: number) => n + 1, 0);
  const [failed, setFailed] = React.useState(false);
  React.useEffect(() => {
    if (!wanted || cache.has(folder)) return;
    setFailed(false);
    Promise.all([read(`${folder}/README.md`), read(`${folder}/solution.py`), read(`${folder}/starter.py`), read(`${folder}/${testFile}`), readIfThere(`${folder}/expected.json`), readIfThere(`${folder}/notebook.py`)]).then(
      ([readme, solution, starter, tests, expected, extras]) => {
        cache.set(folder, { readme, solution, starter, tests, expected, extras });
        show();
      },
      () => setFailed(true),
    );
  }, [folder, testFile, wanted]);
  return { files: cache.get(folder) ?? null, failed };
}
