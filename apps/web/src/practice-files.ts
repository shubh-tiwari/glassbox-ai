/** The practice exercises' own files, shown on the Code and Practice tabs exactly as they are on disk. */
import attentionReadme from "../../../practice/02-attention/README.md?raw";
import attentionSolution from "../../../practice/02-attention/solution.py?raw";
import attentionStarter from "../../../practice/02-attention/starter.py?raw";
import attentionTests from "../../../practice/02-attention/test_attention.py?raw";
import samplingReadme from "../../../practice/03-sampling/README.md?raw";
import samplingSolution from "../../../practice/03-sampling/solution.py?raw";
import samplingStarter from "../../../practice/03-sampling/starter.py?raw";
import samplingTests from "../../../practice/03-sampling/test_sampling.py?raw";
import memoryReadme from "../../../practice/04-gpu-memory/README.md?raw";
import memorySolution from "../../../practice/04-gpu-memory/solution.py?raw";
import memoryStarter from "../../../practice/04-gpu-memory/starter.py?raw";
import memoryTests from "../../../practice/04-gpu-memory/test_gpu_memory.py?raw";

export interface Exercise {
  readonly folder: string;
  readonly testFile: string;
  readonly readme: string;
  readonly solution: string;
  readonly starter: string;
  readonly tests: string;
}

export const EXERCISES = {
  attention: { folder: "02-attention", testFile: "test_attention.py", readme: attentionReadme, solution: attentionSolution, starter: attentionStarter, tests: attentionTests },
  sampling: { folder: "03-sampling", testFile: "test_sampling.py", readme: samplingReadme, solution: samplingSolution, starter: samplingStarter, tests: samplingTests },
  gpuMemory: { folder: "04-gpu-memory", testFile: "test_gpu_memory.py", readme: memoryReadme, solution: memorySolution, starter: memoryStarter, tests: memoryTests },
} satisfies Record<string, Exercise>;
