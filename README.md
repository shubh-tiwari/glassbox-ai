# Glassbox

**See how generative models and agents work. Then build the pieces yourself.**

An interactive, open-source study tool. Each page is something you operate. A page can also carry a short lesson, the code behind it, and an exercise to run on your own machine.

## Topics

| Topic | Built | Next |
|---|---|---|
| Model architecture | Text model map, image model map, **Attention**, **Parameter budget** | |
| Training | **Next-token trainer**, **Diffusion training** | |
| Fine-tuning | **LoRA**, **SFT vs. DPO** | |
| Inference | **KV cache**, **Sampling**, **GPU memory budget**, **Diffusion sampler**, **Continuous batching** | |
| AI agents | **Agent loop and context**, **Memory retrieval**, **Evals**, **MCP and A2A** | |
| System design | **Agent harness**, **LLM serving stack**, **RAG system**, **Eval pipeline** | |

Pages in bold have four tabs: Visualize, Learn, Code and Practice. The maths for most of the "next" visualizers is already written and tested in `packages/inference-core`; their pages are not built yet.

## Practice exercises

`practice/` holds one Python exercise per visualizer: a task, a starter with TODOs, tests, and a reference solution. See [practice/README.md](practice/README.md). The Python tests and the site's formulas are checked against the same `expected.json`, so both give the same numbers.

## Run it

```sh
pnpm install
pnpm dev          # http://localhost:5173
pnpm test         # unit tests (core formulas + machine models)
pnpm typecheck
pnpm build
```

## Layout

```
packages/shared-types     framework-free types
packages/inference-core   formulas: KV cache, parameter counts, softmax / top-k / top-p,
                          latent sizes, guidance, exact toy diffusion  (tested)
apps/web                  React + Vite UI
  src/machines/kit        vendored Anatomy drawing kit (MIT, unmodified)
  src/machines/kv-cache   model.ts (pure, tested) → view/geometry/frame → KvCacheMachine.tsx
  src/study               the two maps: stage content, questions, diagram, mini-visuals
practice/                 Python exercises, one folder per visualizer
docs/                     formulas, assumptions, checklist
```

Simulation and drawing are separate: a machine's `model.ts` turns core estimates into what to draw; time only decides *how many tokens are filed now*, never a byte count.

## License

MIT
