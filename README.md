# Glassbox

**See how generative models and agents work. Then build the pieces yourself.**

An interactive, open-source study tool. Each page is something you operate. A page can also carry a short lesson, the code behind it, and an exercise to run on your own machine.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/flow-dark.svg">
  <img alt="The six topics in order: model architecture, training, fine-tuning, inference, AI agents and system design, with the pages in each." src="docs/flow-light.svg" width="100%">
</picture>

**[Try it live: ai-glassbox.vercel.app](https://ai-glassbox.vercel.app)**

## Topics

| | Topic | Pages |
|---|---|---|
| 1 | Model architecture | Text model map, image model map, **Attention**, **Position encoding (RoPE)**, **Parameter budget**, **Mixture of experts** |
| 2 | Training | **Next-token trainer**, **Backpropagation**, **Optimizers and schedules**, **Diffusion training** |
| 3 | Fine-tuning | **LoRA**, **QLoRA**, **SFT vs. DPO** |
| 4 | Inference | **KV cache**, **Sampling**, **Speculative decoding**, **GPU memory budget**, **Quantization**, **Diffusion sampler**, **Continuous batching** |
| 5 | AI agents | **Agent loop and context**, **Memory retrieval**, **Tool selection**, **Evals**, **MCP and A2A**, **Prompt injection** |
| 6 | System design | **Agent harness**, **LLM serving stack**, **RAG system**, **Eval pipeline**, **Load balancer**, **Caching**, **Message queues and retries**, **Database scaling** |

Pages in bold have four tabs: Visualize, Learn, Code and Practice. The two maps open stage by stage.

### Upcoming

| Topic | Pages |
|---|---|
| Model architecture | Long-context attention, State space models, Vision-language models |
| Training | Tokenizer trainer, Training on many GPUs, Scaling laws |
| Fine-tuning | Reward models and RLHF, GRPO for reasoning, Distillation, Forgetting |
| Inference | Prefix caching, Structured output, Splitting prefill and decode |
| AI agents | Planning and reflection, Multi-agent teams, Computer use |
| System design (backend systems) | Rate limiting |

## Practice exercises

`practice/` holds one Python exercise per visualizer: a task, a starter with TODOs, tests, and a reference solution. See [practice/README.md](practice/README.md). The Python tests and the site's formulas are checked against the same `expected.json`, so both give the same numbers.

## Run it

```sh
pnpm install
pnpm dev          # http://localhost:5173
pnpm test         # unit tests (core formulas + machine models)
pnpm typecheck
pnpm build
pnpm readme-flow  # redraw the picture above after changing the topics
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

## Author

Built by [Shubham Tiwari](https://github.com/shubh-tiwari).

## License

MIT
