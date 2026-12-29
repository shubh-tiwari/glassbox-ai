# Glassbox

**See how generative models and agents work. Then build the pieces yourself.**

An interactive, open-source study tool. Each page is something you operate. Every page also has a short lesson, the code behind them, and a Python notebook that runs in your browser.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/flow-dark.svg">
  <img alt="The six topics in order: model architecture, training, fine-tuning, inference, AI agents and system design, with the pages in each." src="docs/flow-light.svg" width="100%">
</picture>

**[Try it live: ai-glassbox.vercel.app](https://ai-glassbox.vercel.app)**

**Practice in the browser.** Write the code, press Run, and see what it does. There is nothing to install.

<p align="center">
  <a href="https://ai-glassbox.vercel.app/#/image/practice">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/notebook-dark.png">
      <img alt="A notebook cell with a six-line denoiser, and what it draws: a ring hidden in less and less noise, and the denoiser's guess, which is sure from half noise on." src="docs/notebook-light.png" width="520">
    </picture>
  </a>
  <br>
  <sub>Finding a ring in the noise, from <a href="https://ai-glassbox.vercel.app/#/image/practice">A whole image generator</a></sub>
</p>

## Topics

| | Topic | Pages |
|---|---|---|
| 1 | Model architecture | **Text model map**, **Image model map**, **Attention**, **Position encoding (RoPE)**, **Parameter budget**, **Mixture of experts**, **Long-context attention**, **State space models**, **Vision-language models** |
| 2 | Training | **Tokenizer trainer**, **Next-token trainer**, **Backpropagation**, **Optimizers and schedules**, **Diffusion training**, **Scaling laws**, **Training on many GPUs** |
| 3 | Fine-tuning | **LoRA**, **QLoRA**, **SFT vs. DPO**, **Reward models and RLHF**, **GRPO for reasoning**, **Distillation**, **Forgetting** |
| 4 | Inference | **KV cache**, **Prefix caching**, **Sampling**, **Structured output**, **Speculative decoding**, **GPU memory budget**, **Quantization**, **Diffusion sampler**, **Continuous batching**, **Splitting prefill and decode** |
| 5 | AI agents | **Agent loop and context**, **Planning and reflection**, **Memory retrieval**, **Tool selection**, **Computer use**, **Evals**, **MCP and A2A**, **Multi-agent teams**, **Prompt injection** |
| 6 | System design | **Agent harness**, **LLM serving stack**, **RAG system**, **Eval pipeline**, **Load balancer**, **Caching**, **Message queues and retries**, **Database scaling**, **Rate limiting** |

Every page has four tabs: Visualize, Learn, Code and Practice. On the two maps, each box also opens a stage of its own.

## Practice exercises

Every exercise opens as a notebook on its page, with charts drawn by your own code and tests that check it. Your work is saved in your browser.

Prefer your own editor? `practice/` holds the same exercises as files: a task, a starter with TODOs, tests, and a reference solution. See [practice/README.md](practice/README.md). The Python tests and the site's formulas are checked against the same `expected.json`, so both give the same numbers.

## Run it

```sh
pnpm install
pnpm dev          # http://localhost:5173
pnpm test         # unit tests (core formulas + machine models)
pnpm typecheck
pnpm build
pnpm readme-flow  # redraw the topic flow after changing the topics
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
