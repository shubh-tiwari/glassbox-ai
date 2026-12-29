# Practice

One small exercise per visualizer. Each folder has the same four files:

| File | What it is |
|---|---|
| `README.md` | The task and how to run it |
| `starter.py` | Working scaffold with `TODO`s to fill in |
| `test_*.py` | Tells you whether you got it right |
| `solution.py` | A reference answer: look after you have tried |

On the site, the Practice tab turns these files into a notebook that runs in the browser. An optional
`notebook.py` adds charts to it.

Everything runs on a laptop CPU. No GPU and no API key are needed.

## Setup (once)

```sh
cd practice
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run an exercise

```sh
cd 01-kv-cache
pytest                          # checks your starter.py
PRACTICE_IMPL=solution pytest   # checks the reference answer
```

## Same numbers as the site

Each exercise has an `expected.json`. The Python tests read it, and so does a test of the site's own
formulas, so a number you compute here is the number the visualizer shows.

## Exercises

| # | Exercise | Visualizer |
|---|---|---|
| 01 | [KV cache](01-kv-cache/) | KV cache machine |
| 02 | [Attention](02-attention/) | Attention |
| 03 | [Sampling](03-sampling/) | Sampling |
| 04 | [GPU memory budget](04-gpu-memory/) | GPU memory budget |
| 05 | [Agent loop](05-agent-loop/) | Agent loop and context |
| 06 | [Memory retrieval](06-memory-retrieval/) | Memory retrieval |
| 07 | [Evals](07-evals/) | Evals |
| 08 | [Next-token trainer](08-next-token-trainer/) | Next-token trainer |
| 09 | [LoRA](09-lora/) | LoRA |
| 10 | [Diffusion sampler](10-diffusion-sampler/) | Diffusion sampler |
| 11 | [Diffusion training](11-diffusion-training/) | Diffusion training |
| 12 | [Continuous batching](12-continuous-batching/) | Continuous batching |
| 13 | [SFT vs. DPO](13-sft-vs-dpo/) | SFT vs. DPO |
| 14 | [Agent harness](14-agent-harness/) | Agent harness |
| 15 | [LLM serving stack](15-serving-stack/) | LLM serving stack |
| 16 | [RAG system](16-rag-system/) | RAG system |
| 17 | [Eval pipeline](17-eval-pipeline/) | Eval pipeline |
| 18 | [Parameter budget](18-parameter-budget/) | Parameter budget |
| 19 | [MCP and A2A](19-agent-protocols/) | MCP and A2A |
| 20 | [Load balancer](20-load-balancer/) | Load balancer |
| 21 | [Backpropagation](21-backpropagation/) | Backpropagation |
| 22 | [Position encoding (RoPE)](22-position-encoding/) | Position encoding (RoPE) |
| 23 | [Speculative decoding](23-speculative-decoding/) | Speculative decoding |
| 24 | [Caching](24-caching/) | Caching |
| 25 | [Mixture of experts](25-mixture-of-experts/) | Mixture of experts |
| 26 | [QLoRA](26-qlora/) | QLoRA |
| 27 | [Prompt injection](27-prompt-injection/) | Prompt injection |
| 28 | [Message queues and retries](28-message-queues/) | Message queues and retries |
| 29 | [Optimizers and schedules](29-optimizers/) | Optimizers and schedules |
| 30 | [Quantization](30-quantization/) | Quantization |
| 31 | [Tool selection](31-tool-selection/) | Tool selection |
| 32 | [Database scaling](32-database-scaling/) | Database scaling |
| 33 | [Tokenizer trainer](33-tokenizer/) | Tokenizer trainer |
| 34 | [Reward models and RLHF](34-rlhf/) | Reward models and RLHF |
| 35 | [Prefix caching](35-prefix-caching/) | Prefix caching |
| 36 | [Rate limiting](36-rate-limiting/) | Rate limiting |
| 37 | [Long-context attention](37-long-context/) | Long-context attention |
| 38 | [Scaling laws](38-scaling-laws/) | Scaling laws |
| 39 | [GRPO for reasoning](39-grpo/) | GRPO for reasoning |
| 40 | [Structured output](40-structured-output/) | Structured output |
| 41 | [State space models](41-state-space/) | State space models |
| 42 | [Training on many GPUs](42-many-gpus/) | Training on many GPUs |
| 43 | [Distillation](43-distillation/) | Distillation |
| 44 | [Planning and reflection](44-planning/) | Planning and reflection |
| 45 | [Vision-language models](45-vision-language/) | Vision-language models |
| 46 | [Forgetting](46-forgetting/) | Forgetting |
| 47 | [Splitting prefill and decode](47-split-serving/) | Splitting prefill and decode |
| 48 | [Multi-agent teams](48-agent-teams/) | Multi-agent teams |
| 49 | [Computer use](49-computer-use/) | Computer use |
| 50 | [A whole language model](50-text-model/) | Text model map |
| 51 | [A whole image generator](51-image-model/) | Image model map |
