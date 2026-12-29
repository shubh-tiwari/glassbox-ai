# Checklist

Done means: logic in a pure module, unit-tested, drawn from that module, typecheck + tests + build green, Anatomy line check at 0.

## Machine 1 — KV cache drawer ✅
- [x] Monorepo: pnpm workspace, strict TS, Vitest, Vite + React + Tailwind
- [x] `shared-types`: ModelConfig, KvCacheConfig, Precision, QuantizationScheme
- [x] Model config validation (ranges, H % H_kv, hiddenSize warning) + 4 architecture presets
- [x] KV cache estimator with quantization metadata (27 core tests, hand-checked)
- [x] Machine model: range knob, card marks, prefill/decode/free cycle (15 tests)
- [x] Anatomy figure: 64-drawer cabinet, bench drawer, card stack, tabs per KV head, metadata band, follower, range knob
- [x] Controls, live formula, attention × precision table (cells load a config)
- [x] Verified: dark + light theme, 390 px, reduced motion, hover + keys, line ends 0, console clean
- [x] Direct manipulation: click a drawer = batch, click tabs = next attention type, drag the drawer = scrub and hold
- [x] Tooltips on every part with live numbers (text from the tested model)
- [x] Step transport: Empty, Prefill, +1 token, +1 mark, Play/Pause (play resumes from the shown fill)
- [x] Formula terms and figure parts highlight each other
- [x] Lesson: 8 steps on demand ("Learn how it works"), try-it buttons drive the real machine, text uses live numbers
- [ ] Phone: scale the figure ~115% inside the card (Anatomy `stretch.css` pattern)
- [ ] Anatomy geometry audit (`A.recorder`/`settle`) — not wired; figure has no pipes or explode, order is hand-set

## Architecture maps and interview practice ✅
- [x] Core formulas with hand-checked tests: transformer parameter count (matches Llama 2 7B/70B and Llama 3 8B exactly), softmax, top-k, top-p, latent sizes, DiT tokens, CFG, denoiser passes
- [x] Exact toy diffusion (mixture of Gaussians, rectified-flow path, Euler sampler, guidance) with tests
- [x] Text map: 12 stages, prefill / decode switch, 3 model shapes, live shapes on every box
- [x] Image map: 9 stages, 4 pipeline shapes, size / steps / guidance controls
- [x] Per stage: explanation, calculated facts, current practice, interview questions (concepts / systems / theory)
- [x] Numeric questions checked against the formulas; self-rating kept in the browser
- [x] Practice page: all 99 questions, filters, progress, links back to the map
- [x] Verified: labels fit at extreme settings for every preset, dark + light, 1100 and 1400 px, console clean
- [ ] Deploy to Vercel: blocked on `vercel login` (the CLI is logged out)
- [ ] Content has not been reviewed by a second person; published parameter counts for image models are quoted, not calculated
- [ ] Phone layout: dropped by request

## Step 1 of the topic plan ✅
- [x] Home page: one clickable flow of six topics (architecture, training, fine-tuning, inference, agents, system design); the chosen topic lights up and its pages open below
- [x] Page tabs: Visualize, Learn, Code, Practice (KV cache is the first complete page)
- [x] `practice/01-kv-cache`: README, starter with TODOs, tests, solution; solution passes 11/11, starter fails until filled in
- [x] `expected.json` shared by the Python tests and a test of inference-core, so the two cannot drift
- [x] Tested maths ready for the next visualizers: attention, bigram trainer, LoRA, GPU memory budget, agent token accounting, TF-IDF retrieval, eval statistics

## Step 2 ✅
- [x] Attention page: four hand-built heads, sharpness, causal mask on/off, weight grid, per-row working
- [x] Sampling page: temperature, top-k, top-p, seeded draws that are re-read when a setting changes
- [x] GPU memory page: memory bar with per-request caches, overflow state, capacity curve
- [x] `practice/02-attention`, `03-sampling`, `04-gpu-memory`, each checked against the site through `expected.json`
- [x] Shared page frame (`VisualizerPage`), lesson panel and tooltip, so a new page is mostly its figure
- [x] Text map stages link to their deeper pages

## Step 3 ✅
- [x] Agent loop page: context strip per turn, step/play, input split by price, caching, compaction, window overflow
- [x] Memory retrieval page: free-text search over twelve notes, matched words, score working, resulting prompt
- [x] Evals page: one run with Wilson intervals, 400 replays, tasks needed, pass^k
- [x] `practice/05-agent-loop`, `06-memory-retrieval`, `07-evals`, checked against the site through `expected.json`
- [x] Agent questions added to the Questions page

## Step 4 ✅
- [x] Next-token trainer page: live training, both losses, probability grid, predicted minus actual, generated text
- [x] LoRA page: low-rank copy of a change, adapter size and training memory on real model shapes
- [x] `practice/08-next-token-trainer`, `09-lora`, checked against the site through `expected.json`

## Step 5 ✅
- [x] Diffusion sampler page: velocity field, paths, Euler vs. Heun at equal cost, guidance
- [x] Diffusion training page: a 1D model trained live, shown whole as a map, with samples, loss and the best possible loss
- [x] `practice/10-diffusion-sampler`, `11-diffusion-training`, checked against the site through `expected.json`

## Step 6 ✅
- [x] Continuous batching page: static and continuous schedules on one clock, the queue, chunked prefill
- [x] SFT vs. DPO page: six answers, exact gradients, choice of examples and pairs, beta, labeller agreement
- [x] `practice/12-continuous-batching`, `13-sft-vs-dpo`, checked against the site through `expected.json`

## Step 7 ✅
7. System design. Every page is a live diagram under load, with faults, fixes and a design challenge
   - [x] Agent harness, with `practice/14-agent-harness` (a real, working harness; its tests stand alone)
   - [x] LLM serving stack, with `practice/15-serving-stack` (rate limiter, prefix cache, load balancer, sizing; its tests stand alone)
   - [x] RAG system, with `practice/16-rag-system` (chunking, BM25, fusion, reranking, prompt, recall; its tests stand alone)
   - [x] Eval pipeline, with `practice/17-eval-pipeline` (judge checks, paired comparison, gate, canary, monitor, failures to tasks; its tests stand alone)

## Step 8 ✅
- [x] Parameter budget page: a whole model drawn to scale, checked against five released models to the last weight, with `practice/18-parameter-budget`
- [x] MCP and A2A page: real messages from a small server and agent in the browser (MCP 2026-07-28, A2A 1.0), with `practice/19-agent-protocols`
- [x] Navigation: one header everywhere; the flow stays on top of every page as a slim strip; previous and next page; each lesson ends with a link to the next
- [x] Clicking a step opens its first page; on the Questions page the strip filters the questions instead

## Step 9: upcoming pages, one at a time
- [x] Load balancer page: four ways to pick a server, faults, health checks, retries and a design challenge, with `practice/20-load-balancer`
- [x] Backpropagation page: values forward, blame back, vanishing and exploding gradients, skips, live training and a design challenge, with `practice/21-backpropagation`
- [x] Position encoding (RoPE) page: turning clock hands, scores by distance, the base, and longer texts, with `practice/22-position-encoding`
- [x] Speculative decoding page: a race, one round up close, why the odds stay the same, and busy GPUs, with `practice/23-speculative-decoding`
- [x] Caching page: what to throw out, lifetimes, the stampede and a cold restart, with `practice/24-caching`
- [x] Mixture of experts page: a router trained live, collapse, limited room and two ways to balance, with `practice/25-mixture-of-experts`
- [x] QLoRA page: 4-bit weights, block scales, adapters trained live and memory for a real model, with `practice/26-qlora`
- [x] Prompt injection page: an attack followed up close, limits set by code against limits set by asking, with `practice/27-prompt-injection`
- [x] Message queues and retries page: bursts, crashes, hidden time, broken orders and paying twice, with `practice/28-message-queues`
- [x] Optimizers and schedules page: four optimizers race on four landscapes, every learning rate at once, warm-up and cosine decay, with `practice/29-optimizers`
- [x] Quantization page: a trained network rounded to fewer bits, which answers change, calibration and speed on a real model, with `practice/30-quantization`
- [x] Tool selection page: 200 tools, search before loading, clear descriptions and what a run costs, with `practice/31-tool-selection`
- [x] Database scaling page: index, copies, late reads, a dead leader, shard keys and adding a shard, with `practice/32-database-scaling`
- [x] Tokenizer trainer page: byte-pair encoding trained live on four texts, what each language costs, how words and numbers are cut, with `practice/33-tokenizer`
- [x] Reward models and RLHF page: a reward model trained on noisy comparisons, a policy trained toward it, overoptimization and how to hold it back, with `practice/34-rlhf`
- [x] Prefix caching page: stored blocks as a tree, where the date goes, block size, memory and routing between GPUs, with `practice/35-prefix-caching`
- [x] Rate limiting page: fixed window, sliding window and token bucket against a flood, one count for four gates, polite retries, with `practice/36-rate-limiting`
- [x] Long-context attention page: how far a fact travels through windows, spread and full layers, and what each costs, with `practice/37-long-context`
- [x] Scaling laws page: a budget split between size and data, a law fitted to small runs, and the cost of a whole life, with `practice/38-scaling-laws`
- [x] GRPO for reasoning page: groups of checked answers, what each teaches, and how a lazy checker gets cheated, with `practice/39-grpo`
- [x] Structured output page: a schema as a state machine that blocks tokens, what it cannot fix, and skipping certain text, with `practice/40-structured-output`
- [x] State space models page: a fixed-size memory that reads one token at a time, what it keeps and what it costs next to attention, with `practice/41-state-space`
- [x] Training on many GPUs page: splitting data, layers or matrices over GPUs, and the traffic each split causes, with `practice/42-many-gpus`
- [x] Distillation page: a small model that learns from a large one's answers or from its probabilities, with `practice/43-distillation`
- [x] Planning and reflection page: errands in a town with closed roads, when to plan again, who checks the work and what to note down, with `practice/44-planning`
- [x] Vision-language models page: a picture cut into patches that become tokens, and which details survive, with `practice/45-vision-language`
- [x] Forgetting page: old tasks get worse while a new one is learned, and ways to protect them, with `practice/46-forgetting`
- [x] Splitting prefill and decode page: reading and writing on the same or on separate GPUs, with `practice/47-split-serving`
- [x] Multi-agent teams page: one agent or a lead with workers, briefs, reports and the price of talking, with `practice/48-agent-teams`
- [x] Computer use page: an agent that sees a picture of a form and clicks, with close-ups, checks and waiting, with `practice/49-computer-use`
- [x] Text model map and Image model map: the same four tabs as every other page, with `practice/50-text-model` and `practice/51-image-model`

## Machine 2 — GPU serving bench
## Machine 3 — Token engine
## Machine 4 — Attention machine
