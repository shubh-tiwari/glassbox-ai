import type { ModelConfig, Precision } from "@glassbox/shared-types";
import { GiB, MODEL_PRESETS, MiB, attentionKind, estimateKvCache, formatBytes, softmax, transformerParams, weightBytes } from "@glassbox/inference-core";
import { MaskMini, ParamsMini, SamplingMini } from "./minis";
import type { JourneyLeg, MapLayout, Stage, Track } from "./types";

/** Presets whose block matches the parameter formula exactly (Llama-style). */
export const TEXT_PRESETS = ["llama3-8b", "llama2-7b", "llama2-70b"] as const;
export type TextPresetId = (typeof TEXT_PRESETS)[number];

export interface TextCtx {
  readonly preset: TextPresetId;
  readonly model: ModelConfig;
  /** Tokens in the prompt. */
  readonly prompt: number;
  /** Tokens generated before this decode step. */
  readonly generated: number;
  readonly phase: "prefill" | "decode";
  readonly precision: Precision;
  readonly batch: number;
}

export const defaultTextCtx = (preset: TextPresetId = "llama3-8b"): TextCtx => ({
  preset,
  model: MODEL_PRESETS[preset],
  prompt: 512,
  generated: 100,
  phase: "prefill",
  precision: "FP16",
  batch: 8,
});

const n = (x: number) => x.toLocaleString("en-US");
const millions = (x: number) => `${(x / 1e6).toLocaleString("en-US", { maximumFractionDigits: 1 })} M`;
/** Tokens going through the model in this pass. */
const passTokens = (c: TextCtx) => (c.phase === "prefill" ? c.prompt : 1);
/** Positions the newest token can attend to, itself included. */
const visible = (c: TextCtx) => (c.phase === "prefill" ? c.prompt : c.prompt + c.generated + 1);
const kvOf = (c: TextCtx, tokens = visible(c)) =>
  estimateKvCache({ numLayers: c.model.numLayers, numKvHeads: c.model.numKvHeads, headDim: c.model.headDim, batchSize: c.batch, contextLength: tokens, precision: c.precision });
const paramsOf = (c: TextCtx) => transformerParams(c.model);
const shortName = (c: TextCtx) => c.model.name.split(" shape")[0]!;

const stages: Stage<TextCtx>[] = [
  {
    id: "tokenize",
    name: "Tokenizer",
    role: "Splits text into subword pieces and maps each piece to an integer id. The model never sees characters.",
    shape: (c) => (c.phase === "prefill" ? `text → ${n(c.prompt)} ids` : "1 sampled id"),
    how: (c) => [
      `Byte-pair encoding (BPE) starts from single bytes and repeatedly merges the most frequent adjacent pair into a new token, until the vocabulary reaches its target size. This model's vocabulary has ${n(c.model.vocabSize)} entries.`,
      "Common words end up as one token and rare words as several. For English, a useful rule of thumb is about four characters, or three quarters of a word, per token.",
      "Tokenizing is deterministic and runs on the CPU. Chat models also insert special tokens that mark who is speaking and where a turn ends; the exact template matters, because the model was trained on it.",
    ],
    facts: (c) => [
      { label: "Vocabulary", value: `${n(c.model.vocabSize)} tokens` },
      { label: "Prompt", value: `${n(c.prompt)} tokens ≈ ${n(Math.round(c.prompt * 0.75))} English words (rule of thumb)` },
      { label: "This pass", value: c.phase === "prefill" ? "the whole prompt, tokenized once" : "nothing to tokenize: the input is the id sampled in the previous step" },
    ],
    now: "Llama 2 used a 32,000-piece SentencePiece vocabulary; Llama 3 moved to a 128,256-entry BPE vocabulary, which encodes the same text in fewer tokens. Multimodal models put image and audio into the same sequence, as extra tokens or as patch embeddings.",
    questions: [
      {
        id: "t-tok-1",
        kind: "concepts",
        q: "Why do LLMs use subword tokens rather than whole words or single characters?",
        a: "Words give an unbounded vocabulary and fail on anything unseen. Characters never fail, but sequences become several times longer, and attention cost grows with the square of length. Subwords are the middle: a fixed vocabulary that can encode any string, with common words kept short.",
        follow: ["What does a larger vocabulary cost? (Bigger embedding and output matrices, and rare tokens that are seen too seldom to train well.)", "Why do models miscount letters in a word? (They see token ids; the letters inside a token are never given explicitly.)"],
      },
      {
        id: "t-tok-2",
        kind: "theory",
        q: "Walk through how a BPE vocabulary is trained.",
        a: "Start with the 256 byte values as the vocabulary. Count every adjacent pair of tokens in the corpus, merge the most frequent pair into a new token, and repeat until the vocabulary reaches the target size. To encode new text, apply the learned merges in the order they were learned.",
        follow: ["How do WordPiece and Unigram differ? (WordPiece picks merges by likelihood gain; Unigram starts with a large vocabulary and prunes it.)"],
      },
      {
        id: "t-tok-3",
        kind: "systems",
        q: "Why does the tokenizer matter for cost and latency?",
        a: "Everything downstream is counted in tokens: prefill compute, KV-cache memory, the context limit and the bill. The same text can differ by tens of percent in token count between tokenizers, and code or non-English text usually tokenizes less efficiently. Tokenizing itself is cheap CPU work, but at high request rates it is kept off the thread that drives the GPU.",
      },
      {
        id: "t-tok-4",
        kind: "concepts",
        q: "What is a chat template and what goes wrong if you get it wrong?",
        a: "It is the exact layout of special tokens and role markers that wraps system, user and assistant messages. The model was fine-tuned on one layout. A different layout still produces text, but quality drops quietly: the model may not stop, may ignore the system message, or may answer as the user.",
      },
    ],
  },
  {
    id: "embed",
    name: "Embedding",
    role: "Looks up one learned vector for each token id. This is where integers become the numbers the network works on.",
    shape: (c) => `[${n(passTokens(c))}, ${n(c.model.hiddenSize)}]`,
    how: (c) => [
      `The embedding table has one row per vocabulary entry and d = ${n(c.model.hiddenSize)} columns. Looking up a token is indexing a row; no multiplication happens.`,
      `The result has shape [tokens, d] = [${n(passTokens(c))}, ${n(c.model.hiddenSize)}]. This is the start of the residual stream, and that shape is kept through every layer.`,
      "In current decoder models nothing about position is added here. Position is injected later, inside attention.",
    ],
    facts: (c) => {
      const p = paramsOf(c);
      return [
        { label: "Table", value: `${n(c.model.vocabSize)} × ${n(c.model.hiddenSize)} = ${millions(p.embedding)} parameters` },
        { label: "Share of the model", value: `${((p.embedding / p.total) * 100).toFixed(1)}%` },
        { label: `Size at ${c.precision}`, value: formatBytes(weightBytes(p.embedding, c.precision)) },
      ];
    },
    now: "GPT-2 tied the input embedding and the output matrix (one table used twice). Llama-family models keep them separate. Vision-language models feed image patches through a vision encoder and a small projector, and place the results in the sequence as if they were token embeddings.",
    compute: [
      {
        id: "t-emb-c1",
        kind: "systems",
        q: (c) => `A model has a vocabulary of ${n(c.model.vocabSize)} and hidden size d = ${n(c.model.hiddenSize)}. How many parameters are in its embedding table, in millions?`,
        answer: (c) => (c.model.vocabSize * c.model.hiddenSize) / 1e6,
        unit: "million",
        working: (c) => `V × d = ${n(c.model.vocabSize)} × ${n(c.model.hiddenSize)} = ${n(c.model.vocabSize * c.model.hiddenSize)}`,
      },
    ],
    questions: [
      {
        id: "t-emb-1",
        kind: "concepts",
        q: "What is an embedding, and why is it a lookup rather than a layer?",
        a: "It is a learned vector per token. Mathematically it is a one-hot vector times a V × d matrix, but multiplying by a one-hot vector just selects one row, so it is implemented as indexing. Training moves tokens used in similar contexts toward similar vectors.",
      },
      {
        id: "t-emb-2",
        kind: "theory",
        q: "What is weight tying, and what is the argument for it?",
        a: "Use the same V × d matrix for the input embedding and, transposed, for the output projection. It removes V × d parameters and forces one notion of token similarity for reading and writing. It helps most in small models; large models often untie because the two jobs are not identical and the saving is a small share.",
      },
      {
        id: "t-emb-3",
        kind: "concepts",
        q: "How does a multimodal LLM take an image as input?",
        a: "A vision encoder, usually a ViT, turns image patches into vectors. A projector maps them to the LLM's hidden size, and they are inserted into the sequence in place of token embeddings. The transformer blocks are unchanged; an image simply costs a few hundred to a few thousand positions of context.",
        follow: ["What does that do to prefill cost and KV memory? (They grow exactly as if the image were that many text tokens.)"],
      },
    ],
  },
  {
    id: "rope",
    name: "Positions (RoPE)",
    role: "Tells attention where each token sits. Without it, attention cannot tell “dog bites man” from “man bites dog”.",
    shape: () => "rotates q and k",
    how: (c) => [
      "Self-attention on its own is order-blind: shuffle the input tokens and the outputs are the same vectors, shuffled the same way. Something has to mark position.",
      `Rotary position embedding (RoPE) takes each query and key, splits its ${c.model.headDim} dimensions into ${c.model.headDim / 2} pairs, and rotates each pair by an angle proportional to the token's position, with a different speed per pair.`,
      "The dot product of a rotated query and a rotated key then depends only on how far apart the two tokens are, not on where they are in absolute terms. RoPE has no parameters, and it is applied in every layer to q and k, not to v.",
    ],
    facts: (c) => [
      { label: "Parameters", value: "0" },
      { label: "Applied to", value: `queries and keys, ${c.model.headDim / 2} rotation frequencies per head, every layer` },
      { label: "Trained context", value: `${n(c.model.maxContextLength)} positions` },
    ],
    now: "The original Transformer added fixed sinusoids to the embeddings, and GPT-2 and BERT learned one vector per absolute position. Most current LLMs use RoPE. Running a model beyond its trained context usually means rescaling the RoPE frequencies and fine-tuning.",
    questions: [
      {
        id: "t-pos-1",
        kind: "concepts",
        q: "Why does a transformer need positional information at all?",
        a: "Attention is a weighted sum over a set: the result does not change with the order of the inputs. An RNN gets order from processing step by step; a transformer sees everything at once, so position must be supplied, either added to the input or built into the attention scores.",
      },
      {
        id: "t-pos-2",
        kind: "theory",
        q: "How does RoPE make attention depend on relative position?",
        a: "Treat each pair of dimensions as a complex number. Multiply the query at position m by e^(i·m·θ) and the key at position n by e^(i·n·θ). Their inner product contains e^(i·(m−n)·θ), so only the offset m − n survives. Each pair uses a different θ, from fast to slow, like the hands of a clock.",
        follow: ["What are the frequencies? (θ_j = 10000^(−2j/D), the same geometric series as the sinusoidal encoding.)"],
      },
      {
        id: "t-pos-3",
        kind: "concepts",
        q: "Why did the field move from learned absolute positions to relative schemes?",
        a: "A learned absolute table has a hard maximum length, and a pattern learned at position 10 is not automatically known at position 1,000. Relative schemes express “three tokens back” the same way everywhere, which generalizes better and holds up at long context.",
      },
      {
        id: "t-pos-4",
        kind: "systems",
        q: "Does positional encoding interact with the KV cache?",
        a: "Yes. Keys are usually cached after rotation, so a cached key is tied to the position it was computed at. A shared prefix always sits at the same positions, which is why prefix caching works, and why a cached span cannot simply be moved to a different offset.",
      },
    ],
  },
  {
    id: "norm",
    name: "RMSNorm",
    role: "Rescales each token's vector before it enters attention or the MLP, so values stay in a stable range through many layers.",
    shape: (c) => `d = ${n(c.model.hiddenSize)}`,
    how: (c) => [
      `RMSNorm divides the vector by its root-mean-square and multiplies by a learned gain per dimension: ${n(c.model.hiddenSize)} parameters, nothing else.`,
      "It is placed before each sub-layer (“pre-norm”), inside the branch. The main path is never normalized, so gradients can flow straight back through the additions. That is what lets very deep stacks train.",
      "One more norm is applied after the last block, before the output layer.",
    ],
    facts: (c) => [
      { label: "Per block", value: `2 norms × ${n(c.model.hiddenSize)} = ${n(2 * c.model.hiddenSize)} parameters` },
      { label: "Whole model", value: `${n((2 * c.model.numLayers + 1) * c.model.hiddenSize)} parameters (${c.model.numLayers} blocks plus the final norm)` },
    ],
    now: "The original Transformer normalized after each sub-layer (post-norm) with LayerNorm. GPT-2 onward moved the norm in front. Llama-style models replaced LayerNorm with RMSNorm, which skips the mean subtraction and the bias and works as well.",
    questions: [
      {
        id: "t-norm-1",
        kind: "concepts",
        q: "What is the difference between pre-norm and post-norm, and why did pre-norm win?",
        a: "Post-norm computes norm(x + f(x)): the norm sits on the main path. Pre-norm computes x + f(norm(x)): the main path is a clean sum. With pre-norm the gradient reaches early layers through the identity path undisturbed, so deep models train stably without a careful warm-up.",
      },
      {
        id: "t-norm-2",
        kind: "theory",
        q: "Why LayerNorm or RMSNorm in transformers, and not BatchNorm?",
        a: "BatchNorm's statistics depend on the other examples in the batch and on padding, and at generation time the batch may be a single sequence. LayerNorm and RMSNorm normalize each token's vector on its own, so the result is the same whatever else is in the batch. RMSNorm drops mean-centering: it only rescales.",
      },
      {
        id: "t-norm-3",
        kind: "systems",
        q: "Does normalization matter for inference cost?",
        a: "Barely. It is a few thousand parameters per layer and one cheap pass over the vector. It matters more for quantization: the norm keeps activations in a predictable range, which is what makes low-bit activations workable.",
      },
    ],
  },
  {
    id: "attention",
    name: "Self-attention",
    role: "Lets each token pull in information from earlier tokens. It is the only place where tokens interact.",
    shape: (c) => `[${c.model.numHeads}, ${n(passTokens(c))}, ${n(visible(c))}]`,
    how: (c) => [
      "Each token's vector is projected into a query, a key and a value. The score between two tokens is q·k ÷ √D. A causal mask sets the score to −∞ wherever a token would look ahead, softmax turns each row into weights, and the output is the weighted sum of values, projected back to size d.",
      `${c.model.numHeads} heads do this in parallel, each in its own ${c.model.headDim}-dimensional subspace. ${c.model.numKvHeads === c.model.numHeads ? "Every query head has its own key/value head (MHA)." : `The ${c.model.numHeads} query heads share ${c.model.numKvHeads} key/value heads (${attentionKind(c.model.numHeads, c.model.numKvHeads)}).`}`,
      c.phase === "prefill"
        ? `Prefill scores every token against every earlier token in one pass: ${n(c.prompt)} × ${n(c.prompt)} per head.`
        : `A decode step computes a single row: the new token's query against ${n(visible(c))} keys, ${n(visible(c) - 1)} of them read from the cache.`,
    ],
    facts: (c) => {
      const p = paramsOf(c);
      const d = c.model.hiddenSize;
      return [
        { label: "W_Q, W_O", value: `${n(d)} × ${n(c.model.numHeads * c.model.headDim)} each` },
        { label: "W_K, W_V", value: `${n(d)} × ${n(c.model.numKvHeads * c.model.headDim)} each` },
        { label: "Per block", value: `${millions(p.attention.total)} parameters` },
        { label: "Scores this pass", value: `${c.model.numHeads} × ${n(passTokens(c))} × ${n(visible(c))} = ${n(c.model.numHeads * passTokens(c) * visible(c))} per layer` },
      ];
    },
    now: "Grouped-query attention is the default in recent models. Engines compute attention with FlashAttention-style kernels, which give the exact result without ever storing the full score matrix in GPU memory.",
    mini: (c) => <MaskMini phase={c.phase} />,
    compute: [
      {
        id: "t-att-c1",
        kind: "systems",
        q: (c) => `During prefill of a ${n(c.prompt)}-token prompt, a layer with ${c.model.numHeads} heads scores every token against every position. How many scores is that for one layer, in millions? (Count the full square, before masking.)`,
        answer: (c) => (c.model.numHeads * c.prompt * c.prompt) / 1e6,
        unit: "million",
        working: (c) => `H × S × S = ${c.model.numHeads} × ${n(c.prompt)} × ${n(c.prompt)} = ${n(c.model.numHeads * c.prompt * c.prompt)}`,
      },
    ],
    link: { href: "#/attention", label: "Open the attention visualizer" },
    questions: [
      {
        id: "t-att-1",
        kind: "concepts",
        q: "Explain self-attention in thirty seconds.",
        a: "Every token asks a question (its query) and advertises what it holds (its key). The match between one token's query and another's key decides how much of that other token's value gets mixed in. Each token ends up with a context-dependent blend of the earlier tokens. Several heads do this in parallel so different relationships can be tracked at once.",
      },
      {
        id: "t-att-2",
        kind: "theory",
        q: "Why are the scores divided by √D?",
        a: "The dot product of two D-dimensional vectors with unit-variance entries has variance D. Without scaling, scores grow with D, softmax saturates on one entry and its gradient vanishes. Dividing by √D keeps the variance near 1 whatever the head size.",
      },
      {
        id: "t-att-3",
        kind: "concepts",
        q: "What does the causal mask do, and what does it make possible?",
        a: "It stops a token attending to later tokens. Two things follow. In training, one pass gives a next-token prediction at every position without leaking the answer. In inference, an earlier token's keys and values never depend on what comes later, so they can be computed once and cached.",
      },
      {
        id: "t-att-4",
        kind: "systems",
        q: "What is the cost of attention in prefill, and per decode step?",
        a: "Prefill over S tokens computes S × S scores per head: quadratic in S. A decode step with a KV cache computes one row: linear in the current length. Without a cache every step would redo the full square, which makes generating n tokens cubic overall.",
        follow: ["Where does the memory go? (The score matrix is S × S per head if stored; FlashAttention avoids storing it.)"],
      },
      {
        id: "t-att-5",
        kind: "theory",
        q: "Compare MHA, GQA and MQA. What is shared, and what is the trade?",
        a: "MHA has a key/value head per query head. MQA shares one key/value head across all query heads. GQA is in between: groups of query heads share one. Sharing shrinks the K and V projections and, more importantly, the KV cache by the same factor. MQA costs some quality; GQA with around 8 KV heads is close to MHA.",
      },
      {
        id: "t-att-6",
        kind: "systems",
        q: "What is FlashAttention? Is it an approximation?",
        a: "It is exact. It computes attention block by block, sized to fit the GPU's fast on-chip memory, and fuses the steps so the S × S matrix is never written to main GPU memory. Memory use becomes linear in S and it is faster, because attention was limited by memory traffic rather than arithmetic.",
      },
    ],
  },
  {
    id: "kv",
    name: "KV cache",
    role: "Keeps every token's keys and values, per layer, so a decode step computes only the new token.",
    shape: (c) => `${formatBytes(kvOf(c).bytesPerRequest, 1)} / request`,
    how: (c) => {
      const e = kvOf(c);
      return [
        `Per token, every layer stores one key and one value vector per KV head: 2 × ${c.model.numLayers} layers × ${c.model.numKvHeads} heads × ${c.model.headDim} numbers. At ${c.precision} that is ${formatBytes(e.bytesPerToken)} per token.`,
        "It grows by that amount with every token, prompt and output alike, and it is freed when the request ends.",
        "The weights are shared by every request; the cache is not. Each request in the batch has its own, which is why the cache, not the model, usually decides how many requests fit on a GPU.",
      ];
    },
    facts: (c) => {
      const e = kvOf(c);
      return [
        { label: "Per token", value: formatBytes(e.bytesPerToken) },
        { label: "This request", value: `${n(visible(c))} tokens → ${formatBytes(e.bytesPerRequest)}` },
        { label: `Batch of ${c.batch}`, value: formatBytes(e.totalBytes) },
        { label: "At full context", value: `${n(c.model.maxContextLength)} tokens → ${formatBytes(kvOf(c, c.model.maxContextLength).bytesPerRequest)} per request` },
      ];
    },
    now: "Engines allocate the cache in fixed-size blocks as tokens arrive (PagedAttention in vLLM) rather than reserving the full context. Identical prefixes are shared across requests, and API providers expose this as prompt caching at a lower price. The KV cache machine in this lab shows the arithmetic in detail.",
    link: { href: "#/kv-cache", label: "Open the KV cache visualizer" },
    compute: [
      {
        id: "t-kv-c1",
        kind: "systems",
        q: (c) => `A model has ${c.model.numLayers} layers, ${c.model.numKvHeads} KV heads and head dimension ${c.model.headDim}. Its KV cache is stored at FP16 (2 bytes per number). How large is the cache for one request holding ${n(c.model.maxContextLength)} tokens, in MiB?`,
        answer: (c) => estimateKvCache({ numLayers: c.model.numLayers, numKvHeads: c.model.numKvHeads, headDim: c.model.headDim, batchSize: 1, contextLength: c.model.maxContextLength, precision: "FP16" }).bytesPerRequest / MiB,
        unit: "MiB",
        working: (c) => `2 (K and V) × ${c.model.numLayers} × ${c.model.numKvHeads} × ${c.model.headDim} × 2 B = ${n(2 * c.model.numLayers * c.model.numKvHeads * c.model.headDim * 2)} B per token; × ${n(c.model.maxContextLength)} tokens ÷ 2²⁰`,
      },
    ],
    questions: [
      {
        id: "t-kv-1",
        kind: "concepts",
        q: "What is the KV cache, and what would generation cost without it?",
        a: "It stores each earlier token's key and value in every layer. Those never change, because earlier tokens cannot see later ones. With the cache, a decode step runs the model on one token. Without it, step n re-runs the model on all n tokens, so the work per step grows with the length of the text.",
      },
      {
        id: "t-kv-2",
        kind: "systems",
        q: "Why is the KV cache usually what limits concurrency, and how do engines manage it?",
        a: "Weights are loaded once; every request needs its own cache, and it grows with context. Memory is roughly batch × tokens × bytes per token. Engines hand out fixed-size blocks on demand, admit new requests while free blocks remain, and preempt or queue when they run out.",
        follow: ["What does reserving the full context for every request waste? (Most requests are far shorter than the maximum.)"],
      },
      {
        id: "t-kv-3",
        kind: "systems",
        q: "What is prompt caching, and when does it apply?",
        a: "Reusing the KV cache of a prefix across requests: a long system prompt, a document, or the conversation so far. Prefill is skipped for the cached tokens, which cuts time to first token and cost. The prefix must match token for token from position zero; changing one early token invalidates everything after it.",
      },
      {
        id: "t-kv-4",
        kind: "theory",
        q: "Why can a decoder use a KV cache when an encoder such as BERT cannot?",
        a: "In a decoder, token i attends only to tokens up to i, so its representation is final once computed. In a bidirectional encoder every token attends to every other, so adding one token changes all representations in every layer; there is nothing stable to cache.",
      },
      {
        id: "t-kv-5",
        kind: "systems",
        q: "Name three ways to shrink the KV cache.",
        a: "Fewer KV heads (GQA or MQA) reduces it in proportion. Lower precision helps: FP16 instead of FP32, or quantized 8-bit values, minus a little for scales. And not storing what is not needed: paged allocation instead of full reservation, prefix sharing between requests, and shorter contexts through summarizing or retrieval.",
      },
    ],
  },
  {
    id: "mlp",
    name: "MLP",
    role: "Transforms each token's vector on its own, with no interaction between tokens. It holds most of a block's parameters.",
    shape: (c) => `d_ff = ${n(c.model.intermediateSize)}`,
    how: (c) => [
      `The vector is expanded from d = ${n(c.model.hiddenSize)} to d_ff = ${n(c.model.intermediateSize)}, passed through a nonlinearity, and projected back to d.`,
      "Llama-style models use SwiGLU: one projection is passed through SiLU and used as a gate on a second projection, and a third projects back down. That is three matrices of size d × d_ff.",
      "Attention moves information between positions; the MLP works on what has arrived at each position. A common way to describe it is as a learned key-value memory.",
    ],
    facts: (c) => {
      const p = paramsOf(c);
      return [
        { label: "Per block", value: `3 × ${n(c.model.hiddenSize)} × ${n(c.model.intermediateSize)} = ${millions(p.mlp)} parameters` },
        { label: "Share of a block", value: `${((p.mlp / p.perLayer) * 100).toFixed(1)}% (attention has ${((p.attention.total / p.perLayer) * 100).toFixed(1)}%)` },
        { label: "Expansion", value: `d_ff ÷ d = ${(c.model.intermediateSize / c.model.hiddenSize).toFixed(2)}` },
      ];
    },
    now: "Mixture-of-experts models replace the single MLP with several, plus a router that sends each token to a few of them. The parameter count rises but the compute per token does not.",
    mini: (c) => <ParamsMini model={c.model} />,
    compute: [
      {
        id: "t-mlp-c1",
        kind: "theory",
        q: (c) => `A SwiGLU MLP has three weight matrices of size d × d_ff, with d = ${n(c.model.hiddenSize)} and d_ff = ${n(c.model.intermediateSize)}. How many parameters is that in one block, in millions?`,
        answer: (c) => (3 * c.model.hiddenSize * c.model.intermediateSize) / 1e6,
        unit: "million",
        working: (c) => `3 × ${n(c.model.hiddenSize)} × ${n(c.model.intermediateSize)} = ${n(3 * c.model.hiddenSize * c.model.intermediateSize)}`,
      },
    ],
    questions: [
      {
        id: "t-mlp-1",
        kind: "concepts",
        q: "If attention gathers the context, what is the MLP for?",
        a: "Attention only mixes existing vectors: it is a weighted average. The MLP is where a nonlinear function is applied to the mixed result at each position. It holds about two thirds of the parameters, and interpretability work finds factual associations stored there.",
      },
      {
        id: "t-mlp-2",
        kind: "theory",
        q: "What is SwiGLU, and why is d_ff about 8/3 of d instead of 4?",
        a: "SwiGLU computes (SiLU(x·W₁) ⊙ x·W₂)·W₃: a gated linear unit with SiLU as the gate. It uses three matrices where the classic MLP uses two, so d_ff is cut to two thirds of 4d to keep the parameter count the same. It gives slightly better quality at equal size.",
      },
      {
        id: "t-mlp-3",
        kind: "systems",
        q: "What is a mixture-of-experts layer, and what does it change for serving?",
        a: "Several expert MLPs with a router that picks the top few for each token. Compute per token is that of the chosen experts only, but all experts must sit in memory. Serving has to hold the full weights, and batching is less efficient because tokens in one batch go to different experts.",
      },
    ],
  },
  {
    id: "residual",
    name: "Residual stream",
    role: "The running state that every layer reads from and adds to. Its shape never changes from the embedding to the output.",
    shape: (c) => `[${n(passTokens(c))}, ${n(c.model.hiddenSize)}]`,
    how: (c) => [
      "Each block does two updates: x ← x + Attention(norm(x)), then x ← x + MLP(norm(x)). A sub-layer never replaces the state; it adds a correction to it.",
      `So the state after ${c.model.numLayers} blocks is the embedding plus ${2 * c.model.numLayers} added updates.`,
      "The plain additions also give gradients a direct path from the output back to every layer.",
    ],
    facts: (c) => [
      { label: "Shape", value: `[${n(passTokens(c))}, ${n(c.model.hiddenSize)}] at every layer` },
      { label: "Updates added", value: `${2 * c.model.numLayers} (attention and MLP in each of ${c.model.numLayers} blocks)` },
      { label: `Held at ${c.precision}`, value: `${formatBytes(weightBytes(passTokens(c) * c.model.hiddenSize, c.precision))} for this pass` },
    ],
    now: "This picture has been stable since GPT-2. The “residual stream” view is the basis of most interpretability work: features are directions in this shared space, written by some layers and read by others.",
    questions: [
      {
        id: "t-res-1",
        kind: "concepts",
        q: "Why do transformers need residual connections?",
        a: "Without them the signal and the gradient must pass through every layer's transformation, and deep stacks stop training. With them each layer only has to learn a small correction, and the gradient has an identity path back to the earliest layers.",
      },
      {
        id: "t-res-2",
        kind: "theory",
        q: "What does it mean to think of the model as a residual stream?",
        a: "All layers read from and write to one shared vector space of size d. A layer's output is added, not substituted, so the final state is a sum of contributions that can be attributed to individual heads and MLPs. You can also apply the output layer to an intermediate state to see the prediction forming (the logit lens).",
      },
      {
        id: "t-res-3",
        kind: "systems",
        q: "How much memory do activations need at inference, compared with weights and the KV cache?",
        a: "Very little. Only the current layer's activations are alive: tokens × d per request. In decode that is one vector. The large transient is inside attention during a long prefill. Weights and KV cache dominate.",
      },
    ],
  },
  {
    id: "head",
    name: "Norm + LM head",
    role: "Turns the newest token's final vector into one score, called a logit, for every entry in the vocabulary.",
    shape: (c) => `[${n(c.model.vocabSize)}] logits`,
    how: (c) => [
      `A final RMSNorm, then one linear layer from d = ${n(c.model.hiddenSize)} to the vocabulary size ${n(c.model.vocabSize)}.`,
      "At inference only the last position is used: it is the one that predicts the next token.",
      "In training every position is used at once. Position i is scored on predicting token i + 1, which is why one pass over a sequence gives a training signal at every token.",
    ],
    facts: (c) => {
      const p = paramsOf(c);
      return [
        { label: "Output matrix", value: `${n(c.model.hiddenSize)} × ${n(c.model.vocabSize)} = ${millions(p.lmHead)} parameters` },
        { label: "Output", value: `${n(c.model.vocabSize)} logits for the last position` },
      ];
    },
    now: "Unchanged in years. Reasoning models, tool calls and structured output all still come out of this one vector of logits, one token at a time.",
    questions: [
      {
        id: "t-head-1",
        kind: "concepts",
        q: "What are logits?",
        a: "Unnormalized scores, one per vocabulary entry. Softmax turns them into probabilities. Only differences between logits matter: adding a constant to all of them changes nothing.",
      },
      {
        id: "t-head-2",
        kind: "concepts",
        q: "What does the output layer do differently in training and in inference?",
        a: "In training the whole sequence goes through once, and the loss is cross-entropy between the logits at every position and the token that actually came next (teacher forcing). In inference only the last position's logits are used, a token is chosen, and the model runs again.",
      },
      {
        id: "t-head-3",
        kind: "theory",
        q: "What is perplexity, and when can you compare it between models?",
        a: "The exponential of the average negative log-probability the model gives to the correct next token. A perplexity of 10 means the model is, on average, as unsure as if choosing uniformly among 10 tokens. It is only comparable between models that use the same tokenizer, since it is per token.",
      },
    ],
  },
  {
    id: "sample",
    name: "Sampling",
    role: "Picks the next token from the probabilities. This is the only random step in the whole model.",
    shape: () => "probs → 1 id",
    how: () => [
      "Probabilities are softmax(logits ÷ T). A temperature T below 1 sharpens the distribution, above 1 flattens it, and T → 0 becomes “always take the most likely” (greedy).",
      "Top-k keeps the k most likely tokens. Top-p (nucleus) keeps the smallest set whose probabilities add up to p. What survives is renormalized and one token is drawn.",
      "These filters exist because the long tail of unlikely tokens has a lot of total probability, and one bad draw can derail the rest of the text.",
    ],
    facts: () => {
      const p = softmax([2, 1, 0]);
      const sharp = softmax([2, 1, 0], 0.5);
      return [
        { label: "Logits 2, 1, 0 at T = 1", value: p.map((x) => `${(x * 100).toFixed(1)}%`).join(" · ") },
        { label: "Same logits at T = 0.5", value: sharp.map((x) => `${(x * 100).toFixed(1)}%`).join(" · ") },
      ];
    },
    now: "Structured output (JSON mode, tool calls) is done here: before sampling, tokens that would break the grammar are masked out. Reasoning models add nothing new at this stage; they produce thinking tokens with the same loop before the visible answer.",
    mini: () => <SamplingMini />,
    compute: [
      {
        id: "t-smp-c1",
        kind: "theory",
        q: () => "Three candidate tokens have logits 2, 1 and 0. At temperature 1, what is the probability of the first token, in percent?",
        answer: () => softmax([2, 1, 0])[0]! * 100,
        unit: "%",
        working: () => "e² ÷ (e² + e¹ + e⁰) = 7.389 ÷ 11.107",
      },
      {
        id: "t-smp-c2",
        kind: "theory",
        q: () => "Same logits (2, 1, 0), temperature 0.5. What is the probability of the first token now, in percent?",
        answer: () => softmax([2, 1, 0], 0.5)[0]! * 100,
        unit: "%",
        working: () => "Divide logits by 0.5 → 4, 2, 0. e⁴ ÷ (e⁴ + e² + e⁰) = 54.60 ÷ 62.99",
      },
    ],
    link: { href: "#/sampling", label: "Open the sampling visualizer" },
    questions: [
      {
        id: "t-smp-1",
        kind: "concepts",
        q: "Explain temperature, top-k and top-p.",
        a: "Temperature divides the logits before softmax: low makes the model more predictable, high more varied. Top-k keeps a fixed number of candidates. Top-p keeps as many as needed to cover probability p, so it adapts: few candidates when the model is sure, many when it is not.",
      },
      {
        id: "t-smp-2",
        kind: "concepts",
        q: "Why do chat models sample instead of using beam search?",
        a: "Beam search looks for the highest-probability sequence, which for open-ended text is bland and repetitive. It also multiplies compute and KV memory by the beam width. Sampling gives varied, more natural text. Beam search is still useful where there is one right answer, such as translation or speech recognition.",
      },
      {
        id: "t-smp-3",
        kind: "systems",
        q: "How does guaranteed-valid JSON output work?",
        a: "Constrained decoding. A grammar or state machine tracks what has been generated and computes which tokens may come next. All other logits are set to −∞ before sampling. The output is always syntactically valid. The cost is a mask computed on the CPU at every step, and some distortion of the model's own distribution.",
      },
      {
        id: "t-smp-4",
        kind: "systems",
        q: "At temperature 0, why can the same prompt still give different outputs?",
        a: "Floating-point addition is not associative, so results differ slightly with batch size, hardware and kernel choice. When two logits are nearly tied, that small difference flips the argmax, and everything after diverges. Bit-exact repeatability needs the same hardware, software and batch composition.",
      },
    ],
  },
  {
    id: "loop",
    name: "Autoregressive loop",
    role: "Appends the chosen token and runs the model again. One pass per output token, until a stop token or the length limit.",
    shape: () => "until stop token",
    how: (c) => [
      `Generation has two phases. Prefill pushes all ${n(c.prompt)} prompt tokens through in one parallel pass. Decode then produces one token per pass, each pass taking the previous output as its only new input.`,
      "The model stops when it emits its end-of-sequence token, hits a stop string, or reaches the maximum output length.",
      "Latency follows directly: time to first token is mostly queueing plus prefill, and everything after that is the number of output tokens times the time per decode step.",
    ],
    facts: (c) => [
      { label: "Passes for this request so far", value: `1 prefill + ${n(c.generated)} decode steps` },
      { label: "Tokens processed per pass", value: `prefill ${n(c.prompt)}, decode 1` },
    ],
    now: "Speculative decoding has a small model draft several tokens which the large model checks in a single pass. Reasoning models spend many decode steps on hidden thinking tokens, so output length, and with it latency and cost, is far larger than the visible answer.",
    compute: [
      {
        id: "t-loop-c1",
        kind: "systems",
        q: () => "A request reaches its first token after 400 ms, then produces one token every 20 ms. How long does a 500-token answer take in total, in seconds?",
        answer: () => 0.4 + 499 * 0.02,
        unit: "s",
        working: () => "0.4 s to the first token, then 499 more tokens × 0.02 s = 9.98 s",
      },
    ],
    questions: [
      {
        id: "t-loop-1",
        kind: "concepts",
        q: "Training processes a whole sequence in parallel. Why is generation one token at a time?",
        a: "In training the correct next token is known at every position, so all positions are predicted at once. In generation, token n + 1 does not exist until it has been sampled from the output at position n, so each step has to wait for the one before.",
      },
      {
        id: "t-loop-2",
        kind: "systems",
        q: "Define time to first token, time per output token and throughput. What drives each?",
        a: "Time to first token is queue wait plus prefill, and grows with prompt length. Time per output token is one decode step: it depends on model size, hardware and how full the batch is. Throughput is total tokens per second across all requests, and rises with batch size. A user feels the first two; the operator pays for the third.",
      },
      {
        id: "t-loop-3",
        kind: "systems",
        q: "How does speculative decoding speed up generation without changing the output?",
        a: "A small draft model proposes a few tokens. The large model scores all of them in one pass, which costs about the same as one decode step. Drafted tokens are accepted by a rule that keeps the result distributed exactly as the large model alone would produce; at the first rejection, the large model's own token is used. It pays off when the draft is usually right.",
      },
      {
        id: "t-loop-4",
        kind: "theory",
        q: "What is exposure bias?",
        a: "The model is trained on real text as its prefix but at inference conditions on its own earlier outputs. An early mistake produces a prefix unlike anything in training, and errors can compound. In large models the effect is mild, but it is one reason long generations drift.",
      },
      {
        id: "t-loop-5",
        kind: "concepts",
        q: "How do reasoning (“thinking”) models differ at inference?",
        a: "Architecturally they do not. The model first generates a stretch of reasoning tokens and then the answer, with the same loop. What changes is the budget: many more output tokens, so higher latency and cost per request, and a longer context to keep in the KV cache.",
      },
    ],
  },
  {
    id: "serve",
    name: "Serving engine",
    role: "Runs many requests through one copy of the weights. It decides what shares a batch, who waits, and where the memory goes.",
    shape: (c) => `${formatBytes(weightBytes(paramsOf(c).total, c.precision), 1)} weights + ${formatBytes(kvOf(c).totalBytes, 1)} KV`,
    how: (c) => [
      "GPU memory holds three things: the weights (fixed, shared by everyone), the KV caches (one per request, growing), and a smaller amount of working memory.",
      "Continuous batching lets requests join and leave the running batch at every decode step, instead of waiting for a whole batch to finish.",
      `A decode step has to read every weight once, whatever the batch size. Serving ${c.batch} requests reads them once for all ${c.batch}, so throughput rises almost in proportion while each request slows only a little. That holds until compute or KV memory runs out.`,
    ],
    facts: (c) => {
      const p = paramsOf(c);
      const weights = weightBytes(p.total, c.precision);
      const kv = kvOf(c).totalBytes;
      return [
        { label: "Parameters", value: `${n(p.total)} (${(p.total / 1e9).toFixed(2)} B)` },
        { label: `Weights at ${c.precision}`, value: formatBytes(weights) },
        { label: `KV, ${c.batch} requests × ${n(visible(c))} tokens`, value: formatBytes(kv) },
        { label: "Weights + KV", value: `${formatBytes(weights + kv)} (working memory and allocator overhead come on top)` },
      ];
    },
    now: "Common engines are vLLM, TGI, TensorRT-LLM and llama.cpp. Quantized weights, paged KV memory and prefix caching are standard. At scale, prefill and decode are sometimes run on separate machines because they stress hardware differently.",
    mini: (c) => <ParamsMini model={c.model} />,
    compute: [
      {
        id: "t-srv-c1",
        kind: "systems",
        q: (c) => `${shortName(c)} has ${n(paramsOf(c).total)} parameters. How much memory do its weights need at FP16, in GiB?`,
        answer: (c) => weightBytes(paramsOf(c).total, "FP16") / GiB,
        unit: "GiB",
        working: (c) => `${n(paramsOf(c).total)} × 2 bytes ÷ 2³⁰`,
      },
    ],
    link: { href: "#/gpu-memory", label: "Open the GPU memory visualizer" },
    link2: { href: "#/continuous-batching", label: "Open the continuous batching visualizer" },
    questions: [
      {
        id: "t-srv-1",
        kind: "systems",
        q: "Where does GPU memory go when you serve an LLM?",
        a: "Weights: parameters times bytes per parameter, loaded once. KV cache: per request, proportional to its token count, and the part that grows with load. Then working memory for the pass in flight, and allocator overhead. Capacity planning is mostly: memory minus weights, divided by KV per request.",
      },
      {
        id: "t-srv-2",
        kind: "systems",
        q: "Compare static, dynamic and continuous batching.",
        a: "Static: wait for a full batch, run it to completion; short requests wait for long ones. Dynamic: wait up to a time limit, then run what has arrived. Continuous: schedule at every decode step, so finished requests leave and new ones join at once. Continuous batching is standard for LLMs because output lengths vary so much.",
      },
      {
        id: "t-srv-3",
        kind: "systems",
        q: "Why does batching raise throughput so much in decode, and what does it cost?",
        a: "A decode step is limited by reading the weights from memory, not by arithmetic. With a batch, the weights are read once and applied to many tokens, so tokens per second rises nearly in proportion. The cost is per-request latency: each step gets a little slower, and KV memory grows with the batch.",
      },
      {
        id: "t-srv-4",
        kind: "systems",
        q: "What does quantizing the weights buy, and what does it cost?",
        a: "Smaller weights fit on smaller GPUs and, since decode is memory-bound, also run faster. 8-bit is usually close to lossless; 4-bit is a small but measurable quality loss; below that it falls off quickly. Scales are stored per channel or group, so the real size is a little above the nominal bit width.",
        follow: ["Name two post-training methods. (GPTQ and AWQ.)"],
      },
      {
        id: "t-srv-5",
        kind: "concepts",
        q: "Your LLM bill is too high. What do you try, in rough order?",
        a: "Shorten what you send and ask for: prompts, retrieved context, output limits. Turn on prompt caching for repeated prefixes. Route easy requests to a smaller model. Then engine-level changes: batching, quantization, speculative decoding. Then a fine-tuned or distilled smaller model for the task.",
      },
      {
        id: "t-srv-6",
        kind: "systems",
        q: "Prefill and decode stress the hardware differently. How?",
        a: "Prefill handles many tokens in one pass: large matrix multiplications that keep the GPU's arithmetic busy. Decode handles one token per request per pass: the arithmetic is small and the time goes into reading the weights. So prefill is compute-bound and decode is memory-bandwidth-bound, and a long prefill in a batch stalls everyone's decode steps.",
      },
    ],
  },
];

/* ── Diagram ───────────────────────────────────────────────────────── */

const RAIL = 270;

const layout: MapLayout = {
  width: 1300,
  height: 420,
  frames: [{ x: 350, y: 70, w: 618, h: 262, label: "TRANSFORMER BLOCK" }],
  nodes: [
    { stage: "serve", x: 40, y: 22, w: 372, h: 30, title: "SERVING ENGINE", pill: true },
    { stage: "tokenize", x: 40, y: RAIL - 32, w: 132, h: 64, title: "TOKENIZER" },
    { stage: "embed", x: 196, y: RAIL - 32, w: 132, h: 64, title: "EMBEDDING" },
    { stage: "rope", x: 448, y: 86, w: 124, h: 44, title: "POSITIONS" },
    { stage: "kv", x: 590, y: 86, w: 136, h: 44, title: "KV CACHE" },
    { stage: "norm", x: 400, y: 150, w: 92, h: 50, title: "NORM" },
    { stage: "attention", x: 510, y: 150, w: 134, h: 50, title: "ATTENTION" },
    { stage: "norm", x: 712, y: 150, w: 92, h: 50, title: "NORM" },
    { stage: "mlp", x: 822, y: 150, w: 106, h: 50, title: "MLP" },
    { stage: "residual", x: 400, y: RAIL - 13, w: 250, h: 26, title: "RESIDUAL STREAM", pill: true },
    { stage: "head", x: 996, y: RAIL - 32, w: 132, h: 64, title: "LM HEAD" },
    { stage: "sample", x: 1152, y: RAIL - 32, w: 124, h: 64, title: "SAMPLING" },
    { stage: "loop", x: 520, y: 367, w: 300, h: 26, title: "AUTOREGRESSIVE LOOP", pill: true },
  ],
  wires: [
    { pts: [[172, RAIL], [196, RAIL]] },
    { pts: [[328, RAIL], [996, RAIL]] },
    { pts: [[1128, RAIL], [1152, RAIL]] },
    // branch 1: norm → attention → add back
    { pts: [[380, RAIL], [380, 175], [400, 175]] },
    { pts: [[492, 175], [510, 175]] },
    { pts: [[644, 175], [668, 175], [668, RAIL - 8]] },
    // branch 2: norm → MLP → add back
    { pts: [[692, RAIL], [692, 175], [712, 175]] },
    { pts: [[804, 175], [822, 175]] },
    { pts: [[928, 175], [946, 175], [946, RAIL - 8]] },
    // helpers into attention
    { pts: [[540, 130], [540, 150]] },
    { pts: [[620, 130], [620, 150]], arrow: "both" },
    // the loop
    { pts: [[1214, RAIL + 32], [1214, 380], [106, 380], [106, RAIL + 32]], dashed: true },
  ],
  joins: [
    [668, RAIL],
    [946, RAIL],
  ],
  labels: [
    { x: 40, y: RAIL - 44, text: "PROMPT" },
    { x: 1276, y: RAIL - 44, text: "NEXT TOKEN", anchor: "end" },
  ],
};

const tokens = (c: TextCtx) => (c.phase === "prefill" ? `${c.prompt.toLocaleString("en-US")} tok` : "1 tok");
const UP = 175;
const journey: readonly JourneyLeg<TextCtx>[] = [
  { seconds: 1.3, path: [[40, RAIL], [184, RAIL]], chip: tokens, say: (c) => (c.phase === "prefill" ? "The whole prompt goes in at once, cut into tokens." : "Only the newest token goes in. The rest is already in the KV cache.") },
  { seconds: 1.3, path: [[184, RAIL], [340, RAIL]], chip: tokens, say: () => "Each token id becomes a vector." },
  { seconds: 1.8, path: [[340, RAIL], [380, RAIL], [380, UP], [446, UP]], also: [[[340, RAIL], [400, RAIL]]], chip: tokens, say: () => "Into the first block. A copy goes up through the norm; the original stays on the residual stream." },
  {
    seconds: 2.6,
    path: [[446, UP], [644, UP]],
    also: [[[400, RAIL], [650, RAIL]], [[510, 108], [540, 108], [540, UP]], [[620, UP], [620, 100]]],
    chip: tokens,
    say: (c) => (c.phase === "prefill" ? "Attention: tokens read each other. Their keys and values are saved in the KV cache." : `Attention: the new token reads ${(c.prompt + c.generated).toLocaleString("en-US")} earlier ones from the KV cache, and adds its own.`),
  },
  { seconds: 1.1, path: [[644, UP], [668, UP], [668, RAIL]], also: [[[650, RAIL], [668, RAIL]]], chip: tokens, say: () => "What attention found is added to the original." },
  { seconds: 1.6, path: [[668, RAIL], [692, RAIL], [692, UP], [758, UP]], also: [[[668, RAIL], [710, RAIL]]], chip: tokens, say: () => "The same again: a copy goes up, the original goes straight on." },
  { seconds: 1.6, path: [[758, UP], [946, UP]], also: [[[710, RAIL], [925, RAIL]]], chip: tokens, say: () => "The MLP works on each token alone." },
  { seconds: 1, path: [[946, UP], [946, RAIL]], also: [[[925, RAIL], [946, RAIL]]], chip: tokens, say: () => "Its result is added too. That was one block." },
  { seconds: 1.8, path: [[946, RAIL], [962, RAIL]], chip: (c, f) => `block ${Math.min(c.model.numLayers, 1 + Math.floor(f * c.model.numLayers))}`, say: (c) => `All ${c.model.numLayers} blocks do the same, each with its own weights.` },
  { seconds: 1.5, path: [[962, RAIL], [1128, RAIL]], chip: () => "last tok", say: () => "Only the last position is needed. It gets a score for every word piece in the vocabulary." },
  { seconds: 1.2, path: [[1128, RAIL], [1214, RAIL]], chip: () => "1 tok", say: () => "Sampling picks one token from the scores." },
  { seconds: 3, path: [[1214, RAIL], [1214, 380], [106, 380], [106, RAIL]], chip: () => "1 tok", say: () => "The new token goes back to the start, and the loop writes the next one." },
];

export const TEXT_TRACK: Track<TextCtx> = { id: "text", name: "Text generation", stages, layout, journey };

/** Reading order on the map: the path a token takes. */
export const TEXT_ORDER = ["tokenize", "embed", "norm", "rope", "attention", "kv", "mlp", "residual", "head", "sample", "loop", "serve"];
