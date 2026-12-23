/** Every weight in a decoder-only transformer, by part. Extends transformerParams with tying, query/key norms and experts. */
export interface ParamDesign {
  readonly hidden: number;
  readonly layers: number;
  readonly heads: number;
  readonly kvHeads: number;
  readonly headDim: number;
  /** Width of the feed-forward layer, or of each expert. */
  readonly mlp: number;
  readonly vocab: number;
  /** The output layer reuses the embedding table. */
  readonly tied: boolean;
  /** A norm on queries and one on keys, each headDim wide, as in Qwen3. */
  readonly qkNorm: boolean;
  /** 1 for an ordinary model. With more, a router picks `active` experts for each token. */
  readonly experts: number;
  readonly active: number;
}

/** Shapes from the models' public config files. `published` counts the tensors in the released files. */
export const PARAM_MODELS = {
  "qwen3-0.6b": { name: "Qwen3 0.6B", published: 751_632_384, design: { hidden: 1024, layers: 28, heads: 16, kvHeads: 8, headDim: 128, mlp: 3072, vocab: 151_936, tied: true, qkNorm: true, experts: 1, active: 1 } },
  "llama3.1-8b": { name: "Llama 3.1 8B", published: 8_030_261_248, design: { hidden: 4096, layers: 32, heads: 32, kvHeads: 8, headDim: 128, mlp: 14_336, vocab: 128_256, tied: false, qkNorm: false, experts: 1, active: 1 } },
  "qwen3-8b": { name: "Qwen3 8B", published: 8_190_735_360, design: { hidden: 4096, layers: 36, heads: 32, kvHeads: 8, headDim: 128, mlp: 12_288, vocab: 151_936, tied: false, qkNorm: true, experts: 1, active: 1 } },
  "mixtral-8x7b": { name: "Mixtral 8x7B", published: 46_702_792_704, design: { hidden: 4096, layers: 32, heads: 32, kvHeads: 8, headDim: 128, mlp: 14_336, vocab: 32_000, tied: false, qkNorm: false, experts: 8, active: 2 } },
  "llama3.1-70b": { name: "Llama 3.1 70B", published: 70_553_706_496, design: { hidden: 8192, layers: 80, heads: 64, kvHeads: 8, headDim: 128, mlp: 28_672, vocab: 128_256, tied: false, qkNorm: false, experts: 1, active: 1 } },
} as const satisfies Record<string, { name: string; published: number; design: ParamDesign }>;
export type ParamModelId = keyof typeof PARAM_MODELS;

export interface ParamBudget {
  readonly embedding: number;
  readonly output: number;
  /** All layers together. */
  readonly attention: number;
  readonly mlp: number;
  /** Norm gains and the router. */
  readonly small: number;
  readonly perLayer: number;
  readonly total: number;
  /** Weights that take part in one token: only the chosen experts. */
  readonly used: number;
}

export function paramBudget(m: ParamDesign): ParamBudget {
  const attention = 2 * m.hidden * m.headDim * (m.heads + m.kvHeads);
  const expert = 3 * m.hidden * m.mlp;
  const router = m.experts > 1 ? m.hidden * m.experts : 0;
  const norms = 2 * m.hidden + (m.qkNorm ? 2 * m.headDim : 0);
  const embedding = m.vocab * m.hidden;
  const output = m.tied ? 0 : embedding;
  const perLayer = attention + m.experts * expert + router + norms;
  const total = embedding + output + m.layers * perLayer + m.hidden;
  return {
    embedding,
    output,
    attention: m.layers * attention,
    mlp: m.layers * m.experts * expert,
    small: m.layers * (router + norms) + m.hidden,
    perLayer,
    total,
    used: total - m.layers * (m.experts - m.active) * expert,
  };
}

/** The same model at `factor` times the width: heads and feed-forward width grow with it, as model families usually do. */
export const widen = (m: ParamDesign, factor: number): ParamDesign => {
  const heads = Math.max(1, Math.round(m.heads * factor));
  return { ...m, hidden: Math.round(m.hidden * factor), heads, kvHeads: Math.max(1, Math.min(heads, Math.round(m.kvHeads * factor))), mlp: Math.round(m.mlp * factor) };
};
