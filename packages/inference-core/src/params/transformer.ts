import type { ModelConfig, Precision } from "@glassbox/shared-types";
import { NOMINAL_BITS } from "../cache/precision.js";

/**
 * Parameter count of a decoder-only transformer.
 *
 * Assumes a LLaMA-style block: no biases, RMSNorm (one gain vector of size d) before each
 * sub-layer and once after the last block, and a gated SwiGLU MLP made of three d × d_ff matrices.
 * With these assumptions the count matches the published Llama 2 and Llama 3 sizes exactly
 * (see test/params.test.ts). Other families (biases, LayerNorm, parallel blocks) will differ slightly.
 */
export interface BlockStyle {
  /** 3 for a gated SwiGLU MLP (gate, up, down); 2 for a plain up/down MLP. */
  readonly mlpMatrices: 2 | 3;
  /** True when the output layer reuses the embedding table. */
  readonly tiedEmbeddings: boolean;
}

export const LLAMA_STYLE: BlockStyle = { mlpMatrices: 3, tiedEmbeddings: false };

export interface ParamBreakdown {
  /** Token embedding table: V × d. */
  readonly embedding: number;
  readonly attention: {
    /** d × (H · D) */
    readonly q: number;
    /** d × (H_kv · D) */
    readonly k: number;
    /** d × (H_kv · D) */
    readonly v: number;
    /** (H · D) × d */
    readonly o: number;
    readonly total: number;
  };
  /** mlpMatrices × d × d_ff */
  readonly mlp: number;
  /** Two RMSNorm gains per block: 2 × d. */
  readonly norms: number;
  readonly perLayer: number;
  readonly allLayers: number;
  readonly finalNorm: number;
  /** Output projection d → V; 0 when tied to the embedding. */
  readonly lmHead: number;
  readonly total: number;
}

export function transformerParams(model: ModelConfig, style: BlockStyle = LLAMA_STYLE): ParamBreakdown {
  const { hiddenSize: d, numHeads: H, numKvHeads: Hkv, headDim: D, intermediateSize: dff, vocabSize: V, numLayers: L } = model;
  for (const [name, value] of Object.entries({ d, H, Hkv, D, dff, V, L })) {
    if (!Number.isInteger(value) || value <= 0) throw new RangeError(`${name} must be a positive integer (got ${value})`);
  }
  const q = d * H * D;
  const k = d * Hkv * D;
  const v = d * Hkv * D;
  const o = H * D * d;
  const attention = { q, k, v, o, total: q + k + v + o };
  const mlp = style.mlpMatrices * d * dff;
  const norms = 2 * d;
  const perLayer = attention.total + mlp + norms;
  const allLayers = perLayer * L;
  const embedding = V * d;
  const lmHead = style.tiedEmbeddings ? 0 : V * d;
  return { embedding, attention, mlp, norms, perLayer, allLayers, finalNorm: d, lmHead, total: embedding + allLayers + d + lmHead };
}

/**
 * Bytes to hold `params` weights at a precision's nominal width.
 * Quantized formats also carry scales; that overhead is scheme-specific and not included here.
 */
export function weightBytes(params: number, precision: Precision): number {
  return (params * NOMINAL_BITS[precision]) / 8;
}
