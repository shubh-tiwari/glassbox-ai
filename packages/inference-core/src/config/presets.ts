import type { AttentionKind, ModelConfig } from "@glassbox/shared-types";

/**
 * Architecture shapes taken from publicly released model configs.
 * Only the shape is used: no weights are loaded and no real inference runs.
 */
export const MODEL_PRESETS = {
  "llama2-7b": {
    name: "Llama-2-7B shape (MHA)",
    numLayers: 32,
    numHeads: 32,
    numKvHeads: 32,
    headDim: 128,
    hiddenSize: 4096,
    intermediateSize: 11008,
    vocabSize: 32000,
    maxContextLength: 4096,
  },
  "llama3-8b": {
    name: "Llama-3-8B shape (GQA)",
    numLayers: 32,
    numHeads: 32,
    numKvHeads: 8,
    headDim: 128,
    hiddenSize: 4096,
    intermediateSize: 14336,
    vocabSize: 128256,
    maxContextLength: 8192,
  },
  "llama2-70b": {
    name: "Llama-2-70B shape (GQA)",
    numLayers: 80,
    numHeads: 64,
    numKvHeads: 8,
    headDim: 128,
    hiddenSize: 8192,
    intermediateSize: 28672,
    vocabSize: 32000,
    maxContextLength: 4096,
  },
  "falcon-7b": {
    name: "Falcon-7B shape (MQA)",
    numLayers: 32,
    numHeads: 71,
    numKvHeads: 1,
    headDim: 64,
    hiddenSize: 4544,
    intermediateSize: 18176,
    vocabSize: 65024,
    maxContextLength: 2048,
  },
} as const satisfies Record<string, ModelConfig>;

export type ModelPresetId = keyof typeof MODEL_PRESETS;

export function attentionKind(numHeads: number, numKvHeads: number): AttentionKind {
  if (numKvHeads === numHeads) return "MHA";
  if (numKvHeads === 1) return "MQA";
  return "GQA";
}
