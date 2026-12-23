/**
 * Shared, framework-free types for Glassbox.
 * Nothing in this package may depend on React or the DOM.
 */

/** Numeric formats supported for weights and KV cache. */
export type Precision = "FP32" | "FP16" | "BF16" | "INT8" | "INT4";

export const PRECISIONS: readonly Precision[] = ["FP32", "FP16", "BF16", "INT8", "INT4"];

/** Derived from numKvHeads relative to numHeads. */
export type AttentionKind = "MHA" | "GQA" | "MQA";

/**
 * Describes how a quantized tensor is stored.
 *
 * Elements are split into groups of `groupSize` along the head dimension.
 * Each group stores a scale (and optionally a zero point) alongside the packed values,
 * so the effective storage cost is higher than the nominal bit width.
 */
export interface QuantizationScheme {
  /** Nominal bits per stored element (8 for INT8, 4 for INT4). */
  readonly bitsPerElement: number;
  /** Number of elements sharing one scale / zero point. */
  readonly groupSize: number;
  /** Bytes used to store each group's scale (2 = FP16 scale). */
  readonly scaleBytes: number;
  /** Bytes used to store each group's zero point (0 = symmetric quantization). */
  readonly zeroPointBytes: number;
}

/** Architectural description of a decoder-only transformer. */
export interface ModelConfig {
  readonly name: string;
  readonly numLayers: number;
  /** Number of query heads. */
  readonly numHeads: number;
  /** Number of key/value heads. Equal to numHeads for MHA, 1 for MQA. */
  readonly numKvHeads: number;
  readonly headDim: number;
  readonly hiddenSize: number;
  readonly intermediateSize: number;
  readonly vocabSize: number;
  readonly maxContextLength: number;
}

/** Inputs to the KV cache size model. */
export interface KvCacheConfig {
  readonly numLayers: number;
  readonly numKvHeads: number;
  readonly headDim: number;
  readonly batchSize: number;
  readonly contextLength: number;
  readonly precision: Precision;
  /** Overrides the default scheme for INT8 / INT4. Ignored for float precisions. */
  readonly quantization?: QuantizationScheme;
}

export interface ValidationIssue {
  readonly field: string;
  readonly message: string;
}

export type ValidationResult =
  | { readonly ok: true; readonly warnings: readonly ValidationIssue[] }
  | {
      readonly ok: false;
      readonly errors: readonly ValidationIssue[];
      readonly warnings: readonly ValidationIssue[];
    };
