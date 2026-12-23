import type { Precision, QuantizationScheme, ValidationIssue } from "@glassbox/shared-types";

/** Storage bytes per element for unquantized formats. */
export const FLOAT_BYTES = { FP32: 4, FP16: 2, BF16: 2 } as const;

/** Nominal bits per element, ignoring any quantization metadata. */
export const NOMINAL_BITS: Readonly<Record<Precision, number>> = {
  FP32: 32,
  FP16: 16,
  BF16: 16,
  INT8: 8,
  INT4: 4,
};

export function isQuantized(p: Precision): p is "INT8" | "INT4" {
  return p === "INT8" || p === "INT4";
}

/**
 * Default schemes (documented in docs/kv-cache.md). These are simulator assumptions,
 * not a description of any specific engine:
 *  - INT8: symmetric, one FP16 scale per head vector (per token, per head).
 *  - INT4: asymmetric, groups of 32 elements, FP16 scale + FP16 zero point.
 */
export function defaultQuantization(p: "INT8" | "INT4", headDim: number): QuantizationScheme {
  return p === "INT8"
    ? { bitsPerElement: 8, groupSize: headDim, scaleBytes: 2, zeroPointBytes: 0 }
    : { bitsPerElement: 4, groupSize: 32, scaleBytes: 2, zeroPointBytes: 2 };
}

export function validateQuantizationScheme(q: QuantizationScheme): ValidationIssue[] {
  const issues: ValidationIssue[] = [];
  if (!Number.isInteger(q.bitsPerElement) || q.bitsPerElement < 1 || q.bitsPerElement > 16) {
    issues.push({ field: "quantization.bitsPerElement", message: "must be an integer in 1–16" });
  }
  if (!Number.isInteger(q.groupSize) || q.groupSize < 1) {
    issues.push({ field: "quantization.groupSize", message: "must be a positive integer" });
  }
  for (const f of ["scaleBytes", "zeroPointBytes"] as const) {
    if (!Number.isInteger(q[f]) || q[f] < 0) {
      issues.push({ field: `quantization.${f}`, message: "must be a non-negative integer" });
    }
  }
  return issues;
}

/** Breakdown of the storage for one K (or one V) vector: one token, one KV head. */
export interface VectorStorage {
  /** Bytes holding element values (packed for sub-byte formats). */
  readonly payloadBytes: number;
  /** Bytes holding scales and zero points. Zero for float formats. */
  readonly metadataBytes: number;
  readonly totalBytes: number;
}

/**
 * Storage for a single head vector of `headDim` elements.
 * Sub-byte payloads are packed and rounded up to whole bytes per vector;
 * a partial final group still carries a full set of metadata.
 */
export function vectorStorage(
  precision: Precision,
  headDim: number,
  quantization?: QuantizationScheme,
): VectorStorage {
  if (!isQuantized(precision)) {
    const payloadBytes = headDim * FLOAT_BYTES[precision];
    return { payloadBytes, metadataBytes: 0, totalBytes: payloadBytes };
  }
  const q = quantization ?? defaultQuantization(precision, headDim);
  const payloadBytes = Math.ceil((headDim * q.bitsPerElement) / 8);
  const groups = Math.ceil(headDim / q.groupSize);
  const metadataBytes = groups * (q.scaleBytes + q.zeroPointBytes);
  return { payloadBytes, metadataBytes, totalBytes: payloadBytes + metadataBytes };
}
