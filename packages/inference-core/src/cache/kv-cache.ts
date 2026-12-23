import type { KvCacheConfig, ValidationIssue, ValidationResult } from "@glassbox/shared-types";
import { CONTROL_RANGES } from "../config/ranges.js";
import { checkIntegerInRange, isPositiveInteger, result } from "../config/validate.js";
import { NOMINAL_BITS, isQuantized, validateQuantizationScheme, vectorStorage } from "./precision.js";

/**
 * KV cache size for a decoder-only transformer:
 *
 *   KV = 2 × L × B × S × H_kv × bytesPerVector
 *
 * where bytesPerVector = D × bytesPerElement for float formats, and for quantized
 * formats = packed payload + per-group scale/zero-point metadata.
 * The leading 2 accounts for storing both K and V.
 */
export interface KvCacheEstimate {
  readonly config: KvCacheConfig;
  /** One K or V vector, one token, one KV head. */
  readonly bytesPerVector: number;
  /** K + V for all KV heads of one layer, one token. */
  readonly bytesPerTokenPerLayer: number;
  /** K + V across all layers, one token of one request. */
  readonly bytesPerToken: number;
  /** One request at full contextLength. */
  readonly bytesPerRequest: number;
  /** One layer, whole batch at full contextLength. */
  readonly bytesPerLayer: number;
  /** Whole batch, all layers. */
  readonly totalBytes: number;
  /** Portion of totalBytes holding element values. */
  readonly payloadBytes: number;
  /** Portion of totalBytes holding quantization scales / zero points. */
  readonly metadataBytes: number;
  /** Size if every element used exactly its nominal bit width and no metadata. */
  readonly nominalBytes: number;
  /** totalBytes / nominalBytes − 1. Zero for float formats. */
  readonly overheadRatio: number;
}

/** Range validation for UI controls (spec control table). */
export function validateKvCacheConfig(c: KvCacheConfig): ValidationResult {
  const errors: ValidationIssue[] = [];
  checkIntegerInRange(errors, "numLayers", c.numLayers, CONTROL_RANGES.numLayers);
  checkIntegerInRange(errors, "numKvHeads", c.numKvHeads, CONTROL_RANGES.numKvHeads);
  checkIntegerInRange(errors, "headDim", c.headDim, CONTROL_RANGES.headDim);
  checkIntegerInRange(errors, "batchSize", c.batchSize, CONTROL_RANGES.batchSize);
  checkIntegerInRange(errors, "contextLength", c.contextLength, CONTROL_RANGES.contextLength);
  if (c.quantization && isQuantized(c.precision)) {
    errors.push(...validateQuantizationScheme(c.quantization));
  }
  return result(errors, []);
}

/**
 * Computes the KV cache footprint. Accepts any positive integer shape (range limits
 * are a UI concern, see validateKvCacheConfig) and throws on malformed input rather
 * than returning a misleading number.
 */
export function estimateKvCache(config: KvCacheConfig): KvCacheEstimate {
  const { numLayers: L, numKvHeads: H, headDim: D, batchSize: B, contextLength: S } = config;
  for (const [field, value] of Object.entries({ L, H, D, B, S })) {
    if (!isPositiveInteger(value)) {
      throw new RangeError(`KV cache ${field} must be a positive integer (got ${value})`);
    }
  }
  if (config.quantization && isQuantized(config.precision)) {
    const issues = validateQuantizationScheme(config.quantization);
    if (issues.length > 0) {
      throw new RangeError(issues.map((i) => `${i.field} ${i.message}`).join("; "));
    }
  }

  const vec = vectorStorage(config.precision, D, config.quantization);
  const vectors = 2 * L * B * S * H; // number of stored K and V vectors

  const bytesPerTokenPerLayer = 2 * H * vec.totalBytes;
  const bytesPerToken = L * bytesPerTokenPerLayer;
  const totalBytes = vectors * vec.totalBytes;
  const nominalBytes = (vectors * D * NOMINAL_BITS[config.precision]) / 8;

  const estimate: KvCacheEstimate = {
    config,
    bytesPerVector: vec.totalBytes,
    bytesPerTokenPerLayer,
    bytesPerToken,
    bytesPerRequest: bytesPerToken * S,
    bytesPerLayer: bytesPerTokenPerLayer * S * B,
    totalBytes,
    payloadBytes: vectors * vec.payloadBytes,
    metadataBytes: vectors * vec.metadataBytes,
    nominalBytes,
    overheadRatio: totalBytes / nominalBytes - 1,
  };
  if (!Number.isSafeInteger(totalBytes)) {
    throw new RangeError(`KV cache size exceeds safe integer precision (${totalBytes} bytes)`);
  }
  return estimate;
}
