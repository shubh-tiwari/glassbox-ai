export interface MemoryBudgetInput {
  readonly gpuBytes: number;
  readonly weightBytes: number;
  readonly kvPerRequestBytes: number;
  readonly batch: number;
  /** Bytes kept free for working memory and allocator overhead. */
  readonly reserveBytes?: number;
}

export interface MemoryBudget {
  readonly kvBytes: number;
  readonly usedBytes: number;
  /** Negative when the configuration does not fit. */
  readonly freeBytes: number;
  readonly fits: boolean;
  /** Most concurrent requests that fit; 0 if the weights alone do not. */
  readonly maxBatch: number;
}

/** Weights are loaded once; every concurrent request adds one KV cache. */
export function memoryBudget({ gpuBytes, weightBytes, kvPerRequestBytes, batch, reserveBytes = 0 }: MemoryBudgetInput): MemoryBudget {
  for (const [name, value] of Object.entries({ gpuBytes, weightBytes, kvPerRequestBytes })) {
    if (!(value > 0)) throw new RangeError(`${name} must be positive (got ${value})`);
  }
  const kvBytes = kvPerRequestBytes * batch;
  const usedBytes = weightBytes + kvBytes + reserveBytes;
  const room = gpuBytes - reserveBytes - weightBytes;
  return { kvBytes, usedBytes, freeBytes: gpuBytes - usedBytes, fits: usedBytes <= gpuBytes, maxBatch: Math.max(0, Math.floor(room / kvPerRequestBytes)) };
}
