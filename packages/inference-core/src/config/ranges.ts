/** Inclusive [min, max] bounds for simulator controls (spec §2, Module C). */
export interface Range {
  readonly min: number;
  readonly max: number;
}

export const CONTROL_RANGES = {
  numLayers: { min: 12, max: 80 },
  numKvHeads: { min: 1, max: 64 },
  numHeads: { min: 1, max: 128 },
  headDim: { min: 64, max: 256 },
  batchSize: { min: 1, max: 64 },
  contextLength: { min: 128, max: 32768 },
} as const satisfies Record<string, Range>;

export type ControlName = keyof typeof CONTROL_RANGES;
