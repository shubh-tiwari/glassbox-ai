import type { ModelConfig } from "@glassbox/shared-types";
import { transformerParams } from "../params/transformer.js";

/** Parameters of one LoRA adapter: A is r × d_in, B is d_out × r. */
export const loraParams = (dIn: number, dOut: number, rank: number): number => rank * (dIn + dOut);

export type LoraTarget = "q" | "k" | "v" | "o";

/** Trainable parameters when LoRA of a given rank is attached to the chosen attention projections in every layer. */
export function loraForModel(model: ModelConfig, rank: number, targets: readonly LoraTarget[]) {
  if (!Number.isInteger(rank) || rank < 1) throw new RangeError(`rank must be a positive integer (got ${rank})`);
  const d = model.hiddenSize;
  const wide = model.numHeads * model.headDim;
  const narrow = model.numKvHeads * model.headDim;
  const shape: Record<LoraTarget, [number, number]> = { q: [d, wide], k: [d, narrow], v: [d, narrow], o: [wide, d] };
  const perLayer = [...new Set(targets)].reduce((sum, t) => sum + loraParams(shape[t][0], shape[t][1], rank), 0);
  const trainable = perLayer * model.numLayers;
  const total = transformerParams(model).total;
  return { perLayer, trainable, total, share: trainable / total };
}

/* ── A weight update whose best low-rank approximation is known exactly ── */

const SIZE = 8;

/** Orthonormal DCT-II basis vectors, one per row. */
const DCT = Array.from({ length: SIZE }, (_, i) => Array.from({ length: SIZE }, (_, n) => Math.sqrt((i === 0 ? 1 : 2) / SIZE) * Math.cos((Math.PI * (n + 0.5) * i) / SIZE)));

/** Orthonormal Walsh–Hadamard basis vectors, one per row. */
const HADAMARD = Array.from({ length: SIZE }, (_, i) =>
  Array.from({ length: SIZE }, (_, n) => {
    let bits = i & n;
    let parity = 0;
    while (bits) {
      parity ^= bits & 1;
      bits >>= 1;
    }
    return (parity ? -1 : 1) / Math.sqrt(SIZE);
  }),
);

/** Singular values σ_i = decay^i: decay near 0 is almost rank 1, decay 1 has no low-rank structure. */
export const spectrum = (decay: number): number[] => Array.from({ length: SIZE }, (_, i) => decay ** i);

/** Σ σ_i · u_i · v_iᵀ over the first `rank` components: the best rank-r approximation (Eckart–Young). */
export function lowRank(sigmas: readonly number[], rank: number = sigmas.length): number[][] {
  const out = Array.from({ length: SIZE }, () => new Array<number>(SIZE).fill(0));
  for (let i = 0; i < Math.min(rank, sigmas.length, SIZE); i++) {
    for (let r = 0; r < SIZE; r++) for (let c = 0; c < SIZE; c++) out[r]![c]! += sigmas[i]! * DCT[i]![r]! * HADAMARD[i]![c]!;
  }
  return out;
}

/** ‖ΔW − rank-r approximation‖ ÷ ‖ΔW‖ (Frobenius): the share of the update a rank-r adapter cannot express. */
export function lowRankError(sigmas: readonly number[], rank: number): number {
  const energy = (list: readonly number[]) => list.reduce((s, x) => s + x * x, 0);
  return Math.sqrt(energy(sigmas.slice(rank)) / energy(sigmas));
}

/**
 * Bytes per trainable parameter when training in FP32 with Adam:
 * the weight, its gradient and Adam's two running averages, 4 bytes each.
 */
export const ADAM_FP32_BYTES = 16;
