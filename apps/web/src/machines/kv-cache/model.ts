/**
 * Pure model behind the KV cache machine. No DOM, no React.
 *
 * Every number the figure draws or prints comes from here, and every byte count
 * comes from @glassbox/inference-core's estimateKvCache. Animation time only decides
 * *how many tokens are filed right now*; it never changes a byte count.
 */
import type { KvCacheConfig } from "@glassbox/shared-types";
import { MiB, estimateKvCache, formatBytes, type KvCacheEstimate } from "@glassbox/inference-core";

/** Full-scale settings of the range knob: 1 MiB × 4^k, k = 0..10 (1 MiB … 1 TiB). */
export const RANGES: readonly number[] = Array.from({ length: 11 }, (_, k) => MiB * 4 ** k);

/** Smallest full-scale range that holds `bytes`. Ranges step by ×4, so a full drawer is 25–100% of scale. */
export function rangeIndexFor(bytes: number): number {
  const index = RANGES.findIndex((range) => range >= bytes);
  if (index === -1) throw new RangeError(`${bytes} B is beyond the largest range (${formatBytes(RANGES.at(-1)!)})`);
  return index;
}

/** The figure draws at most this many card-edge lines on the stack. */
export const MOST_MARKS = 48;

/** Tokens between two drawn card edges: the smallest power of two that keeps the count ≤ MOST_MARKS. */
export function tokensPerMark(contextLength: number): number {
  let step = 1;
  while (contextLength / step > MOST_MARKS) step *= 2;
  return step;
}

export type Phase = "empty" | "prefill" | "decode" | "full" | "freed";

/** One instant of the machine: how many tokens of one request are in its cache. */
export interface Fill {
  readonly filed: number;
  readonly phase: Phase;
}

/** Durations (seconds) of the scripted cycle. Presentation only. */
export const CYCLE = {
  empty: 0.8,
  prefill: 0.45,
  decode: 5.2,
  full: 1.6,
  freed: 0.9,
} as const;

export const CYCLE_LENGTH = Object.values(CYCLE).reduce((a, b) => a + b, 0);

/**
 * The scripted request at time t (seconds, looping):
 * empty → prefill files every prompt token at once → decode files one token per step
 * until contextLength → full → the request finishes and its cache is freed.
 *
 * Decode advances in whole tokens: `filed` is always an integer.
 */
export function fillAt(t: number, promptTokens: number, contextLength: number): Fill {
  const prompt = Math.min(promptTokens, contextLength);
  let at = ((t % CYCLE_LENGTH) + CYCLE_LENGTH) % CYCLE_LENGTH;
  if (at < CYCLE.empty) return { filed: 0, phase: "empty" };
  at -= CYCLE.empty;
  if (at < CYCLE.prefill) return { filed: prompt, phase: "prefill" };
  at -= CYCLE.prefill;
  if (at < CYCLE.decode) {
    const generated = Math.floor((at / CYCLE.decode) * (contextLength - prompt + 1));
    return { filed: Math.min(contextLength, prompt + generated), phase: "decode" };
  }
  at -= CYCLE.decode;
  if (at < CYCLE.full) return { filed: contextLength, phase: "full" };
  return { filed: 0, phase: "freed" };
}

/** Everything the figure needs for one configuration (independent of time). */
export interface MachineSpec {
  readonly estimate: KvCacheEstimate;
  /** Index into RANGES chosen so one full request fits. */
  readonly rangeIndex: number;
  readonly rangeBytes: number;
  readonly tokensPerMark: number;
  /** Share of every card that is scale / zero-point metadata (0 for float formats). */
  readonly metadataShare: number;
}

export function machineSpec(config: KvCacheConfig): MachineSpec {
  const estimate = estimateKvCache(config);
  const rangeIndex = rangeIndexFor(estimate.bytesPerRequest);
  return {
    estimate,
    rangeIndex,
    rangeBytes: RANGES[rangeIndex]!,
    tokensPerMark: tokensPerMark(config.contextLength),
    metadataShare: estimate.metadataBytes / estimate.totalBytes,
  };
}

/** Bytes held by one request with `filed` tokens cached. */
export const requestBytes = (spec: MachineSpec, filed: number) => spec.estimate.bytesPerToken * filed;

/** Fraction of the drawer (0–1) the stack occupies: bytes over the knob's full scale. */
export const stackShare = (spec: MachineSpec, filed: number) => requestBytes(spec, filed) / spec.rangeBytes;

const PHASE_WORD: Record<Phase, string> = {
  empty: "waiting",
  prefill: "prefill",
  decode: "decode",
  full: "context full",
  freed: "done · freed",
};

const count = (n: number) => n.toLocaleString("en-US");

/** The card's live readout. Phase word and numbers come from the same Fill. */
export function readoutOf(spec: MachineSpec, fill: Fill): string {
  const { batchSize } = spec.estimate.config;
  const one = requestBytes(spec, fill.filed);
  return `${PHASE_WORD[fill.phase]} · ${count(fill.filed)} tok · ${formatBytes(one)} × ${batchSize} = ${formatBytes(one * batchSize)}`;
}

/* ── Interaction ───────────────────────────────────────────────────── */

/** The Fill for a token count the reader chose by hand. */
export function manualFill(tokens: number, promptTokens: number, contextLength: number): Fill {
  const filed = Math.min(contextLength, Math.max(0, Math.round(tokens)));
  const prompt = Math.min(promptTokens, contextLength);
  const phase: Phase = filed === 0 ? "empty" : filed >= contextLength ? "full" : filed <= prompt ? "prefill" : "decode";
  return { filed, phase };
}

/**
 * A cycle time at which the scripted request holds `filed` tokens, so playback can
 * resume from where the reader left the drawer instead of jumping.
 * Counts below the prompt resume at the start of decode: prefill has no partial state.
 */
export function timeAtFill(filed: number, promptTokens: number, contextLength: number): number {
  const prompt = Math.min(promptTokens, contextLength);
  if (filed <= 0) return 0;
  const decodeStart = CYCLE.empty + CYCLE.prefill;
  if (filed >= contextLength) return decodeStart + CYCLE.decode + 1e-6;
  const generated = Math.max(0, filed - prompt);
  return decodeStart + ((generated + 0.5) / (contextLength - prompt + 1)) * CYCLE.decode;
}

/** A term of the KV formula. The figure and the formula highlight each other through these. */
export type Concept = "pair" | "layers" | "batch" | "tokens" | "heads" | "bytes";

/** A part of the figure the reader can point at. */
export type PartId = "drawer" | "opening" | "stack" | "cards" | "tabs" | "meta" | "follower" | "ruler" | "knob";

export const CONCEPT_OF: Readonly<Record<PartId, Concept | null>> = {
  drawer: "batch",
  opening: "batch",
  stack: "tokens",
  follower: "tokens",
  ruler: "tokens",
  cards: "pair",
  tabs: "heads",
  meta: "bytes",
  knob: null,
};

export interface Tip {
  readonly title: string;
  readonly body: string;
  /** What a click or drag on this part does, if anything. */
  readonly action?: string;
}

/** Tooltip for a part, with numbers from the same spec the figure is drawn from. `index` is the drawer slot. */
export function tipOf(part: PartId, spec: MachineSpec, index = 0): Tip {
  const { config, bytesPerToken, bytesPerRequest } = spec.estimate;
  const { batchSize: B, contextLength: S, numLayers: L, numKvHeads: H, headDim: D } = config;
  const perRequest = formatBytes(bytesPerRequest);
  const range = formatBytes(spec.rangeBytes, 0);
  switch (part) {
    case "drawer": {
      const n = index + 1;
      return index < B
        ? { title: `Request ${n} of ${B}`, body: `Its own drawer: up to ${perRequest} at ${count(S)} tokens.`, action: `Click: batch = ${n}` }
        : { title: `Free slot ${n}`, body: `Batch is ${B}. Each extra request needs another ${perRequest}.`, action: `Click: batch = ${n}` };
    }
    case "opening":
      return { title: "Request 1", body: "Its drawer is the one standing on the bench.", action: "Click: batch = 1" };
    case "stack":
      return { title: "K and V cards filed so far", body: `Each token adds ${formatBytes(bytesPerToken)}. A card edge is drawn every ${count(spec.tokensPerMark)} tokens.`, action: "Drag along the drawer to scrub" };
    case "cards":
      return { title: "The newest token", body: `One K card and one V card, each holding ${L} layers × ${H} KV head${H === 1 ? "" : "s"} × ${D} numbers.`, action: "Click: next attention type" };
    case "tabs":
      return { title: `${H} KV head${H === 1 ? "" : "s"}`, body: "One tab per KV head. Under GQA and MQA several query heads share one.", action: "Click: next attention type" };
    case "meta":
      return { title: "Quantization metadata", body: `${(spec.metadataShare * 100).toFixed(1)}% of each card is scales and zero points, not values.` };
    case "follower":
      return { title: "Follower", body: "Holds the stack upright. Its position on the ruler is this request's bytes.", action: "Drag along the drawer to scrub" };
    case "ruler":
      return { title: `Ruler · full scale ${range}`, body: "32 divisions, a long tick at every quarter of the range." };
    case "knob":
      return { title: `Range knob · ${range}`, body: "Steps ×4 from 1 MiB to 1 TiB and picks the smallest range that fits one full request, so the drawing stays linear." };
  }
}
