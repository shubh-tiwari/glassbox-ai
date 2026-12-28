/**
 * Which tokens may look at which, layer by layer, in a model that reads long texts.
 *
 * Everything on the page follows from one function, `sees`: the looks that must be calculated, the keys and values
 * that must be kept for the next token, and how a fact travels from an early token to the last one.
 */
export type LongPattern = "full" | "window" | "spread" | "mixed";
export type SharedTokens = "none" | "first" | "marks";

export interface LongContextDesign {
  readonly pattern: LongPattern;
  /** How many tokens a window layer sees, the token itself included. */
  readonly window: number;
  /** In a mixed model, every how manieth layer is full. */
  readonly every: number;
  /** Tokens that see everything before them and that everybody after them sees. */
  readonly shared: SharedTokens;
  readonly layers: number;
  readonly length: number;
}

export const FIRST_TOKENS = 4;
export const MARK_EVERY = 16;

export const isFullLayer = (d: LongContextDesign, layer: number): boolean => d.pattern === "full" || (d.pattern === "mixed" && (layer + 1) % d.every === 0);
/** Spread layers look at every 1st, 2nd, 4th, 8th token, and then start again. */
export const strideOf = (d: LongContextDesign, layer: number): number => (d.pattern === "spread" ? 2 ** (layer % 4) : 1);
export const isShared = (d: LongContextDesign, at: number): boolean => (d.shared === "first" ? at < FIRST_TOKENS : d.shared === "marks" && at % MARK_EVERY === 0);

/** May the token at `reader` look at the token at `read` in this layer? Never ahead. */
export function sees(d: LongContextDesign, layer: number, reader: number, read: number): boolean {
  const back = reader - read;
  if (back < 0) return false;
  if (isFullLayer(d, layer)) return true;
  const stride = strideOf(d, layer);
  if (back % stride === 0 && back / stride < d.window) return true;
  return isShared(d, read) || isShared(d, reader);
}

/** Pairs of tokens for which attention is calculated in this layer, for a text of `length` tokens. */
export function looksIn(d: LongContextDesign, layer: number, length = d.length): number {
  let n = 0;
  for (let q = 0; q < length; q++) for (let k = 0; k <= q; k++) if (sees(d, layer, q, k)) n++;
  return n;
}

const perLayer = (d: LongContextDesign, of: (layer: number) => number) => {
  // Layers of the same kind cost the same, so each kind is counted once.
  const known = new Map<string, number>();
  let sum = 0;
  for (let l = 0; l < d.layers; l++) {
    const kind = `${isFullLayer(d, l)} ${strideOf(d, l)}`;
    if (!known.has(kind)) known.set(kind, of(l));
    sum += known.get(kind)!;
  }
  return sum;
};
export const totalLooks = (d: LongContextDesign, length = d.length): number => perLayer(d, (l) => looksIn(d, l, length));
export const fullLooks = (layers: number, length: number): number => (layers * length * (length + 1)) / 2;

/** Which of the tokens so far does any later token still look at? Their keys and values must be kept. */
export function keptIn(d: LongContextDesign, layer: number): boolean[] {
  return Array.from({ length: d.length }, (_, k) => {
    for (let q = d.length; q <= d.length + MARK_EVERY; q++) if (sees(d, layer, q, k)) return true;
    return false;
  });
}
export const totalKept = (d: LongContextDesign): number => perLayer(d, (l) => keptIn(d, l).filter(Boolean).length);

export interface FactTrace {
  /** hops[l][token]: in how few looks the fact got to this token after l layers. Infinity: not there. */
  readonly hops: readonly (readonly number[])[];
  /** from[l][token]: the token it was read from on the shortest way in layer l, or the token itself if it stayed. */
  readonly from: readonly (readonly number[])[];
  /** share[l][token]: how much of the token's numbers stems from the fact, if all visible tokens weigh the same. */
  readonly share: readonly (readonly number[])[];
}

/** Follow one fact through all layers. Half of every token's numbers passes by a layer, half is what it reads. */
export function traceFact(d: LongContextDesign, fact: number): FactTrace {
  const hops: number[][] = [Array.from({ length: d.length }, (_, i) => (i === fact ? 0 : Infinity))];
  const share: number[][] = [Array.from({ length: d.length }, (_, i) => (i === fact ? 1 : 0))];
  const from: number[][] = [];
  for (let l = 0; l < d.layers; l++) {
    const [h, s] = [hops[l]!, share[l]!];
    const [h2, s2, f2]: [number[], number[], number[]] = [[], [], []];
    for (let q = 0; q < d.length; q++) {
      let [best, source, sum, seen] = [h[q]!, q, 0, 0];
      for (let k = 0; k <= q; k++) {
        if (!sees(d, l, q, k)) continue;
        seen++;
        sum += s[k]!;
        if (h[k]! + 1 < best) [best, source] = [h[k]! + 1, k];
      }
      h2.push(best);
      f2.push(source);
      s2.push((s[q]! + sum / seen) / 2);
    }
    hops.push(h2);
    share.push(s2);
    from.push(f2);
  }
  return { hops, from, share };
}

/** The shortest way of the fact to the last token: its place before layer 1, after layer 1, and so on. Or null. */
export function wayToLast(trace: FactTrace): number[] | null {
  let at = trace.hops[0]!.length - 1;
  if (trace.hops.at(-1)![at] === Infinity) return null;
  const way = [at];
  for (let l = trace.from.length - 1; l >= 0; l--) way.unshift((at = trace.from[l]![at]!));
  return way;
}

/** In how many layers does the last token look straight at this one? */
export function directLooks(d: LongContextDesign, read: number): number {
  let n = 0;
  for (let l = 0; l < d.layers; l++) if (sees(d, l, d.length - 1, read)) n++;
  return n;
}
/** The same for the token that has it worst. */
export const fewestDirectLooks = (d: LongContextDesign): number => Math.min(...Array.from({ length: d.length }, (_, k) => directLooks(d, k)));

/** How many of its nearest tokens, itself included, does every layer see without a gap? */
export function nearestSeen(d: LongContextDesign): number {
  const last = d.length - 1;
  let least = d.length;
  for (let l = 0; l < d.layers; l++) {
    let n = 0;
    while (n < d.length && sees(d, l, last, last - n)) n++;
    least = Math.min(least, n);
  }
  return least;
}

/** Bytes of keys and values that one token needs in one layer: 8 heads of 128 numbers, twice, in 16 bits. */
export const LONG_TOKEN_BYTES = 2 * 8 * 128 * 2;
/** Cache of a real-sized model in GiB: some layers keep everything, the others only their window. */
export const longCacheGiB = (length: number, fullLayers: number, windowLayers: number, window: number): number => ((fullLayers * length + windowLayers * Math.min(window, length)) * LONG_TOKEN_BYTES) / 1024 ** 3;
