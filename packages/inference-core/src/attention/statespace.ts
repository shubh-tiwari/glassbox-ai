/**
 * State space models: read a text one token at a time into a state of fixed size.
 *
 * Every cell keeps part of its old value and takes in part of the new token:
 *   h = keep · h + (1 − keep) · (B · x),   keep = e^(−attention paid / speed of the cell)
 * The state, the parallel way to calculate it and the readout are exact. The weights B are random, not trained, and
 * which tokens matter is given. The readout is the best one that is linear, worked out from the weights.
 */
import { gaussian, seededRandom } from "../random.js";

export type StateSpeeds = "same" | "spread";
export interface StateDesign {
  readonly cells: number;
  /** After this many tokens, the slowest cell has kept 37% of its value. */
  readonly slowest: number;
  readonly speeds: StateSpeeds;
  /** Share of the cells that choose: they hardly react to filler. The others take in every token alike. */
  readonly choosy: number;
  /** One layer more, with full attention. */
  readonly attention: boolean;
}
export interface StateText {
  readonly length: number;
  readonly facts: number;
}

/** Tokens 0 to 7 are the values a fact can have, the others are filler words. */
export const FACT_VALUES = 8;
export const FILLER_WORDS = 12;
/** How much of the normal attention a cell that chooses pays to filler. */
export const FILLER_STEP = 0.01;
/** The state is read with 8 bits per number: values from −4 to 4 in steps of 1/32. */
export const STATE_STEP = 1 / 32;
/** Numbers that an attention layer keeps for each token: a key and a value of 16 numbers. */
export const ATTENTION_NUMBERS = 32;

export interface StateCell {
  readonly speed: number;
  readonly choosy: boolean;
}
/** The cells: first the ones that take in everything, then the ones that choose. Each group has its own range of speeds. */
export function stateCells({ cells, slowest, speeds, choosy }: Pick<StateDesign, "cells" | "slowest" | "speeds" | "choosy">): StateCell[] {
  const picky = Math.round(cells * choosy);
  const group = (n: number, isPicky: boolean) => Array.from({ length: n }, (_, i) => ({ speed: speeds === "same" || n === 1 ? slowest : slowest ** (i / (n - 1)), choosy: isPicky }));
  return [...group(cells - picky, false), ...group(picky, true)];
}
/** What a cell keeps of its old value while it reads a token. This is the selection: it depends on the token itself. */
export const keepOf = (cell: StateCell, isFact: boolean): number => Math.exp(-(isFact || !cell.choosy ? 1 : FILLER_STEP) / cell.speed);

/** Where the facts stand: evenly spread, the first one near the start, never the last token. */
export function factPlaces({ length, facts }: StateText): number[] {
  return Array.from({ length: facts }, (_, j) => Math.floor(((j + 0.25) * length) / facts));
}

const weights = new Map<number, readonly (readonly number[])[]>();
/** B · x for every token of the vocabulary: one number per cell. */
export function inputWeights(cells: number): readonly (readonly number[])[] {
  let w = weights.get(cells);
  if (!w) {
    const random = seededRandom(17 + cells);
    w = Array.from({ length: FACT_VALUES + FILLER_WORDS }, () => Array.from({ length: cells }, () => gaussian(random)));
    weights.set(cells, w);
  }
  return w;
}

export function sampleTokens(text: StateText, random: () => number): number[] {
  const places = new Set(factPlaces(text));
  return Array.from({ length: text.length }, (_, t) => (places.has(t) ? Math.floor(random() * FACT_VALUES) : FACT_VALUES + Math.floor(random() * FILLER_WORDS)));
}

/** The state after every token: states[t][cell]. */
export function readText(tokens: readonly number[], design: StateDesign): number[][] {
  const cells = stateCells(design);
  const w = inputWeights(design.cells);
  let h = cells.map(() => 0);
  return tokens.map((token) => {
    h = h.map((v, i) => {
      const keep = keepOf(cells[i]!, token < FACT_VALUES);
      return keep * v + (1 - keep) * w[token]![i]!;
    });
    return h;
  });
}

/** What reading a stretch of text does to one cell: h becomes keep · h + add. */
export interface Stretch {
  readonly keep: number;
  readonly add: number;
}
/** Two stretches, one after the other, are one stretch. The order of joining does not matter, so many can be joined at once. */
export const joinStretches = (first: Stretch, second: Stretch): Stretch => ({ keep: first.keep * second.keep, add: first.add * second.keep + second.add });
export function tokenStretch(token: number, cell: number, design: StateDesign): Stretch {
  const keep = keepOf(stateCells(design)[cell]!, token < FACT_VALUES);
  return { keep, add: (1 - keep) * inputWeights(design.cells)[token]![cell]! };
}
/** All prefixes in rounds: in round r, every place joins the stretch that ends 2^r places before it. */
export function parallelRounds(stretches: readonly Stretch[]): Stretch[][] {
  const rounds = [[...stretches]];
  for (let gap = 1; gap < stretches.length; gap *= 2) {
    const last = rounds.at(-1)!;
    rounds.push(last.map((s, i) => (i >= gap ? joinStretches(last[i - gap]!, s) : s)));
  }
  return rounds;
}

/** With which weight does each token stand in the final state? influence[t][cell]. Exact, and the same for every text of this layout. */
export function influences(text: StateText, design: StateDesign, until = text.length): number[][] {
  const cells = stateCells(design);
  const places = new Set(factPlaces(text));
  const after = cells.map(() => 1);
  const out: number[][] = [];
  for (let t = until - 1; t >= 0; t--) {
    out[t] = cells.map((cell, i) => {
      const keep = keepOf(cell, places.has(t));
      const share = (1 - keep) * after[i]!;
      after[i]! *= keep;
      return share;
    });
  }
  return out;
}

/** Solve A · X = B for a symmetric positive A (Cholesky). B is a list of right sides. */
function solve(a: readonly (readonly number[])[], rights: readonly (readonly number[])[]): number[][] {
  const n = a.length;
  const l = a.map((row) => [...row]);
  for (let j = 0; j < n; j++) {
    for (let k = 0; k < j; k++) for (let i = j; i < n; i++) l[i]![j]! -= l[i]![k]! * l[j]![k]!;
    const d = Math.sqrt(Math.max(l[j]![j]!, 1e-18));
    for (let i = j; i < n; i++) l[i]![j]! /= d;
  }
  return rights.map((right) => {
    const x = [...right];
    for (let i = 0; i < n; i++) {
      for (let k = 0; k < i; k++) x[i]! -= l[i]![k]! * x[k]!;
      x[i]! /= l[i]![i]!;
    }
    for (let i = n - 1; i >= 0; i--) {
      for (let k = i + 1; k < n; k++) x[i]! -= l[k]![i]! * x[k]!;
      x[i]! /= l[i]![i]!;
    }
    return x;
  });
}

export interface Readout {
  readonly mean: readonly number[];
  /** For each question (the facts in order, then the last word): one row of weights per possible answer. */
  readonly questions: readonly { readonly place: number; readonly first: number; readonly rows: readonly (readonly number[])[] }[];
}
/** The best linear readout for a layout: least squares over all texts it could be, worked out exactly. */
export function bestReadout(text: StateText, design: StateDesign): Readout {
  const n = design.cells;
  const w = inputWeights(n);
  const kinds = [w.slice(0, FACT_VALUES), w.slice(FACT_VALUES)].map((rows) => {
    const mean = rows[0]!.map((_, i) => rows.reduce((s, r) => s + r[i]!, 0) / rows.length);
    const apart = rows.map((r) => r.map((v, i) => v - mean[i]!));
    const spread = mean.map((_, i) => mean.map((__, j) => apart.reduce((s, r) => s + r[i]! * r[j]!, 0) / rows.length));
    return { mean, apart, spread };
  });
  const share = influences(text, design);
  const places = factPlaces(text);
  const isFact = new Set(places);
  const mean = Array.from({ length: n }, () => 0);
  // How strongly each pair of cells moves together, over all tokens of one kind.
  const together = [0, 1].map(() => Array.from({ length: n }, () => Array.from({ length: n }, () => 0)));
  share.forEach((c, t) => {
    const kind = isFact.has(t) ? 0 : 1;
    for (let i = 0; i < n; i++) {
      mean[i]! += c[i]! * kinds[kind]!.mean[i]!;
      const row = together[kind]![i]!;
      for (let j = 0; j <= i; j++) row[j]! += c[i]! * c[j]!;
    }
  });
  const noise = STATE_STEP ** 2 / 12;
  const spread = Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (__, j) => {
      const [a, b] = i > j ? [i, j] : [j, i];
      return together[0]![a]![b]! * kinds[0]!.spread[a]![b]! + together[1]![a]![b]! * kinds[1]!.spread[a]![b]! + (i === j ? noise : 0);
    }),
  );
  const asked = [...places.map((place) => ({ place, first: 0, kind: 0 })), { place: text.length - 1, first: FACT_VALUES, kind: 1 }];
  const rights = asked.flatMap(({ place, kind }) => kinds[kind]!.apart.map((r) => r.map((v, i) => v * share[place]![i]!)));
  const rows = solve(spread, rights);
  let at = 0;
  return { mean, questions: asked.map(({ place, first, kind }) => ({ place, first, rows: rows.slice(at, (at += kinds[kind]!.apart.length)) })) };
}

/** What the readout says to each question, from the final state. */
export function answersFrom(state: readonly number[], readout: Readout): number[] {
  const h = state.map((v, i) => Math.max(-4, Math.min(4, Math.round(v / STATE_STEP) * STATE_STEP)) - readout.mean[i]!);
  return readout.questions.map(({ first, rows }) => {
    let best = 0;
    let top = -Infinity;
    rows.forEach((r, k) => {
      const score = r.reduce((s, v, i) => s + v * h[i]!, 0);
      if (score > top) [top, best] = [score, k];
    });
    return first + best;
  });
}

export interface StateScore {
  /** Share of right answers for each fact, the oldest first. */
  readonly facts: readonly number[];
  readonly mean: number;
  readonly lastWord: number;
}
/** Try new texts. An attention layer can look straight at every token, so it finds all of them. */
export function scoreState(text: StateText, design: StateDesign, tries = 200, seed = 3): StateScore {
  if (design.attention) return { facts: factPlaces(text).map(() => 1), mean: 1, lastWord: 1 };
  const random = seededRandom(seed);
  const readout = bestReadout(text, design);
  const cells = stateCells(design);
  const w = inputWeights(design.cells);
  const keeps = [true, false].map((isFact) => cells.map((cell) => keepOf(cell, isFact)));
  const right = readout.questions.map(() => 0);
  for (let k = 0; k < tries; k++) {
    const tokens = sampleTokens(text, random);
    const h = cells.map(() => 0);
    for (const token of tokens) {
      const keep = keeps[token < FACT_VALUES ? 0 : 1]!;
      const x = w[token]!;
      for (let i = 0; i < h.length; i++) h[i] = keep[i]! * h[i]! + (1 - keep[i]!) * x[i]!;
    }
    answersFrom(h, readout).forEach((a, q) => (right[q]! += a === tokens[readout.questions[q]!.place] ? 1 / tries : 0));
  }
  const facts = right.slice(0, -1);
  return { facts, mean: facts.reduce((s, v) => s + v, 0) / facts.length, lastWord: right.at(-1)! };
}

/** Numbers to keep while writing on. */
export const numbersKept = (length: number, design: StateDesign): number => design.cells + (design.attention ? ATTENTION_NUMBERS * length : 0);

/** MiB of state in a real model: 16-bit numbers for every channel of every layer. The length of the text does not matter. */
export const realStateMiB = (layers: number, channels: number, perChannel: number): number => (layers * channels * perChannel * 2) / 1024 ** 2;

/** The part of the state that comes from one token, after every token: own[t][cell]. */
export function tokenTrace(tokens: readonly number[], design: StateDesign, followed: number): number[][] {
  const cells = stateCells(design);
  const w = inputWeights(design.cells);
  let own = cells.map(() => 0);
  return tokens.map((token, t) => {
    if (t >= followed) own = own.map((v, i) => (t === followed ? (1 - keepOf(cells[i]!, token < FACT_VALUES)) * w[token]![i]! : v * keepOf(cells[i]!, token < FACT_VALUES)));
    return own;
  });
}

export interface StateVerdict {
  readonly facts: number;
  readonly oldest: number;
  readonly lastWord: number;
  readonly kept: number;
}
export const STATE_TEST: StateText = { length: 256, facts: 4 };
export function judgeState(design: StateDesign, seed = 3): StateVerdict {
  const s = scoreState(STATE_TEST, design, 400, seed);
  return { facts: s.mean, oldest: s.facts[0]!, lastWord: s.lastWord, kept: numbersKept(STATE_TEST.length, design) };
}
export const statePasses = (v: StateVerdict): boolean => v.facts >= 0.86 && v.oldest >= 0.8 && v.lastWord >= 0.9 && v.kept <= 64;
