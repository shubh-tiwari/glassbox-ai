import { seededRandom } from "../random.js";

/**
 * Speculative decoding: a small model guesses a few tokens, the large model checks them all in one pass.
 *
 * Both models are tiny but real. They count which word follows which in a short text and mix three kinds of
 * odds: after the last two words, after the last word, and overall. The large model leans on the longest
 * context, the smaller ones on less. The timings are assumed round numbers, see `SPEC_COST`.
 */
export type SpecText = "config" | "story";
export type SpecDraft = "tiny" | "small" | "medium";

/** Shares of the two-word, one-word and overall odds. */
type Mix = readonly [number, number, number];

export const SPEC_TEXTS: Readonly<Record<SpecText, string>> = {
  config: `begin host alpha port 80 user web retry 3 end begin host beta port 80 user web retry 5 end begin host gamma port 443 user web retry 3 end
    begin host alpha port 443 user admin retry 3 end begin host beta port 80 user web retry 3 end begin host gamma port 80 user web retry 3 end`,
  story: `the old fox slept under the bridge . a child saw the fox and ran home . the river was cold and the bridge was old .
    a storm came over the river . the child slept while the storm sang . the fox saw a light under the old house .
    home was cold . a light came over the bridge and the river sang . the house was old and the child was home .`,
};

export const SPEC_MIX: Readonly<Record<SpecDraft | "large", Mix>> = {
  large: [0.9, 0.08, 0.02],
  medium: [0.5, 0.45, 0.05],
  small: [0, 0.93, 0.07],
  tiny: [0, 0.4, 0.6],
};

/** Assumed timings, in milliseconds. A pass takes as long as the slower of two jobs: reading the weights, or doing the maths for every token. */
export const SPEC_COST = {
  /** Reading the large model's weights from memory, however many tokens are in the pass. */
  read: 30,
  /** Maths for one token of one request. */
  token: 0.3,
  /** The size of each draft model, as a share of the large one. */
  size: { tiny: 0.02, small: 0.08, medium: 0.2 },
} as const satisfies { read: number; token: number; size: Record<SpecDraft, number> };

export interface SpecModels {
  readonly words: readonly string[];
  /** Odds of every word after the last two tokens. */
  readonly odds: (model: SpecDraft | "large", before: number, last: number) => readonly number[];
  /** The last token of the text: generation starts after it. */
  readonly start: number;
}

/** Counts the text once and answers for all four models. The text is read as a loop, so every pair has a successor. */
export function specModels(text: SpecText): SpecModels {
  const tokens = SPEC_TEXTS[text].split(/\s+/);
  const words = [...new Set(tokens)];
  const ids = tokens.map((t) => words.indexOf(t));
  const V = words.length;
  const counts = new Map<string, number[]>();
  const add = (key: string, next: number) => {
    const row = counts.get(key) ?? Array.from({ length: V }, () => 0);
    row[next]!++;
    counts.set(key, row);
  };
  ids.forEach((id, i) => {
    const last = ids.at(i - 1)!;
    add("", id);
    add(`${last}`, id);
    add(`${ids.at(i - 2)!},${last}`, id);
  });
  const share = (key: string) => {
    const row = counts.get(key);
    const sum = row?.reduce((a, b) => a + b, 0) ?? 0;
    return row?.map((c) => c / sum);
  };
  const memo = new Map<string, readonly number[]>();
  const odds = (model: SpecDraft | "large", before: number, last: number) => {
    const key = `${model}/${before},${last}`;
    const known = memo.get(key);
    if (known) return known;
    const parts = [share(`${before},${last}`), share(`${last}`), share("")];
    // A pair the text never contains has no two-word odds: the other two share its weight.
    const total = SPEC_MIX[model].reduce((sum, w, i) => sum + (parts[i] ? w : 0), 0);
    const row = Array.from({ length: V }, (_, j) => SPEC_MIX[model].reduce((sum, w, i) => sum + (w * (parts[i]?.[j] ?? 0)) / total, 0));
    memo.set(key, row);
    return row;
  };
  return { words, odds, start: ids.at(-1)! };
}

/** How often a guess survives: the overlap of the two sets of odds. */
export const specOverlap = (large: readonly number[], draft: readonly number[]): number => large.reduce((sum, p, i) => sum + Math.min(p, draft[i]!), 0);

/** Where the next token is drawn from after a rejection: what the draft gave too little of. */
export function specLeftover(large: readonly number[], draft: readonly number[]): readonly number[] {
  const gap = large.map((p, i) => Math.max(0, p - draft[i]!));
  const sum = gap.reduce((a, b) => a + b, 0);
  return sum > 0 ? gap.map((g) => g / sum) : large;
}

/** The first index whose running total passes u, for u from 0 to 1. */
export function specDraw(odds: readonly number[], u: number): number {
  let sum = 0;
  let last = 0;
  for (let i = 0; i < odds.length; i++) {
    if (odds[i]! <= 0) continue;
    sum += odds[i]!;
    last = i;
    if (u < sum) return i;
  }
  return last;
}

export interface SpecGuess {
  readonly token: number;
  /** The two tokens before it. */
  readonly context: readonly [number, number];
  /** The draft model's odds for its own guess, and the large model's. */
  readonly draft: number;
  readonly large: number;
  /** min(1, large ÷ draft). */
  readonly chance: number;
  /** The random number it had to stay under. Null when an earlier guess had already failed. */
  readonly roll: number | null;
  readonly kept: boolean;
}

export interface SpecRound {
  readonly guesses: readonly SpecGuess[];
  readonly kept: number;
  /** The large model's own token: a correction after a rejection, or a bonus when every guess passed. */
  readonly own: number;
  readonly ownContext: readonly [number, number];
}

/** One round: k guesses, one check. Adds between 1 and k + 1 tokens. */
export function specRound(models: SpecModels, draft: SpecDraft, k: number, context: readonly [number, number], random: () => number): SpecRound {
  let [before, last] = context;
  const drafted = Array.from({ length: k }, () => {
    const at = [before, last] as const;
    const odds = models.odds(draft, before, last);
    const token = specDraw(odds, random());
    [before, last] = [last, token];
    return { token, at, odds };
  });
  const guesses: SpecGuess[] = [];
  let failed: number | null = null;
  drafted.forEach(({ token, at, odds }, i) => {
    const large = models.odds("large", at[0], at[1])[token]!;
    const chance = Math.min(1, large / odds[token]!);
    const roll: number | null = failed === null ? random() : null;
    const kept: boolean = roll !== null && roll < chance;
    if (roll !== null && !kept) failed = i;
    guesses.push({ token, context: at, draft: odds[token]!, large, chance, roll, kept });
  });
  const kept = failed ?? k;
  const ownContext: readonly [number, number] = failed === null ? [before, last] : drafted[failed]!.at;
  const p = models.odds("large", ownContext[0], ownContext[1]);
  const own = specDraw(failed === null ? p : specLeftover(p, drafted[failed]!.odds), random());
  return { guesses, kept, own, ownContext };
}

/** Rounds until at least `tokens` tokens are written. With k = 0 every round is one ordinary pass. */
export function specGenerate(models: SpecModels, draft: SpecDraft, k: number, tokens: number, seed: number): readonly SpecRound[] {
  const random = seededRandom(seed);
  const rounds: SpecRound[] = [];
  let context: readonly [number, number] = [models.start, models.start];
  for (let written = 0; written < tokens; ) {
    const round = specRound(models, draft, k, context, random);
    rounds.push(round);
    context = [round.kept ? round.guesses[round.kept - 1]!.token : context[1], round.own];
    written += round.kept + 1;
  }
  return rounds;
}

/** Average tokens per round when each guess survives with the same chance: 1 + a + a² + … + aᵏ. */
export const specTokensPerRound = (accept: number, k: number): number => (accept >= 1 ? k + 1 : (1 - accept ** (k + 1)) / (1 - accept));

export interface SpecSurvey {
  /** Tokens per round, measured over a long run, for k = 0, 1, 2, … */
  readonly perRound: readonly number[];
  /** How often one guess survives, over the contexts the large model actually visits. */
  readonly accept: number;
}

/** A long run for every number of guesses up to `most`. */
export function specSurvey(models: SpecModels, draft: SpecDraft, most: number, rounds = 8000): SpecSurvey {
  let accept = 0;
  const perRound = Array.from({ length: most + 1 }, (_, k) => {
    const random = seededRandom(100 + k);
    let context: readonly [number, number] = [models.start, models.start];
    let written = 0;
    for (let i = 0; i < rounds; i++) {
      if (k === 0) accept += specOverlap(models.odds("large", ...context), models.odds(draft, ...context)) / rounds;
      const round = specRound(models, draft, k, context, random);
      context = [round.kept ? round.guesses[round.kept - 1]!.token : context[1], round.own];
      written += round.kept + 1;
    }
    return written / rounds;
  });
  return { perRound, accept };
}

/** Milliseconds for one pass over `tokens` tokens of each of `requests` requests, by a model `size` times the large one. */
export const specPassTime = (requests: number, tokens: number, size = 1): number => size * Math.max(SPEC_COST.read, SPEC_COST.token * requests * tokens);

/** Milliseconds for one round: k draft passes, then one check of k guesses plus the token before them. */
export const specRoundTime = (draft: SpecDraft, k: number, requests: number): number => k * specPassTime(requests, 1, SPEC_COST.size[draft]) + specPassTime(requests, k + 1);

/** How many times faster than writing one token per pass. */
export const specSpeedup = (survey: SpecSurvey, draft: SpecDraft, k: number, requests: number): number => (survey.perRound[k]! * specPassTime(requests, 1)) / specRoundTime(draft, k, requests);

/** How many guesses still fit in the time it takes to read the weights. More would make every request in the pass wait. */
export const specRoom = (requests: number): number => Math.max(0, Math.floor(SPEC_COST.read / SPEC_COST.token / requests + 1e-9) - 1);

/** The odds of the first token of a round, added up case by case: kept guesses, and tokens redrawn after a rejection. */
export function specOutcome(large: readonly number[], draft: readonly number[]): { readonly kept: readonly number[]; readonly redrawn: readonly number[] } {
  const rejected = 1 - specOverlap(large, draft);
  // The leftover odds only matter when something can be rejected at all.
  const leftover = specLeftover(large, draft);
  return { kept: large.map((p, i) => Math.min(p, draft[i]!)), redrawn: leftover.map((x) => x * rejected) };
}
