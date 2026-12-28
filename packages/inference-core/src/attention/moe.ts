import { gaussian, seededRandom } from "../random.js";

/**
 * A mixture-of-experts layer small enough to train in the browser.
 *
 * A token is a point in the plane. It belongs to one of eight kinds, and every kind follows a rule of its own.
 * A linear router scores the experts; the best `active` ones each compute an answer, and the answers are added,
 * weighted by the router's odds among the chosen. Experts are networks with MOE.units tanh units.
 */
export type MoeBalance = "none" | "loss" | "nudge";

export interface MoeDesign {
  readonly experts: number;
  /** Experts used for each token. */
  readonly active: number;
  /** Room at each expert, as a multiple of an even share. Infinity means no limit. */
  readonly room: number;
  readonly balance: MoeBalance;
}

export interface MoeToken {
  readonly x: readonly [number, number];
  readonly y: number;
  readonly kind: number;
}

/** What the layer does with the test tokens at one moment of training. */
export interface MoeSnapshot {
  readonly step: number;
  /** Mean squared error, as a share of what answering the average would give. */
  readonly error: number;
  /** chosen[token]: its experts, best first. */
  readonly chosen: readonly (readonly number[])[];
  /** kept[token][i]: whether that expert still had room. */
  readonly kept: readonly (readonly boolean[])[];
  /** weight[token][i] and said[token][i]: how much that expert counts, and its own answer (0 if it had no room). */
  readonly weight: readonly (readonly number[])[];
  readonly said: readonly (readonly number[])[];
  readonly answers: readonly number[];
  /** Router rows [x weight, y weight, bias], with any nudge included in the bias. */
  readonly router: readonly (readonly [number, number, number])[];
}

export const MOE = { units: 4, steps: 600, batch: 64, test: 96, every: 5, rate: 0.02, lossWeight: 0.3, nudgeRate: 0.02 } as const;

/** Eight kinds of token: where they lie, their rule, and how common they are. Common kinds are far more common, as in text. */
const KINDS: readonly { readonly at: readonly [number, number]; readonly rule: readonly [number, number, number]; readonly share: number }[] = [
  { at: [-0.7, 0.7], rule: [2, -1, 0.8], share: 0.28 },
  { at: [0.05, 0.75], rule: [-2, 1.5, -0.9], share: 0.2 },
  { at: [0.75, 0.6], rule: [1, 2, 0.6], share: 0.14 },
  { at: [-0.75, -0.05], rule: [-1.5, -2, -0.7], share: 0.11 },
  { at: [0, 0.05], rule: [2, 2, 0.9], share: 0.09 },
  { at: [0.75, -0.1], rule: [-2, -1, -0.8], share: 0.07 },
  { at: [-0.4, -0.75], rule: [1.5, -2, 0.7], share: 0.06 },
  { at: [0.4, -0.75], rule: [-1, 2, -0.6], share: 0.05 },
];
export const MOE_KINDS = KINDS.length;

export function moeTokens(count: number, random: () => number): MoeToken[] {
  return Array.from({ length: count }, () => {
    let u = random();
    let kind = 0;
    while (kind < KINDS.length - 1 && u >= KINDS[kind]!.share) u -= KINDS[kind++]!.share;
    const { at, rule } = KINDS[kind]!;
    const [a, b] = [gaussian(random) * 0.11, gaussian(random) * 0.11];
    return { x: [at[0] + a, at[1] + b], y: rule[0] * a + rule[1] * b + rule[2], kind };
  });
}

/** How many tokens one expert may take. */
export const expertRoom = (tokens: number, active: number, experts: number, room: number): number => (room === Infinity ? Infinity : Math.ceil(Number(((tokens * active * room) / experts).toFixed(9))));

/** The `active` highest scores, best first. Ties go to the lower number. */
export const topExperts = (scores: readonly number[], active: number): number[] => scores.map((_, i) => i).sort((a, b) => scores[b]! - scores[a]! || a - b).slice(0, active);

/** First come, first served: a token that finds its expert full is turned away there. */
export function admit(chosen: readonly (readonly number[])[], experts: number, room: number): boolean[][] {
  const load = new Array<number>(experts).fill(0);
  return chosen.map((list) => list.map((e) => load[e]! < room && (load[e]!++, true)));
}

/** Weights in one expert (or in a plain network) with this many units: two inputs, a bias, one output, and an output bias. */
export const unitWeights = (units: number): number => 4 * units + 1;

const expertAnswer = (p: Float64Array, at: number, units: number, x: number, y: number, hidden: Float64Array): number => {
  let sum = p[at + 4 * units]!;
  for (let u = 0; u < units; u++) {
    const o = at + 4 * u;
    hidden[u] = Math.tanh(p[o]! * x + p[o + 1]! * y + p[o + 2]!);
    sum += p[o + 3]! * hidden[u]!;
  }
  return sum;
};
/** Adds the gradient of one expert, for a loss that changes by `back` per unit of its answer. */
const expertBack = (p: Float64Array, g: Float64Array, at: number, units: number, x: number, y: number, hidden: Float64Array, back: number): void => {
  g[at + 4 * units]! += back;
  for (let u = 0; u < units; u++) {
    const o = at + 4 * u;
    const through = back * p[o + 3]! * (1 - hidden[u]! ** 2);
    g[o]! += through * x;
    g[o + 1]! += through * y;
    g[o + 2]! += through;
    g[o + 3]! += back * hidden[u]!;
  }
};

function adam(p: Float64Array, rate: number): (g: Float64Array) => void {
  const [m, v] = [new Float64Array(p.length), new Float64Array(p.length)];
  let t = 0;
  return (g) => {
    t++;
    for (let i = 0; i < p.length; i++) {
      m[i] = 0.9 * m[i]! + 0.1 * g[i]!;
      v[i] = 0.99 * v[i]! + 0.01 * g[i]! ** 2;
      p[i]! -= (rate * (m[i]! / (1 - 0.9 ** t))) / (Math.sqrt(v[i]! / (1 - 0.99 ** t)) + 1e-8);
    }
  };
}

const spread = (tokens: readonly MoeToken[]) => {
  const mean = tokens.reduce((s, t) => s + t.y, 0) / tokens.length;
  return tokens.reduce((s, t) => s + (t.y - mean) ** 2, 0) / tokens.length;
};

export const moeTestTokens = (): MoeToken[] => moeTokens(MOE.test, seededRandom(99));

export function trainMoe(design: MoeDesign, seed: number): readonly MoeSnapshot[] {
  const { experts, active } = design;
  const size = unitWeights(MOE.units);
  const random = seededRandom(seed);
  // Router rows first (x, y, bias), then the experts.
  const p = Float64Array.from({ length: experts * (3 + size) }, () => gaussian(random) * 0.5);
  const nudge = new Float64Array(experts);
  const hidden = Array.from({ length: active }, () => new Float64Array(MOE.units));
  const update = adam(p, MOE.rate);
  const test = moeTestTokens();
  const scale = spread(test);
  const scores = (x: readonly [number, number], extra: boolean) => Array.from({ length: experts }, (_, e) => p[3 * e]! * x[0] + p[3 * e + 1]! * x[1] + p[3 * e + 2]! + (extra ? nudge[e]! : 0));
  /** Odds among the chosen. The nudge changes who is chosen, not how much each answer counts. */
  const odds = (s: readonly number[], chosen: readonly number[]) => {
    const top = Math.max(...chosen.map((e) => s[e]!));
    const w = chosen.map((e) => Math.exp(s[e]! - top));
    const sum = w.reduce((a, b) => a + b, 0);
    return w.map((v) => v / sum);
  };
  const route = (tokens: readonly MoeToken[]) => {
    const chosen = tokens.map((t) => topExperts(scores(t.x, true), active));
    return { chosen, kept: admit(chosen, experts, expertRoom(tokens.length, active, experts, design.room)) };
  };
  const look = (step: number): MoeSnapshot => {
    const { chosen, kept } = route(test);
    const weight = test.map((t, i) => odds(scores(t.x, false), chosen[i]!));
    const said = test.map((t, i) => chosen[i]!.map((e, k) => (kept[i]![k] ? expertAnswer(p, experts * 3 + e * size, MOE.units, t.x[0], t.x[1], hidden[k]!) : 0)));
    const answers = said.map((list, i) => list.reduce((sum, v, k) => sum + weight[i]![k]! * v, 0));
    const error = test.reduce((s, t, i) => s + (answers[i]! - t.y) ** 2, 0) / test.length / scale;
    return { step, error, chosen, kept, weight, said, answers, router: Array.from({ length: experts }, (_, e) => [p[3 * e]!, p[3 * e + 1]!, p[3 * e + 2]! + nudge[e]!] as const) };
  };

  const shots = [look(0)];
  const g = new Float64Array(p.length);
  for (let step = 1; step <= MOE.steps; step++) {
    const batch = moeTokens(MOE.batch, random);
    const { chosen, kept } = route(batch);
    const load = new Array<number>(experts).fill(0);
    for (const list of chosen) for (const e of list) load[e]!++;
    g.fill(0);
    batch.forEach((t, i) => {
      const s = scores(t.x, false);
      const w = odds(s, chosen[i]!);
      const said = chosen[i]!.map((e, k) => (kept[i]![k] ? expertAnswer(p, experts * 3 + e * size, MOE.units, t.x[0], t.x[1], hidden[k]!) : 0));
      const answer = said.reduce((sum, v, k) => sum + w[k]! * v, 0);
      const back = (answer - t.y) / batch.length;
      const rowBack = new Array<number>(experts).fill(0);
      chosen[i]!.forEach((e, k) => {
        if (kept[i]![k]) expertBack(p, g, experts * 3 + e * size, MOE.units, t.x[0], t.x[1], hidden[k]!, back * w[k]!);
        rowBack[e]! += back * w[k]! * (said[k]! - answer);
      });
      if (design.balance === "loss") {
        // Extra loss: experts × Σ (share of tokens sent) × (mean odds over all experts).
        const all = odds(s, s.map((_, e) => e));
        const cost = load.map((n) => (MOE.lossWeight * experts * n) / (batch.length * active) / batch.length);
        const mean = all.reduce((sum, o, e) => sum + o * cost[e]!, 0);
        all.forEach((o, e) => (rowBack[e]! += o * (cost[e]! - mean)));
      }
      rowBack.forEach((b, e) => {
        g[3 * e]! += b * t.x[0];
        g[3 * e + 1]! += b * t.x[1];
        g[3 * e + 2]! += b;
      });
    });
    update(g);
    if (design.balance === "nudge") {
      const even = (batch.length * active) / experts;
      load.forEach((n, e) => (nudge[e]! += MOE.nudgeRate * Math.sign(even - n)));
    }
    if (step % MOE.every === 0) shots.push(look(step));
  }
  return shots;
}

/** An ordinary network with this many units, trained on the same tokens. Every unit works on every token. */
export function trainPlain(units: number, seed: number): readonly { readonly step: number; readonly error: number }[] {
  const random = seededRandom(seed);
  const p = Float64Array.from({ length: unitWeights(units) }, () => gaussian(random) * 0.5);
  const hidden = new Float64Array(units);
  const update = adam(p, MOE.rate);
  const test = moeTestTokens();
  const scale = spread(test);
  const look = (step: number) => ({ step, error: test.reduce((s, t) => s + (expertAnswer(p, 0, units, t.x[0], t.x[1], hidden) - t.y) ** 2, 0) / test.length / scale });
  const shots = [look(0)];
  const g = new Float64Array(p.length);
  for (let step = 1; step <= MOE.steps; step++) {
    g.fill(0);
    for (const t of moeTokens(MOE.batch, random)) expertBack(p, g, 0, units, t.x[0], t.x[1], hidden, (expertAnswer(p, 0, units, t.x[0], t.x[1], hidden) - t.y) / MOE.batch);
    update(g);
    if (step % MOE.every === 0) shots.push(look(step));
  }
  return shots;
}

export interface MoeLoad {
  /** Tokens the router sent to each expert. */
  readonly sent: readonly number[];
  /** Tokens each expert had room for. */
  readonly taken: readonly number[];
  /** Share of all requests to experts that were turned away. */
  readonly dropped: number;
  /** The busiest expert's work, as a multiple of an even share. Everyone waits for it. */
  readonly busiest: number;
}

export function moeLoad(shot: Pick<MoeSnapshot, "chosen" | "kept">, experts: number): MoeLoad {
  const [sent, taken] = [new Array<number>(experts).fill(0), new Array<number>(experts).fill(0)];
  shot.chosen.forEach((list, i) => list.forEach((e, k) => (sent[e]!++, shot.kept[i]![k] && taken[e]!++)));
  const asked = sent.reduce((a, b) => a + b, 0);
  return { sent, taken, dropped: 1 - taken.reduce((a, b) => a + b, 0) / asked, busiest: Math.max(...taken) / (asked / experts) };
}
