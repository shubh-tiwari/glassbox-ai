import { gaussian, seededRandom } from "../random.js";

/**
 * A year of changes through an eval pipeline: offline gate, canary, full release, monitoring.
 *
 * Each change alters the product's true quality a little, up or down. Nobody sees the true change;
 * every stage sees a noisy measurement of it. Quality is the share of good answers, and changes add up
 * in log-odds, so the same change matters less near 100%. All rates below are assumed round numbers.
 */
export const RELEASES = {
  count: 60,
  startQuality: 0.7,
  /** Shares of changes that help and that hurt; the rest change almost nothing. */
  helps: 0.4,
  hurts: 0.3,
  /** Size of the change, in log-odds. */
  help: [0.02, 0.14],
  hurt: [0.03, 0.5],
  neutral: 0.02,
  /** Share of harmful changes whose harm the test tasks do not cover. */
  blindFixed: 0.4,
  blindFresh: 0.1,
  /** How alike two versions do on the same task, 0 to 1. */
  taskMatch: 0.7,
  /** Judge: share of verdicts that are right, dollars and minutes of a person's time for each. */
  judge: {
    quick: { accuracy: 0.75, dollars: 0.002, minutes: 0 },
    tuned: { accuracy: 0.92, dollars: 0.01, minutes: 0 },
    people: { accuracy: 0.97, dollars: 1.5, minutes: 2 },
  },
  /** Dollars to run one test task once. */
  taskDollars: 0.03,
  canaryShare: 0.05,
  canaryDays: 2,
  canaryGraded: 3000,
  monitorGraded: 6000,
  monitorDays: 1,
  /** Without monitoring, users complain about drops of at least this many points, after this many days. */
  complaintDrop: 0.03,
  complaintDays: 14,
  /** z-score at which a difference counts as clear. */
  clear: 1.645,
  /** Monitoring rolls back at this many standard errors below the last version. */
  alarm: 2,
} as const;

export type JudgeKind = keyof typeof RELEASES.judge;
/** none: ship everything. notWorse: block a clear drop. higher: block any drop in the score. better: ship only a clear gain. */
export type GateRule = "none" | "notWorse" | "higher" | "better";

export interface PipelineDesign {
  readonly tasks: number;
  readonly judge: JudgeKind;
  readonly gate: GateRule;
  /** Compare both versions on the same tasks. */
  readonly paired: boolean;
  /** Keep adding failures from production to the test tasks. */
  readonly fresh: boolean;
  readonly canary: boolean;
  readonly monitoring: boolean;
  /** Changes shipped together in one release; must divide RELEASES.count. */
  readonly bundle: number;
}

export type ReleaseFate = "live" | "blocked" | "canary" | "rolledBack";
/** One change, with the fate of the release it was in. */
export interface Release {
  /** True change in log-odds. */
  readonly change: number;
  readonly kind: "helps" | "hurts" | "neutral";
  /** Harmful in a way the test tasks do not cover. */
  readonly blind: boolean;
  readonly fate: ReleaseFate;
  /** Difference the offline eval measured, in points of the judge's score; null without a gate. */
  readonly measured: number | null;
}
export interface History {
  readonly releases: readonly Release[];
  /** quality[i]: share of good answers after change i; quality[0] is the start. */
  readonly quality: readonly number[];
}

const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));
export const logOdds = (p: number) => Math.log(p / (1 - p));

/** What a judge with this accuracy reports when the true share of good answers is p. */
export const judged = (p: number, accuracy: number): number => accuracy * p + (1 - accuracy) * (1 - p);

/** Expected difference in judged score and its standard error, for n graded answers per version. */
export function comparison(before: number, after: number, n: number, accuracy: number, match: number): { readonly difference: number; readonly error: number } {
  const [a, b] = [judged(before, accuracy), judged(after, accuracy)];
  // A judge's mistakes are independent, so only the true answers match between versions.
  const covariance = match * (2 * accuracy - 1) ** 2 * Math.sqrt(before * (1 - before) * after * (1 - after));
  return { difference: b - a, error: Math.sqrt((a * (1 - a) + b * (1 - b) - 2 * covariance) / n) };
}

export function simulateReleases(design: PipelineDesign, seed: number): History {
  const R = RELEASES;
  const accuracy = R.judge[design.judge].accuracy;
  let level = logOdds(R.startQuality);
  const quality: number[] = [R.startQuality];
  const changes = Array.from({ length: R.count }, (_, i) => {
    const random = seededRandom(seed * 7919 + i);
    // The same draws for every design, so designs can be compared fairly.
    const [kindDraw, size, blindDraw] = [random(), random(), random()];
    const [nChange, nOffline, nCanary, nMonitor] = [gaussian(random), gaussian(random), gaussian(random), gaussian(random)];
    const kind: Release["kind"] = kindDraw < R.helps ? "helps" : kindDraw < R.helps + R.hurts ? "hurts" : "neutral";
    const within = ([low, high]: readonly [number, number]) => low + size * (high - low);
    const change = kind === "helps" ? within(R.help) : kind === "hurts" ? -within(R.hurt) : R.neutral * nChange;
    return { kind, change, blind: kind === "hurts" && blindDraw < (design.fresh ? R.blindFresh : R.blindFixed), nOffline, nCanary, nMonitor };
  });
  const releases: Release[] = [];
  for (let start = 0; start < R.count; start += design.bundle) {
    const group = changes.slice(start, start + design.bundle);
    const { nOffline, nCanary, nMonitor } = group[0]!;
    const total = group.reduce((sum, c) => sum + c.change, 0);
    const visible = group.reduce((sum, c) => sum + (c.blind ? 0 : c.change), 0);
    const before = sigmoid(level);
    const after = sigmoid(level + total);
    let measured: number | null = null;
    const decide = (): ReleaseFate => {
      if (design.gate !== "none") {
        const { difference, error } = comparison(before, sigmoid(level + visible), design.tasks, accuracy, design.paired ? R.taskMatch : 0);
        measured = difference + error * nOffline;
        if (measured / error < { notWorse: -R.clear, higher: 0, better: R.clear }[design.gate]) return "blocked";
      }
      if (design.canary) {
        const { difference, error } = comparison(before, after, R.canaryGraded, accuracy, 0);
        if (difference / error + nCanary < -R.clear) return "canary";
      }
      if (design.monitoring) {
        const { difference, error } = comparison(before, after, R.monitorGraded, accuracy, 0);
        if (difference / error + nMonitor < -R.alarm) return "rolledBack";
      } else if (before - after >= R.complaintDrop) return "rolledBack";
      return "live";
    };
    const fate = decide();
    if (fate === "live") level += total;
    group.forEach((c, i) => {
      releases.push({ change: c.change, kind: c.kind, blind: c.blind, fate, measured });
      quality.push(i === group.length - 1 ? sigmoid(level) : before);
    });
  }
  return { releases, quality };
}

export interface PipelineSummary {
  /** Average quality after each release, over all histories. */
  readonly quality: readonly number[];
  readonly finalQuality: number;
  /** Changes per year, on average. */
  readonly harmfulToAll: number;
  readonly harmful: number;
  readonly harmfulBlocked: number;
  readonly harmfulInCanary: number;
  readonly helpfulLost: number;
  readonly helpful: number;
  readonly dollarsPerYear: number;
  readonly personHoursPerYear: number;
  /** Until a large drop that reached everyone is undone. */
  readonly daysToUndo: number;
}

/** Averages over many simulated years, so one lucky year does not decide. */
export function summarizeReleases(design: PipelineDesign, histories: number, seed: number): PipelineSummary {
  const R = RELEASES;
  const runs = Array.from({ length: histories }, (_, i) => simulateReleases(design, seed + i));
  const mean = (f: (h: History) => number) => runs.reduce((sum, h) => sum + f(h), 0) / runs.length;
  const count = (test: (r: Release) => boolean) => mean((h) => h.releases.filter(test).length);
  const judge = R.judge[design.judge];
  const graded = (design.gate === "none" ? 0 : design.tasks) + (design.canary ? R.canaryGraded : 0) + (design.monitoring ? R.monitorGraded : 0);
  const shipped = R.count / design.bundle;
  const quality = Array.from({ length: R.count + 1 }, (_, i) => mean((h) => h.quality[i]!));
  return {
    quality,
    finalQuality: quality.at(-1)!,
    harmfulToAll: count((r) => r.kind === "hurts" && (r.fate === "live" || r.fate === "rolledBack")),
    harmful: count((r) => r.kind === "hurts"),
    harmfulBlocked: count((r) => r.kind === "hurts" && r.fate === "blocked"),
    harmfulInCanary: count((r) => r.kind === "hurts" && r.fate === "canary"),
    helpfulLost: count((r) => r.kind === "helps" && r.fate !== "live"),
    helpful: count((r) => r.kind === "helps"),
    dollarsPerYear: shipped * ((design.gate === "none" ? 0 : design.tasks * R.taskDollars) + graded * judge.dollars),
    personHoursPerYear: (shipped * graded * judge.minutes) / 60,
    daysToUndo: design.monitoring ? R.monitorDays : R.complaintDays,
  };
}

/** Quality if someone knew every release's true effect, and shipped only what helps. An upper bound for any pipeline. */
export function perfectQuality(histories: number, seed: number): number[] {
  const all: PipelineDesign = { tasks: 0, judge: "quick", gate: "none", paired: false, fresh: false, canary: false, monitoring: false, bundle: 1 };
  const sums = new Array<number>(RELEASES.count + 1).fill(0);
  for (let i = 0; i < histories; i++) {
    let level = logOdds(RELEASES.startQuality);
    sums[0]! += sigmoid(level);
    simulateReleases(all, seed + i).releases.forEach((r, j) => (sums[j + 1]! += sigmoid((level += Math.max(0, r.change)))));
  }
  return sums.map((x) => x / histories);
}
