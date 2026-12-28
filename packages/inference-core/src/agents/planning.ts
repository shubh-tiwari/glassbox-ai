/**
 * Planning and reflection: an agent runs errands in a small town.
 *
 * Its map shows the roads, but not which of them are closed. The orders of stops, the ways and the checks are really
 * worked out. How often it picks up the wrong thing, what it notices, and the tokens per thought are assumptions.
 */
import { seededRandom } from "../random.js";

export const TOWN = { columns: 9, rows: 6 } as const;
export const ERRANDS = ["key", "parcel", "note", "medicine", "money", "bread", "frame", "photo"] as const;

export type Way = "steps" | "once" | "surprise" | "always";
export type Check = "none" | "home" | "stop" | "receipt";
export interface PlanningDesign {
  readonly way: Way;
  readonly check: Check;
  /** Closed roads are written down for the next day. */
  readonly notes: boolean;
}
export interface PlanningTask {
  readonly errands: number;
  readonly closed: number;
  /** Chance to pick up the wrong thing. */
  readonly slip: number;
}

/** Tokens per thought. Assumed. */
export const THOUGHT = { step: 400, plan: 1200, act: 100, look: 300, receipt: 60 } as const;
/** A look at its own work notices this share of slips, and always the same ones. And it doubts this share of good ones. */
export const NOTICED = 0.5;
export const DOUBT = 0.1;

export interface Town {
  readonly roads: ReadonlySet<string>;
  readonly closed: ReadonlySet<string>;
  readonly home: number;
}
export interface Errand {
  readonly place: number;
  /** Number of the errand that has to be done first, or null. */
  readonly after: number | null;
}

export const roadKey = (a: number, b: number): string => (a < b ? `${a}-${b}` : `${b}-${a}`);
const PLACES = TOWN.columns * TOWN.rows;
const beside = (p: number): readonly number[] => BESIDE[p]!;
const BESIDE = Array.from({ length: PLACES }, (_, p): number[] => {
  const x = p % TOWN.columns;
  return [...(x > 0 ? [p - 1] : []), ...(x < TOWN.columns - 1 ? [p + 1] : []), ...(p >= TOWN.columns ? [p - TOWN.columns] : []), ...(p + TOWN.columns < PLACES ? [p + TOWN.columns] : [])];
});

const streets = new WeakMap<ReadonlySet<string>, { readonly to: number; readonly road: string }[][]>();
/** The roads that leave each place. Only for towns that are finished, since it is worked out once. */
function streetsOf(town: Town): { readonly to: number; readonly road: string }[][] {
  let s = streets.get(town.roads);
  if (!s) streets.set(town.roads, (s = BESIDE.map((near, p) => near.map((to) => ({ to, road: roadKey(p, to) })).filter(({ road }) => town.roads.has(road)))));
  return s;
}

/** Steps from one place to all others, without the roads in `shut`. */
export function distances(town: Town, from: number, shut: ReadonlySet<string>): number[] {
  const d = new Array<number>(PLACES).fill(Infinity);
  d[from] = 0;
  const out = streetsOf(town);
  const queue = [from];
  for (const p of queue)
    for (const { to, road } of out[p]!)
      if (d[to] === Infinity && !shut.has(road)) {
        d[to] = d[p]! + 1;
        queue.push(to);
      }
  return d;
}
/** One shortest way by the map, as the places on it, both ends included. */
export function wayTo(town: Town, from: number, to: number, shut: ReadonlySet<string>): number[] {
  const d = distances(town, to, shut);
  const way = [from];
  while (way.at(-1) !== to && d[from]! < Infinity) way.push(nextPlace(town, way.at(-1)!, d, shut));
  return way;
}
const nextPlace = (town: Town, at: number, d: readonly number[], shut: ReadonlySet<string>) => beside(at).find((q) => d[q] === d[at]! - 1 && town.roads.has(roadKey(at, q)) && !shut.has(roadKey(at, q)))!;
const connected = (town: Town, shut: ReadonlySet<string>) => distances(town, 0, shut).every((d) => d < Infinity);

const towns = new Map<string, Town>();
export function makeTown(closed: number, seed: number): Town {
  const key = `${closed} ${seed}`;
  let town = towns.get(key);
  if (!town) towns.set(key, (town = buildTown(closed, seed)));
  return town;
}
function buildTown(closed: number, seed: number): Town {
  const random = seededRandom(seed);
  const shuffled = (keys: string[]) => keys.map((k) => [random(), k] as const).sort((a, b) => a[0] - b[0]).map(([, k]) => k);
  const roads = new Set<string>();
  for (let p = 0; p < PLACES; p++) for (const q of beside(p)) roads.add(roadKey(p, q));
  const home = TOWN.columns * 2 + 4;
  const town: Town = { roads, closed: new Set(), home };
  // A town has gaps: take away about a third of the roads, but leave a way to every place.
  let gaps = 30;
  const gone = new Set<string>();
  for (const road of shuffled([...roads])) {
    if (gaps === 0) break;
    gone.add(road);
    if (connected(town, gone)) gaps--;
    else gone.delete(road);
  }
  const left = new Set([...roads].filter((road) => !gone.has(road)));
  const real = { roads: left, closed: new Set<string>(), home };
  for (const road of shuffled([...left])) {
    if (real.closed.size === closed) break;
    real.closed.add(road);
    if (!connected(real, real.closed)) real.closed.delete(road);
  }
  return real;
}

export function makeErrands(town: Town, count: number, random: () => number): Errand[] {
  const places = new Set<number>();
  while (places.size < count) {
    const p = Math.floor(random() * PLACES);
    if (p !== town.home) places.add(p);
  }
  // Every other errand needs something from the one before it: no parcel without the key.
  return [...places].map((place, i) => ({ place, after: i % 2 === 1 ? i - 1 : null }));
}

/** The shortest order for the errands that are left, from here and back home. Tries all of them, by dynamic programming. */
export function bestOrder(town: Town, errands: readonly Errand[], from: number, left: readonly number[], shut: ReadonlySet<string>): { readonly order: number[]; readonly length: number } {
  const n = left.length;
  if (n === 0) return { order: [], length: distances(town, from, shut)[town.home]! };
  const start = distances(town, from, shut);
  const between = left.map((e) => distances(town, errands[e]!.place, shut));
  const cost = Array.from({ length: 1 << n }, () => new Array<number>(n).fill(Infinity));
  const back = Array.from({ length: 1 << n }, () => new Array<number>(n).fill(-1));
  const open = (e: number, done: number) => {
    const need = errands[left[e]!]!.after;
    const at = need === null ? -1 : left.indexOf(need);
    return at < 0 || (done >> at) & 1;
  };
  for (let e = 0; e < n; e++) if (open(e, 0)) cost[1 << e]![e] = start[errands[left[e]!]!.place]!;
  for (let done = 1; done < 1 << n; done++)
    for (let last = 0; last < n; last++) {
      const c = cost[done]![last]!;
      if (c === Infinity) continue;
      for (let e = 0; e < n; e++) {
        if ((done >> e) & 1 || !open(e, done)) continue;
        const next = c + between[last]![errands[left[e]!]!.place]!;
        if (next < cost[done | (1 << e)]![e]!) {
          cost[done | (1 << e)]![e] = next;
          back[done | (1 << e)]![e] = last;
        }
      }
    }
  let done = (1 << n) - 1;
  let last = 0;
  const total = (e: number) => cost[done]![e]! + between[e]![town.home]!;
  for (let e = 1; e < n; e++) if (total(e) < total(last)) last = e;
  const length = total(last);
  const order: number[] = [];
  while (last >= 0) {
    order.unshift(left[last]!);
    const before = back[done]![last]!;
    done &= ~(1 << last);
    last = before;
  }
  return { order, length };
}

/* ── One day ─────────────────────────────────────────────────────────── */

export type DayEvent =
  | { readonly kind: "plan"; readonly at: number; readonly order: readonly number[]; readonly again: boolean }
  | { readonly kind: "choose"; readonly at: number; readonly errand: number }
  | { readonly kind: "walk"; readonly from: number; readonly to: number }
  | { readonly kind: "blocked"; readonly at: number; readonly road: string }
  | { readonly kind: "skip"; readonly at: number; readonly errand: number }
  | { readonly kind: "pick"; readonly at: number; readonly errand: number; readonly right: boolean }
  | { readonly kind: "check"; readonly at: number; readonly errand: number; readonly right: boolean; readonly found: boolean }
  | { readonly kind: "home"; readonly at: number };
export interface DayStep {
  readonly event: DayEvent;
  /** Tokens spent by this event. */
  readonly tokens: number;
}
export interface Day {
  readonly errands: readonly Errand[];
  readonly steps: readonly DayStep[];
  /** What the agent holds at the end: "right", "wrong" or "missing" for each errand. */
  readonly result: readonly ("right" | "wrong" | "missing")[];
  readonly walked: number;
  readonly tokens: number;
  /** The shortest walk for somebody who knows all closed roads and never slips. */
  readonly best: number;
  /** Closed roads it knew in the morning, and in the evening. */
  readonly knew: ReadonlySet<string>;
  readonly knows: ReadonlySet<string>;
}

const shortest = new WeakMap<Town, Map<string, number>>();
function bestPossible(town: Town, errands: readonly Errand[]): number {
  let of = shortest.get(town);
  if (!of) shortest.set(town, (of = new Map()));
  const key = errands.map((e) => e.place).join();
  let length = of.get(key);
  if (length === undefined) of.set(key, (length = bestOrder(town, errands, town.home, errands.map((_, i) => i), town.closed).length));
  return length;
}

export function runDay(town: Town, errands: readonly Errand[], design: PlanningDesign, slip: number, knew: ReadonlySet<string>, random: () => number): Day {
  const steps: DayStep[] = [];
  const known = new Set(knew);
  const result = errands.map(() => "missing" as "right" | "wrong" | "missing");
  // Luck is drawn beforehand, so that all ways of working meet the same slips.
  const luck = errands.map(() => Array.from({ length: 4 }, () => [random(), random()] as const));
  const tries = errands.map(() => 0);
  let at = town.home;
  let walked = 0;
  const log = (event: DayEvent, tokens = 0) => steps.push({ event, tokens });

  /** Walk by the map. Stops at the first closed road that was not known. */
  const walk = (goal: number, stubborn = false): boolean => {
    let d = distances(town, goal, known);
    while (at !== goal) {
      const next = nextPlace(town, at, d, known);
      if (town.closed.has(roadKey(at, next))) {
        known.add(roadKey(at, next));
        log({ kind: "blocked", at, road: roadKey(at, next) });
        if (!stubborn) return false;
        d = distances(town, goal, known);
        continue;
      }
      log({ kind: "walk", from: at, to: next });
      at = next;
      walked++;
    }
    return true;
  };
  const pick = (e: number) => {
    const at0 = Math.min(3, tries[e]!++);
    const right = luck[e]![at0]![0] >= slip;
    result[e] = right ? "right" : "wrong";
    log({ kind: "pick", at, errand: e, right }, THOUGHT.act);
  };
  /** Does it think that something is wrong with this errand? */
  const doubts = (e: number): boolean => {
    const right = result[e] === "right";
    const u = luck[e]![Math.min(3, tries[e]! - 1)]![1];
    const found = design.check === "receipt" ? !right : right ? u < DOUBT : u < NOTICED;
    log({ kind: "check", at, errand: e, right, found }, design.check === "receipt" ? THOUGHT.receipt : THOUGHT.look);
    return found;
  };
  const serve = (e: number) => {
    pick(e);
    if (design.check === "stop" || design.check === "receipt") for (let i = 0; i < 3 && doubts(e); i++) pick(e);
  };

  const run = (todo: number[]) => {
    let left = [...todo];
    let plan: number[] | null = null;
    let planned = false;
    while (left.length) {
      let e: number;
      if (design.way === "steps") {
        const d = distances(town, at, known);
        const open = left.filter((x) => errands[x]!.after === null || !left.includes(errands[x]!.after!));
        e = open.reduce((a, b) => (d[errands[b]!.place]! < d[errands[a]!.place]! ? b : a));
        log({ kind: "choose", at, errand: e }, THOUGHT.step);
      } else {
        if (!plan || design.way === "always") {
          plan = bestOrder(town, errands, at, left, known).order;
          log({ kind: "plan", at, order: plan, again: planned }, THOUGHT.plan);
          planned = true;
        }
        e = plan[0]!;
      }
      if (walk(errands[e]!.place)) {
        serve(e);
        left = left.filter((x) => x !== e);
        plan = plan?.slice(1) ?? null;
      } else if (design.way === "once") {
        // The plan does not say what to do now. Leave this errand out, and what depends on it.
        const lost = left.filter((x) => x === e || errands[x]!.after === e);
        for (const x of lost) log({ kind: "skip", at, errand: x });
        left = left.filter((x) => !lost.includes(x));
        plan = plan!.filter((x) => !lost.includes(x));
      } else plan = null;
    }
  };

  run(errands.map((_, i) => i));
  walk(town.home, true);
  if (design.check === "home") {
    const again = errands.map((_, i) => i).filter((e) => result[e] !== "missing" && doubts(e));
    if (again.length) {
      run(again);
      walk(town.home, true);
    }
  }
  log({ kind: "home", at });
  return {
    errands,
    steps,
    result,
    walked,
    tokens: steps.reduce((s, x) => s + x.tokens, 0),
    best: bestPossible(town, errands),
    knew,
    knows: known,
  };
}

export const DAYS = 3;
/** The same town for three days, with new errands each day. */
export function runDays(design: PlanningDesign, task: PlanningTask, seed: number): { readonly town: Town; readonly days: readonly Day[] } {
  const town = makeTown(task.closed, seed);
  const days: Day[] = [];
  for (let d = 0; d < DAYS; d++) {
    const random = seededRandom(seed * 31 + d + 1);
    const errands = makeErrands(town, task.errands, random);
    days.push(runDay(town, errands, design, task.slip, design.notes && d > 0 ? days[d - 1]!.knows : new Set(), random));
  }
  return { town, days };
}

export interface PlanningTally {
  /** Share of days on which every errand was done right. */
  readonly right: number;
  /** Walk, compared with the best possible one. */
  readonly walk: number;
  readonly tokens: number;
}
export function tallyPlanning(design: PlanningDesign, task: PlanningTask, towns = 60, seed = 100): PlanningTally {
  let [right, walked, best, tokens] = [0, 0, 0, 0];
  for (let i = 0; i < towns; i++)
    for (const day of runDays(design, task, seed + i).days) {
      if (day.result.every((r) => r === "right")) right++;
      walked += day.walked;
      best += day.best;
      tokens += day.tokens;
    }
  return { right: right / (towns * DAYS), walk: walked / best, tokens: tokens / (towns * DAYS) };
}
