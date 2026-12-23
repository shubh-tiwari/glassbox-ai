import { seededRandom } from "../random.js";

/**
 * Many agent runs through one harness, with the faults a harness has to survive.
 * Every rate, time and price below is an assumed round number, not a measurement.
 */
export const HARNESS = {
  /** Per turn. */
  hangRate: 0.005,
  crashRate: 0.005,
  loopRate: 0.01,
  harmRate: 0.005,
  /** A repeat check speaks up after this many turns without progress, and gets the run moving again. */
  repeatsAllowed: 3,
  /** Share of tool calls that change something, and so count as risky. */
  riskyRate: 0.05,
  /** Share of harmful actions a person catches when asked about risky calls only, and when asked about every call. */
  caughtRisky: 0.95,
  caughtAll: 0.6,
  /** Share of harmful actions a sandbox contains. The rest act on the outside world, such as sending an email. */
  contained: 0.8,
  /** Seconds. */
  modelTime: 5,
  toolTime: 3,
  timeout: 60,
  approvalTime: 120,
  crashTime: 30,
  sandboxTime: 10,
  compactTime: 15,
  /** With nothing else to stop it, a run is killed by hand after an hour. */
  killTime: 3600,
  /** Tokens. */
  window: 200_000,
  fixedTokens: 6000,
  outputTokens: 500,
  resultTokens: 2500,
  summaryTokens: 2000,
  compactAt: 0.8,
  /** Dollars per million tokens, with prompt caching on. */
  priceRead: 0.3,
  priceNew: 3.75,
  priceOutput: 15,
} as const;

export type Approval = "none" | "risky" | "all";

export interface HarnessDesign {
  readonly retries: number;
  readonly timeout: boolean;
  readonly turnLimit: number | null;
  /** Notice when a run repeats itself, and tell the model. */
  readonly repeatCheck: boolean;
  readonly compaction: boolean;
  readonly checkpoints: boolean;
  readonly sandbox: boolean;
  readonly approval: Approval;
}

export interface HarnessLoad {
  readonly tasks: number;
  readonly tasksPerHour: number;
  readonly workers: number;
  /** Average turns a task needs; each needs between half and one and a half times this. */
  readonly turns: number;
  /** Chance that one tool call returns an error. */
  readonly toolFailRate: number;
  readonly seed: number;
}

export type RunOutcome = "done" | "harm" | "tool" | "killed" | "limit" | "context";
export type SpanKind = "model" | "tool" | "retry" | "hang" | "person" | "crash" | "other";
export interface RunSpan {
  readonly kind: SpanKind;
  readonly start: number;
  end: number;
}

export interface HarnessRun {
  readonly outcome: RunOutcome;
  /** Turns the task needed, and turns it took. */
  readonly needed: number;
  readonly turns: number;
  /** Seconds from start to end, and seconds during which it occupied a worker. */
  readonly seconds: number;
  readonly workerSeconds: number;
  readonly dollars: number;
  readonly peakContext: number;
  readonly approvals: number;
  readonly crashes: number;
  readonly looped: boolean;
  readonly spans: readonly RunSpan[];
}

/** One task from start to finish. */
export function runAgentTask(design: HarnessDesign, load: Pick<HarnessLoad, "turns" | "toolFailRate">, seed: number): HarnessRun {
  const H = HARNESS;
  const random = seededRandom(seed);
  // Tool faults use their own stream, so that adding retries does not change what else goes wrong.
  const toolRandom = seededRandom(seed ^ 0x5bd1e995);
  const needed = Math.max(2, Math.round(load.turns * (0.5 + random())));
  const spans: RunSpan[] = [];
  let now = 0;
  let released = 0;
  let progress = 0;
  let turns = 0;
  let context: number = H.fixedTokens;
  let peak = context;
  let dollars = 0;
  let approvals = 0;
  let crashes = 0;
  let looped = false;
  let everLooped = false;
  let repeats = 0;
  let turnsThisAttempt = 0;
  let outcome: RunOutcome | null = null;

  const spend = (kind: SpanKind, seconds: number) => {
    const end = Math.min(H.killTime, now + seconds);
    const last = spans.at(-1);
    if (last && last.kind === kind) last.end = end;
    else spans.push({ kind, start: now, end });
    now = end;
    if (now >= H.killTime) outcome = "killed";
  };
  const pay = (read: number, fresh: number, output: number) => (dollars += (read * H.priceRead + fresh * H.priceNew + output * H.priceOutput) / 1e6);

  if (design.sandbox) spend("other", H.sandboxTime);
  while (outcome === null) {
    if (design.turnLimit !== null && turnsThisAttempt >= design.turnLimit) {
      outcome = "limit";
      break;
    }
    if (design.compaction && context >= H.compactAt * H.window) {
      spend("other", H.compactTime);
      pay(context, 0, H.summaryTokens);
      context = H.fixedTokens + H.summaryTokens;
    }
    if (context + H.outputTokens + H.resultTokens > H.window) {
      outcome = "context";
      break;
    }
    const [crash, loop, action, catchDraw, boxDraw] = [random(), random(), random(), random(), random()];
    turns++;
    turnsThisAttempt++;
    spend("model", H.modelTime);
    pay(turnsThisAttempt === 1 ? 0 : context - H.resultTokens, turnsThisAttempt === 1 ? context : H.resultTokens, H.outputTokens);
    if (outcome) break;
    if (looped && design.repeatCheck && ++repeats >= H.repeatsAllowed) {
      looped = false;
      repeats = 0;
    } else if (loop < H.loopRate) {
      looped = true;
      everLooped = true;
    }

    let useful = !looped;
    const harmful = action < H.harmRate;
    let blocked = false;
    if (design.approval === "all" || (design.approval === "risky" && action < H.riskyRate)) {
      approvals++;
      // With its state saved, a run can leave its worker while a person decides.
      if (design.checkpoints) released += Math.min(H.approvalTime, H.killTime - now);
      spend("person", H.approvalTime);
      if (outcome) break;
      if (harmful && catchDraw < (design.approval === "all" ? H.caughtAll : H.caughtRisky)) blocked = true;
    }
    if (harmful && !blocked) {
      if (design.sandbox && boxDraw < H.contained) blocked = true;
      else {
        outcome = "harm";
        break;
      }
    }
    if (blocked) useful = false;
    else {
      for (let attempt = 0; ; attempt++) {
        const fault = toolRandom();
        if (fault < H.hangRate) spend("hang", design.timeout ? H.timeout : H.killTime);
        else spend(attempt === 0 ? "tool" : "retry", H.toolTime);
        if (outcome || fault >= H.hangRate + load.toolFailRate) break;
        if (attempt >= design.retries) {
          outcome = "tool";
          break;
        }
        spend("retry", 2 ** attempt);
        if (outcome) break;
      }
      if (outcome) break;
    }
    context += H.outputTokens + H.resultTokens;
    peak = Math.max(peak, context);
    if (crash < H.crashRate) {
      crashes++;
      spend("crash", H.crashTime);
      if (!design.checkpoints) {
        progress = 0;
        turnsThisAttempt = 0;
        context = H.fixedTokens;
        looped = false;
        continue;
      }
    }
    if (useful) progress++;
    if (progress >= needed && !outcome) outcome = "done";
  }
  return { outcome, needed, turns, seconds: now, workerSeconds: now - released, dollars, peakContext: peak, approvals, crashes, looped: everLooped, spans };
}

export interface HarnessResult {
  readonly runs: readonly HarnessRun[];
  /** When each task arrived, in seconds. */
  readonly arrivals: readonly number[];
  /** Seconds each task waited for a worker. */
  readonly waits: readonly number[];
  readonly doneShare: number;
  readonly outcomes: Readonly<Record<RunOutcome, number>>;
  readonly meanWait: number;
  /** Worker time needed per worker second available. Above 1 the queue can only grow. */
  readonly load: number;
  /** All money spent, divided by the tasks that finished. */
  readonly dollarsPerDone: number;
  readonly approvalsPerHour: number;
}

/** Seconds each task waits when tasks are taken in order by the first worker to be free. */
export function queueWaits(arrivals: readonly number[], busy: readonly number[], workers: number): number[] {
  const free = Array.from({ length: workers }, () => 0);
  return arrivals.map((at, i) => {
    const next = free.indexOf(Math.min(...free));
    const start = Math.max(at, free[next]!);
    free[next] = start + busy[i]!;
    return start - at;
  });
}

export function simulateHarness(design: HarnessDesign, load: HarnessLoad): HarnessResult {
  if (load.workers < 1 || load.tasks < 1) throw new RangeError("needs at least one worker and one task");
  const runs = Array.from({ length: load.tasks }, (_, i) => runAgentTask(design, load, load.seed * 100_003 + i));
  const random = seededRandom(load.seed + 77);
  let at = 0;
  const arrivals = runs.map(() => (at += (-Math.log(1 - random()) / load.tasksPerHour) * 3600));
  const waits = queueWaits(arrivals, runs.map((r) => r.workerSeconds), load.workers);
  const outcomes: Record<RunOutcome, number> = { done: 0, harm: 0, tool: 0, killed: 0, limit: 0, context: 0 };
  for (const r of runs) outcomes[r.outcome]++;
  const sum = (f: (r: HarnessRun) => number) => runs.reduce((total, r) => total + f(r), 0);
  return {
    runs,
    arrivals,
    waits,
    outcomes,
    doneShare: outcomes.done / runs.length,
    meanWait: waits.reduce((a, b) => a + b, 0) / waits.length,
    load: ((sum((r) => r.workerSeconds) / runs.length) * load.tasksPerHour) / 3600 / load.workers,
    dollarsPerDone: outcomes.done === 0 ? Infinity : sum((r) => r.dollars) / outcomes.done,
    approvalsPerHour: (sum((r) => r.approvals) / runs.length) * load.tasksPerHour,
  };
}
