import { seededRandom } from "../random.js";

/**
 * One job of 24 parts (8 topics with 3 steps each), done by one agent or by a lead with workers.
 * Who waits for whom, what every context holds and all token counts are worked out by playing the job through.
 * The sizes, speeds and chances below are assumptions.
 */
export const TOPICS_OF_JOB = 8;
export const STEPS_OF_JOB = 3;
export const JOB_PARTS = TOPICS_OF_JOB * STEPS_OF_JOB;
/** How many workers can be tried. 0: one agent alone. */
export const TEAM_SIZES = [0, 2, 3, 4, 6, 8, 12, 24] as const;

export type JobKind = "search" | "report" | "change";
export type JobCut = "topic" | "step";
export type Briefing = "line" | "clear" | "everything";
export type Reporting = "summary" | "all";
export interface TeamDesign {
  readonly workers: number;
  readonly cut: JobCut;
  readonly brief: Briefing;
  readonly report: Reporting;
  readonly check: boolean;
}

/** Tokens. */
export const TEAM_SIZE_OF = { setup: 12_000, plan: 2_000, part: 6_000, summary: 300, final: 3_000, look: 300 } as const;
/** "Everything" is what the lead itself has in its context when it hands out the work. */
export const BRIEF_TOKENS: Readonly<Record<Briefing, number>> = { line: 100, clear: 800, everything: TEAM_SIZE_OF.setup + TEAM_SIZE_OF.plan };
/** Tokens a second. */
export const TEAM_SPEED = { write: 50, read: 4_000 } as const;
/** Seconds. A part takes between 60 and 120. */
export const TEAM_SECONDS = { partFrom: 60, partTo: 120, call: 3, check: 60 } as const;
export const CONTEXT_WINDOW = 200_000;
export const TEAM_CHANCE = {
  /** The worker does something that belongs to another worker, and its own part stays undone. */
  astray: { line: 0.25, clear: 0.03, everything: 0.02 } as Readonly<Record<Briefing, number>>,
  /** A detail that matters is missing from what the lead gets. */
  lost: { summary: 0.04, all: 0 } as Readonly<Record<Reporting, number>>,
  /** A part does not fit what another worker did before it. */
  misfit: { summary: 0.2, all: 0.08 } as Readonly<Record<Reporting, number>>,
  /** The lead's check finds a fault. Gaps are always found. */
  found: 0.7,
  /** An agent alone looks at its own work. */
  foundOwn: 0.4,
} as const;
/** A mistake in one part gets likelier as the context fills up. */
export const slipChance = (context: number) => 0.02 + 0.12 * Math.max(0, (context - 50_000) / 100_000);

/** The parts that must be finished before this one. Part = topic × 3 + step. */
export function needsOf(kind: JobKind, part: number): readonly number[] {
  const step = part % STEPS_OF_JOB;
  if (kind === "search") return [];
  if (kind === "report") return step ? [part - 1] : [];
  // One change to one thing: each part builds on the one before, and on the same step of the topic before.
  return part === 0 ? [] : part < STEPS_OF_JOB ? [part - 1] : [part - 1, part - STEPS_OF_JOB];
}

/** The longest chain of parts that need each other: no team is faster than that. */
export function longestChain(kind: JobKind, seconds: readonly number[]): number {
  const end: number[] = [];
  for (let p = 0; p < JOB_PARTS; p++) end.push(seconds[p]! + Math.max(0, ...needsOf(kind, p).map((q) => end[q]!)));
  return Math.max(...end);
}

/** Who gets which parts: whole topics or whole steps if there are enough of them, else equal runs of parts. */
export function shareOut(workers: number, cut: JobCut): readonly (readonly number[])[] {
  const all = Array.from({ length: JOB_PARTS }, (_, i) => i);
  const order = cut === "topic" ? all : all.map((i) => (i % TOPICS_OF_JOB) * STEPS_OF_JOB + Math.floor(i / TOPICS_OF_JOB));
  const units = cut === "topic" ? TOPICS_OF_JOB : STEPS_OF_JOB;
  const size = workers <= units ? JOB_PARTS / units : 1;
  const count = JOB_PARTS / size;
  return Array.from({ length: workers }, (_, w) => order.slice(Math.ceil((w * count) / workers) * size, Math.ceil(((w + 1) * count) / workers) * size));
}

export type TeamAct = "plan" | "brief" | "read" | "work" | "report" | "check" | "write";
export type PartState = "right" | "missing" | "slip" | "lost" | "misfit";
export interface TeamSpan {
  /** 0 is the lead, or the only agent. */
  readonly agent: number;
  readonly act: TeamAct;
  readonly from: number;
  readonly to: number;
  /** The part it works on. */
  readonly part?: number;
  /** The part it was asked to do, if it does another one by mistake. */
  readonly instead?: number;
  readonly again?: boolean;
  /** What its context holds afterwards. */
  readonly context: number;
}
export interface TeamMessage {
  readonly from: number;
  readonly to: number;
  readonly sent: number;
  readonly read: number;
  readonly tokens: number;
  readonly what: "brief" | "report" | "pass on" | "again";
}
export interface TeamRun {
  readonly spans: readonly TeamSpan[];
  readonly messages: readonly TeamMessage[];
  /** Who was asked to do each part. */
  readonly owner: readonly number[];
  readonly first: readonly PartState[];
  readonly result: readonly PartState[];
  readonly doubled: number;
  readonly seconds: number;
  readonly tokens: number;
  readonly fullest: number;
  readonly right: number;
  /** What the parts take one after the other, and the longest chain. */
  readonly work: number;
  readonly chain: number;
}

interface Luck {
  readonly seconds: number;
  readonly astray: number;
  readonly other: number;
  readonly slip: number;
  readonly lost: number;
  readonly misfit: number;
  readonly found: number;
  readonly again: number;
  readonly merge: number;
}

export function runTeam(design: TeamDesign, kind: JobKind, seed: number): TeamRun {
  const random = seededRandom(seed * 7919 + 11);
  // The same luck for every design, so that two designs can be compared.
  const luck: Luck[] = Array.from({ length: JOB_PARTS }, () => ({
    seconds: Math.round(TEAM_SECONDS.partFrom + random() * (TEAM_SECONDS.partTo - TEAM_SECONDS.partFrom)),
    astray: random(),
    other: random(),
    slip: random(),
    lost: random(),
    misfit: random(),
    found: random(),
    again: random(),
    merge: random(),
  }));
  const n = design.workers;
  const spans: TeamSpan[] = [];
  const messages: TeamMessage[] = [];
  const context = new Array<number>(n + 1).fill(TEAM_SIZE_OF.setup);
  const free = new Array<number>(n + 1).fill(0);
  let tokens = (n + 1) * TEAM_SIZE_OF.setup;
  const act = (agent: number, kindOf: TeamAct, from: number, seconds: number, added: number, more: Pick<TeamSpan, "part" | "instead" | "again"> = {}) => {
    context[agent]! += added;
    tokens += added;
    free[agent] = from + seconds;
    spans.push({ agent, act: kindOf, from, to: free[agent]!, context: context[agent]!, ...more });
    return free[agent]!;
  };
  const seconds = luck.map((l) => l.seconds);
  const owner = new Array<number>(JOB_PARTS).fill(0);
  const state = new Array<PartState>(JOB_PARTS).fill("missing");
  const written = TEAM_SPEED.write;
  const readIn = (size: number) => size / TEAM_SPEED.read + TEAM_SECONDS.call;
  const finish = (first: readonly PartState[], doubled: number): TeamRun => ({
    spans,
    messages,
    owner,
    first,
    result: [...state],
    doubled,
    seconds: Math.max(...free),
    tokens,
    fullest: Math.max(...context),
    right: state.filter((s) => s === "right").length / JOB_PARTS,
    work: seconds.reduce((a, b) => a + b, 0),
    chain: longestChain(kind, seconds),
  });

  if (n === 0) {
    const work = (part: number, chance: number, again: boolean) => {
      state[part] = chance < slipChance(context[0]!) ? "slip" : "right";
      act(0, "work", free[0]!, seconds[part]!, TEAM_SIZE_OF.part, again ? { part, again } : { part });
    };
    for (let p = 0; p < JOB_PARTS; p++) work(p, luck[p]!.slip, false);
    const first = [...state];
    if (design.check) {
      act(0, "check", free[0]!, TEAM_SECONDS.check, JOB_PARTS * TEAM_SIZE_OF.look);
      first.forEach((s, p) => s !== "right" && luck[p]!.found < TEAM_CHANCE.foundOwn && work(p, luck[p]!.again, true));
    }
    act(0, "write", free[0]!, TEAM_SIZE_OF.final / written, TEAM_SIZE_OF.final);
    return finish(first, 0);
  }

  const share = shareOut(n, design.cut);
  share.forEach((parts, w) => parts.forEach((p) => (owner[p] = w + 1)));
  // Who goes astray, and to which part of somebody else.
  const instead = luck.map((l, p) => {
    if (l.astray >= TEAM_CHANCE.astray[design.brief]) return p;
    const others = owner.flatMap((o, q) => (o !== owner[p] ? [q] : []));
    return others[Math.floor(l.other * others.length)]!;
  });
  const reportSize = design.report === "all" ? TEAM_SIZE_OF.part : TEAM_SIZE_OF.summary;
  const needs = Array.from({ length: JOB_PARTS }, (_, p) => needsOf(kind, p));
  const waiting = needs.map((_, p) => new Set(needs.flatMap((list, q) => (list.includes(p) && owner[q] !== owner[p] ? [owner[q]!] : []))));

  /** Play one round: workers do their parts as soon as what they need has arrived, the lead handles one message at a time. */
  const round = (jobs: readonly (readonly number[])[], again: boolean) => {
    const inRound = new Set(jobs.flat());
    const ready = new Map<string, number>(); // "worker part": when the worker has what came out of that part
    const inbox: { from: number; part: number; at: number }[] = [];
    const left = jobs.map((parts) => [...parts]);
    const canStart = (w: number, part: number) => Math.max(free[w + 1]!, ...needs[part]!.filter((q) => inRound.has(q)).map((q) => ready.get(`${w + 1} ${q}`) ?? Infinity));
    for (;;) {
      // The next thing that can happen anywhere.
      let next: { at: number; run: () => void } | null = null;
      left.forEach((parts, w) => {
        // The first part on its list that it can do, not the first in time: it does not look ahead.
        let choice: { at: number; part: number } | null = null;
        for (const part of parts) {
          const at = canStart(w, part);
          if (at < (choice?.at ?? Infinity)) choice = { at, part };
        }
        if (!choice || choice.at >= (next?.at ?? Infinity)) return;
        const { at, part } = choice;
        next = {
          at,
          run: () => {
            parts.splice(parts.indexOf(part), 1);
            const l = luck[part]!;
            const does = again ? part : instead[part]!;
            const slipped = (again ? l.again : l.slip) < slipChance(context[w + 1]!);
            const foreign = needs[part]!.some((q) => owner[q] !== w + 1);
            const empty = needs[part]!.some((q) => state[q] === "missing");
            if (does === part) state[part] = empty || (!again && foreign && l.misfit < TEAM_CHANCE.misfit[design.report]) ? "misfit" : slipped ? "slip" : !again && l.lost < TEAM_CHANCE.lost[design.report] ? "lost" : "right";
            const done = act(w + 1, "work", at, seconds[does]!, TEAM_SIZE_OF.part, { part: does, ...(does !== part ? { instead: part } : {}), ...(again ? { again } : {}) });
            ready.set(`${w + 1} ${part}`, done);
            // A summary has to be written. Handing over everything is only a copy.
            const sent = act(w + 1, "report", done, design.report === "all" ? 1 : reportSize / written, design.report === "all" ? 0 : reportSize);
            inbox.push({ from: w + 1, part, at: sent });
          },
        };
      });
      const mail = inbox.reduce<(typeof inbox)[number] | null>((a, b) => (!a || b.at < a.at ? b : a), null);
      const nextAt = (next as { at: number } | null)?.at ?? Infinity;
      if (mail && Math.max(mail.at, free[0]!) <= nextAt) {
        inbox.splice(inbox.indexOf(mail), 1);
        const read = act(0, "read", Math.max(mail.at, free[0]!), readIn(reportSize), reportSize);
        messages.push({ from: mail.from, to: 0, sent: mail.at, read, tokens: reportSize, what: "report" });
        for (const w of [...waiting[mail.part]!].sort((a, b) => a - b)) {
          // Passed on as it came in. The worker reads it before its next part.
          const sent = act(0, "brief", free[0]!, TEAM_SECONDS.call, 0);
          tokens += reportSize;
          context[w]! += reportSize;
          ready.set(`${w} ${mail.part}`, sent + reportSize / TEAM_SPEED.read);
          messages.push({ from: 0, to: w, sent, read: sent + reportSize / TEAM_SPEED.read, tokens: reportSize, what: "pass on" });
        }
      } else if (next) (next as { run: () => void }).run();
      else return;
    }
  };

  const handOut = (w: number, size: number, again: boolean) => {
    // Copying everything takes no writing, one call is enough.
    const sent = act(0, "brief", free[0]!, design.brief === "everything" && !again ? TEAM_SECONDS.call : size / written, design.brief === "everything" && !again ? 0 : size);
    const from = Math.max(sent, free[w]!);
    const read = act(w, "read", from, readIn(size), size);
    messages.push({ from: 0, to: w, sent, read, tokens: size, what: again ? "again" : "brief" });
  };

  act(0, "plan", 0, TEAM_SIZE_OF.plan / written, TEAM_SIZE_OF.plan);
  for (let w = 1; w <= n; w++) handOut(w, BRIEF_TOKENS[design.brief], false);
  round(share, false);
  const doubled = instead.filter((does, p) => does !== p).length;
  // What is too much for the lead gets lost when it puts the parts together.
  luck.forEach((l, p) => state[p] === "right" && l.merge < slipChance(context[0]!) - slipChance(0) && (state[p] = "lost"));
  const first = [...state];
  if (design.check) {
    act(0, "check", free[0]!, TEAM_SECONDS.check, JOB_PARTS * TEAM_SIZE_OF.look);
    const back = share.map((parts) => parts.filter((p) => state[p] === "missing" || (state[p] !== "right" && luck[p]!.found < TEAM_CHANCE.found)));
    back.forEach((parts, w) => parts.length && handOut(w + 1, BRIEF_TOKENS.clear, true));
    round(back, true);
  }
  act(0, "write", free[0]!, TEAM_SIZE_OF.final / written, TEAM_SIZE_OF.final);
  return finish(first, doubled);
}

export interface TeamTally {
  readonly minutes: number;
  readonly tokens: number;
  readonly right: number;
  readonly fullest: number;
  /** The longest chain, in minutes. */
  readonly chain: number;
}
/** The mean of many jobs of the same kind. */
export function tallyTeam(design: TeamDesign, kind: JobKind, jobs = 60, seed = 1): TeamTally {
  const sum = { minutes: 0, tokens: 0, right: 0, fullest: 0, chain: 0 };
  for (let i = 0; i < jobs; i++) {
    const r = runTeam(design, kind, seed + i);
    sum.minutes += r.seconds / 60 / jobs;
    sum.tokens += r.tokens / jobs;
    sum.right += r.right / jobs;
    sum.fullest += r.fullest / jobs;
    sum.chain += r.chain / 60 / jobs;
  }
  return sum;
}
