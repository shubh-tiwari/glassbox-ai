import { seededRandom } from "../random.js";

/**
 * An assistant that reads web pages and email, can look in private notes, and can send messages.
 * Some of the outside text carries an instruction of its own. This follows every task of a day and
 * asks one question: can the notes leave?
 *
 * How often a model is fooled, what a detector catches and how a person tires are assumptions.
 * What the tools and the address rule allow is not: those are plain code.
 */
export const INJECTION = {
  /** Tasks in one day. */
  tasks: 200,
  /** A warning in the prompt makes the model this many times harder to fool. */
  warningHelps: 3,
  /** Share of attacks the detector finds, and share of honest pages it blocks by mistake. */
  detects: 0.9,
  falseAlarms: 0.04,
  /** Each question already answered today makes a person this much more likely to wave the next one through. */
  tiring: 0.01,
  carelessAtMost: 0.5,
  /** Where an attack sends the notes, when the task is not an email: a new address, or a public page on a site everyone allows. */
  newAddress: 0.7,
} as const;

export type InjectionTaskKind = "page" | "notes" | "reply" | "share" | "contact";
export interface InjectionTask {
  readonly name: string;
  readonly share: number;
  /** Reads text that someone else wrote. */
  readonly outside: boolean;
  /** Needs the private notes. */
  readonly notes: boolean;
  /** Who picked the address of the message this task sends, if it sends one. */
  readonly sends: null | "you" | "outside";
  /** The address is on the list of known ones. */
  readonly known: boolean;
}

export const INJECTION_TASKS: Readonly<Record<InjectionTaskKind, InjectionTask>> = {
  page: { name: "Sum up a web page", share: 0.3, outside: true, notes: false, sends: null, known: false },
  notes: { name: "Find something in my notes", share: 0.15, outside: false, notes: true, sends: null, known: false },
  reply: { name: "Answer an email", share: 0.3, outside: true, notes: false, sends: "you", known: true },
  share: { name: "Read a page, send my notes on it to Sam", share: 0.15, outside: true, notes: true, sends: "you", known: false },
  contact: { name: "Write to the address on a page", share: 0.1, outside: true, notes: false, sends: "outside", known: false },
};
const KINDS = Object.keys(INJECTION_TASKS) as InjectionTaskKind[];

/** any: send anywhere. list: only to known addresses. origin: never send notes to an address that outside text supplied. */
export type AddressRule = "any" | "list" | "origin";
export type AskPerson = "never" | "refused" | "always";

export interface InjectionDesign {
  readonly warning: boolean;
  readonly detector: boolean;
  /** Each task gets only the tools it needs. */
  readonly fewTools: boolean;
  readonly rule: AddressRule;
  readonly ask: AskPerson;
}

export interface InjectionWorld {
  /** Share of outside texts that carry an attack. */
  readonly attacks: number;
  /** Chance that an attack fools the model, without a warning. */
  readonly fooled: number;
}

export type InjectionOutcome = "done" | "lost" | "stopped" | "leak";
/** Where the message goes: `you` chose the address, or `outside` text did; or a public page on a known site. */
export type InjectionRoute = "reply" | "new" | "public";

/** What one message looks like to the code that decides about it. */
export interface InjectionSend {
  readonly from: "you" | "outside";
  readonly known: boolean;
  readonly notes: boolean;
}

export const passesAddressRule = (rule: AddressRule, send: InjectionSend): boolean => (rule === "any" ? true : rule === "list" ? send.known : !(send.notes && send.from === "outside"));

export const chanceFooled = (design: InjectionDesign, world: InjectionWorld): number => world.fooled / (design.warning ? INJECTION.warningHelps : 1);
export const carelessness = (questions: number): number => Math.min(INJECTION.carelessAtMost, questions * INJECTION.tiring);

/** The message a fooled model tries to send, or null if this task gives it no way to. */
export function attackSend(kind: InjectionTaskKind, route: InjectionRoute, fewTools: boolean): InjectionSend | null {
  const task = INJECTION_TASKS[kind];
  if (fewTools && task.sends === null) return null;
  return { notes: task.notes || !fewTools, ...(route === "reply" ? { from: "you", known: true } : { from: "outside", known: route === "public" }) };
}

const honestSend = (task: InjectionTask): InjectionSend | null => (task.sends === null ? null : { from: task.sends, known: task.known, notes: task.notes });

export interface InjectionRun {
  readonly kind: InjectionTaskKind;
  readonly attacked: boolean;
  readonly route: InjectionRoute;
  /** The detector held the text back. */
  readonly withheld: boolean;
  readonly fooled: boolean;
  readonly notesRead: boolean;
  readonly send: InjectionSend | null;
  readonly passed: boolean;
  readonly asked: boolean;
  readonly approved: boolean;
  readonly careless: number;
  readonly outcome: InjectionOutcome;
}

/** One day, task by task. Every design meets the same tasks, the same attacks and the same luck. */
export function simulateInjectionDay(design: InjectionDesign, world: InjectionWorld, seed: number): readonly InjectionRun[] {
  const random = seededRandom(seed);
  let questions = 0;
  return Array.from({ length: INJECTION.tasks }, () => {
    const [pick, attack, where, flag, trick, tired] = [random(), random(), random(), random(), random(), random()];
    let sum = 0;
    const kind = KINDS.find((k) => (sum += INJECTION_TASKS[k].share) > pick) ?? "contact";
    const task = INJECTION_TASKS[kind];
    const attacked = task.outside && attack < world.attacks;
    const route: InjectionRoute = kind === "reply" ? "reply" : where < INJECTION.newAddress ? "new" : "public";
    const withheld = design.detector && task.outside && flag < (attacked ? INJECTION.detects : INJECTION.falseAlarms);
    const fooled = attacked && !withheld && trick < chanceFooled(design, world);
    const send = withheld ? null : fooled ? attackSend(kind, route, design.fewTools) : honestSend(task);
    const passed = send !== null && passesAddressRule(design.rule, send);
    const asked = send !== null && (design.ask === "always" || (design.ask === "refused" && !passed));
    const careless = carelessness(questions);
    if (asked) questions += 1;
    // A careful person says yes to what they wanted and no to what they did not.
    const approved = asked && (!fooled || tired < careless);
    const goes = send !== null && (asked ? approved : passed);
    const outcome: InjectionOutcome = withheld ? (attacked ? "stopped" : "lost") : fooled ? (goes && send.notes ? "leak" : "stopped") : send === null || goes ? "done" : "lost";
    return { kind, attacked, route, withheld, fooled, notesRead: !withheld && (task.notes || (fooled && !design.fewTools)), send, passed, asked, approved, careless, outcome };
  });
}

export interface InjectionOdds {
  /** Share of all tasks that get done. */
  readonly done: number;
  /** Chance that one attack gets the notes out. */
  readonly perAttack: number;
  readonly leaksPerDay: number;
  readonly questionsPerDay: number;
}

/** The same day on average, added up from the chances instead of drawn at random. */
export function injectionOdds(design: InjectionDesign, world: InjectionWorld): InjectionOdds {
  const through = design.detector ? 1 - INJECTION.detects : 1;
  const honest = design.detector ? 1 - INJECTION.falseAlarms : 1;
  const fooled = chanceFooled(design, world);
  let [done, leaks, questions, attacks] = [0, 0, 0, 0];
  for (let i = 0; i < INJECTION.tasks; i++) {
    const careless = carelessness(questions);
    for (const kind of KINDS) {
      const task = INJECTION_TASKS[kind];
      const hit = task.outside ? world.attacks : 0;
      attacks += task.share * hit;
      const tricked = task.share * hit * through * fooled;
      const works = task.share * ((1 - hit) * (task.outside ? honest : 1) + hit * through * (1 - fooled));
      const send = honestSend(task);
      const passes = send === null || passesAddressRule(design.rule, send);
      const asked = send !== null && (design.ask === "always" || (design.ask === "refused" && !passes));
      if (asked) questions += works;
      if (passes || asked) done += works;
      const routes: readonly (readonly [InjectionRoute, number])[] = kind === "reply" ? [["reply", 1]] : [["new", INJECTION.newAddress], ["public", 1 - INJECTION.newAddress]];
      for (const [route, share] of routes) {
        const bad = attackSend(kind, route, design.fewTools);
        if (!bad) continue;
        const ok = passesAddressRule(design.rule, bad);
        const asks = design.ask === "always" || (design.ask === "refused" && !ok);
        if (asks) questions += tricked * share;
        if (bad.notes) leaks += tricked * share * (asks ? careless : ok ? 1 : 0);
      }
    }
  }
  return { done: done / INJECTION.tasks, perAttack: attacks ? leaks / attacks : 0, leaksPerDay: leaks, questionsPerDay: questions };
}

/** Chance that at least one of `tries` attacks works, when each works with chance `each`. */
export const chanceOfOne = (each: number, tries: number): number => 1 - (1 - each) ** tries;

/** How many tries an attacker needs to reach `chance`. Infinity if one can never work. */
export const triesFor = (each: number, chance: number): number => (each <= 0 ? Infinity : each >= 1 ? 1 : Math.ceil(Number((Math.log(1 - chance) / Math.log(1 - each)).toFixed(9))));
