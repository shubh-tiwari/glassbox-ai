/**
 * Structured output: a schema becomes a state machine, and in every state only the tokens that it can follow are allowed.
 *
 * The state machine and the masking are the real method. The model is a small one: a token n-gram model, trained here
 * on a few hundred sloppy answers. How often people and models are sloppy is made up.
 */
import { seededRandom } from "../random.js";

/* ── From rules to a state machine ───────────────────────────────────── */

export type Rule =
  | { readonly kind: "chars"; readonly test: (c: string) => boolean }
  | { readonly kind: "all"; readonly parts: readonly Rule[] }
  | { readonly kind: "any"; readonly parts: readonly Rule[] }
  | { readonly kind: "repeat"; readonly part: Rule };

const text = (s: string): Rule => ({ kind: "all", parts: [...s].map((c) => ({ kind: "chars", test: (x) => x === c })) });
const all = (...parts: Rule[]): Rule => ({ kind: "all", parts });
const any = (...parts: Rule[]): Rule => ({ kind: "any", parts });
const repeat = (part: Rule): Rule => ({ kind: "repeat", part });
const maybe = (part: Rule): Rule => any(part, all());
const chars = (test: (c: string) => boolean): Rule => ({ kind: "chars", test });

const digit = chars((c) => c >= "0" && c <= "9");
const whole = any(text("0"), all(chars((c) => c >= "1" && c <= "9"), repeat(digit)));
const letter = chars((c) => c >= " " && c !== '"' && c !== "\\");
const words = all(text('"'), letter, repeat(letter), text('"'));

/** Follows the text one symbol at a time. A state is the set of places in the rule where we could be. */
export class Machine {
  private readonly edges: { test: ((c: string) => boolean) | null; to: number }[][] = [];
  private readonly end: number;
  private readonly states: number[][] = [];
  private readonly ids = new Map<string, number>();
  private readonly steps = new Map<string, number>();
  readonly start: number;

  constructor(rule: Rule) {
    const first = this.place();
    this.end = this.build(rule, first);
    this.start = this.state([first]);
  }
  private place(): number {
    return this.edges.push([]) - 1;
  }
  private build(rule: Rule, from: number): number {
    if (rule.kind === "chars") {
      const to = this.place();
      this.edges[from]!.push({ test: rule.test, to });
      return to;
    }
    if (rule.kind === "all") return rule.parts.reduce((at, part) => this.build(part, at), from);
    const hub = this.place();
    if (rule.kind === "repeat") {
      this.edges[from]!.push({ test: null, to: hub });
      this.edges[this.build(rule.part, hub)]!.push({ test: null, to: hub });
      return hub;
    }
    for (const part of rule.parts) {
      const start = this.place();
      this.edges[from]!.push({ test: null, to: start });
      this.edges[this.build(part, start)]!.push({ test: null, to: hub });
    }
    return hub;
  }
  private state(places: readonly number[]): number {
    const seen = new Set(places);
    for (const p of seen) for (const e of this.edges[p]!) if (!e.test) seen.add(e.to);
    const list = [...seen].sort((a, b) => a - b);
    const key = list.join();
    let id = this.ids.get(key);
    if (id === undefined) {
      id = this.states.push(list) - 1;
      this.ids.set(key, id);
    }
    return id;
  }
  /** The next state, or -1 if no text that goes on like this can be right. */
  step(state: number, c: string): number {
    if (state < 0) return -1;
    const key = `${state}${c}`;
    let to = this.steps.get(key);
    if (to === undefined) {
      const next = this.states[state]!.flatMap((p) => this.edges[p]!.filter((e) => e.test?.(c)).map((e) => e.to));
      to = next.length ? this.state(next) : -1;
      this.steps.set(key, to);
    }
    return to;
  }
  walk(state: number, s: string): number {
    for (const c of s) state = this.step(state, c);
    return state;
  }
  /** May the text end here? */
  done(state: number): boolean {
    return state >= 0 && this.states[state]!.includes(this.end);
  }
}

/* ── The task ────────────────────────────────────────────────────────── */

export type OrderId = "shirts" | "nosize" | "boxes";
export type Working = "none" | "first" | "last";
export type Allow = "anything" | "json" | "schema";
export interface Order {
  readonly name: string;
  readonly size: "S" | "M" | "L" | null;
  readonly count: number;
  readonly express: boolean;
}
export const ORDERS: Readonly<Record<OrderId, { readonly text: string; readonly answer: Order }>> = {
  shirts: { text: "Hi! Two large blue shirts for Ana, please. No rush.", answer: { name: "Ana", size: "L", count: 2, express: false } },
  nosize: { text: "Can I get three shirts for Ben? I need them tomorrow!", answer: { name: "Ben", size: null, count: 3, express: true } },
  boxes: { text: "Four boxes of small caps for Cleo, 12 in each. Any day is fine.", answer: { name: "Cleo", size: "S", count: 48, express: false } },
};
const STEPS: Readonly<Record<OrderId, readonly [string, string]>> = {
  shirts: ["two shirts, so 2", "2 shirts"],
  nosize: ["three shirts, so 3", "3 shirts"],
  boxes: ["4 boxes x 12 caps = 48", "4 boxes of 12"],
};

export interface SchemaDesign {
  readonly orNull: boolean;
  readonly working: Working;
}

/** The parts of the wanted answer in order: fixed text, or a rule for a value. */
export function schemaParts({ orNull, working }: SchemaDesign): { readonly text: string; readonly rule: Rule; readonly fixed: boolean }[] {
  const sizes = ["S", "M", "L"].map((s) => text(`"${s}"`));
  const fields: [string, string, Rule][] = [
    ["name", '"…"', words],
    ["size", orNull ? '"S" "M" "L" null' : '"S" "M" "L"', any(...sizes, ...(orNull ? [text("null")] : []))],
    ["count", "0 1 2 …", whole],
    ["express", "true false", any(text("true"), text("false"))],
  ];
  const steps: [string, string, Rule] = ["steps", '"…"', words];
  if (working === "first") fields.unshift(steps);
  if (working === "last") fields.push(steps);
  const fixed = (s: string) => ({ text: s, rule: text(s), fixed: true });
  return [...fields.flatMap(([key, label, rule], i) => [fixed(`${i ? ", " : "{"}"${key}": `), { text: label, rule, fixed: false }]), fixed("}")];
}

/** Any JSON object, with objects inside it up to two levels deep. Real JSON may nest without end, which needs a stack. */
function jsonRule(depth = 2): Rule {
  const gap = repeat(chars((c) => c === " " || c === "\n"));
  const escape = all(text("\\"), chars((c) => '"\\/bfnrt'.includes(c)));
  const string = all(text('"'), repeat(any(letter, escape)), text('"'));
  const number = all(maybe(text("-")), whole, maybe(all(text("."), digit, repeat(digit))));
  const value = any(string, number, text("true"), text("false"), text("null"), ...(depth > 1 ? [jsonRule(depth - 1)] : []));
  const member = all(string, gap, text(":"), gap, value, gap);
  return all(text("{"), gap, maybe(all(member, repeat(all(text(","), gap, member)))), text("}"));
}

const machines = new Map<string, Machine>();
export function machineFor(allow: "json" | "schema", design: SchemaDesign): Machine {
  const key = allow === "json" ? "json" : `${design.orNull}${design.working}`;
  let m = machines.get(key);
  if (!m) machines.set(key, (m = new Machine(allow === "json" ? jsonRule() : all(...schemaParts(design).map((p) => p.rule)))));
  return m;
}

/* ── Tokens ──────────────────────────────────────────────────────────── */

const PRINTABLE = Array.from({ length: 95 }, (_, i) => String.fromCharCode(32 + i));
const PIECES = [
  '{"', '": ', '": "', '", "', ', "', '"}', '",', "```", "json", "name", "size", "count", "express", "steps", "color", "blue", "null", "true", "false",
  "Ana", "Ben", "Cleo", "large", "small", "unknown", "not given", "two", "three", "forty-eight", "Sure! ", "Here is ", "the ", "order", " shirts", " boxes", " caps", " x ", " = ", "12", "48", "16", ", so ", " of ", "  ", " //", " no rush",
];
/** Token 0 ends the answer. */
export const STRUCTURED_TOKENS: readonly string[] = ["", "\n", ...PRINTABLE, ...PIECES];
export const END_TOKEN = 0;
const byLength = STRUCTURED_TOKENS.map((t, id) => ({ t, id })).filter(({ t }) => t).sort((a, b) => b.t.length - a.t.length);
/** Always the longest token that fits. */
export function structuredTokens(s: string): number[] {
  const out: number[] = [];
  for (let i = 0; i < s.length; ) {
    const hit = byLength.find(({ t }) => s.startsWith(t, i))!;
    out.push(hit.id);
    i += hit.t.length;
  }
  return out;
}

/* ── A small model with sloppy teachers ──────────────────────────────── */

const pick = <T,>(random: () => number, options: readonly (readonly [T, number])[]): T => {
  let u = random() * options.reduce((s, [, w]) => s + w, 0);
  for (const [value, w] of options) if ((u -= w) < 0) return value;
  return options.at(-1)![0];
};

/** One answer as the model saw them in training: mostly right, often not quite JSON. */
export function sloppyAnswer(id: OrderId, working: Working, random: () => number): string {
  type Odds = readonly (readonly [string, number])[];
  const { answer } = ORDERS[id];
  const size: Record<OrderId, Odds> = { shirts: [['"L"', 50], ['"large"', 40], ['"M"', 4]], nosize: [["null", 58], ['"unknown"', 16], ['"not given"', 10], ['"M"', 12], ['"L"', 4]], boxes: [['"S"', 42], ['"small"', 50], ['"M"', 4]] };
  const count: Record<OrderId, Odds> = {
    shirts: [["2", 84], ['"two"', 12], ["1", 4]],
    nosize: [["3", 84], ['"three"', 12], ["1", 4]],
    // Without working it out first, the total is a guess.
    boxes: working === "first" ? [["48", 90], ['"forty-eight"', 6], ["12", 4]] : [["48", 26], ["12", 46], ["4", 14], ["16", 10], ['"forty-eight"', 4]],
  };
  const steps: [string, string] = ["steps", `"${pick(random, [[STEPS[id][0], 85], [STEPS[id][1], 15]])}"`];
  const fields: [string, string][] = [
    ["name", `"${answer.name}"`],
    ["size", pick(random, size[id])],
    ["count", pick(random, count[id])],
  ];
  if (random() < 0.12) fields.push(["color", '"blue"']);
  if (random() < 0.92) fields.push(["express", pick(random, [[String(answer.express), 95], [String(!answer.express), 5]])]);
  if (working === "first") fields.unshift(steps);
  if (working === "last") fields.push(steps);
  const lines = random() < 0.15;
  const gap = lines ? "\n  " : " ";
  let s = `{${lines ? gap : ""}${fields.map(([k, v]) => `"${k}": ${v}`).join(`,${gap}`)}`;
  if (random() < 0.06) s += ",";
  if (random() < 0.05) s += " // no rush";
  s += lines ? "\n}" : "}";
  const wrap = pick(random, [["plain", 68], ["sure", 18], ["fence", 14]]);
  return wrap === "sure" ? `Sure! Here is the order: ${s}` : wrap === "fence" ? `\`\`\`json\n${s}\n\`\`\`` : s;
}

const ORDER = 8;
const LEAK = 0.02;
export class SloppyModel {
  private readonly counts = new Map<string, Map<number, number>>();
  private readonly cache = new Map<string, Float64Array>();
  constructor(id: OrderId, working: Working, examples = 400) {
    const random = seededRandom(11);
    for (let i = 0; i < examples; i++) {
      const tokens = [...structuredTokens(sloppyAnswer(id, working, random)), END_TOKEN];
      tokens.forEach((token, at) => {
        for (let n = 0; n <= Math.min(ORDER, at + 1); n++) {
          const key = this.key(tokens, at, n);
          let seen = this.counts.get(key);
          if (!seen) this.counts.set(key, (seen = new Map()));
          seen.set(token, (seen.get(token) ?? 0) + 1);
        }
      });
    }
  }
  /** The last n tokens before `at`. One place before the start stands for "nothing yet". */
  private key(tokens: readonly number[], at: number, n: number): string {
    let key = "";
    for (let i = at - n; i < at; i++) key += `${i < 0 ? "^" : tokens[i]},`;
    return key;
  }
  /** The chance of every token. Trust the longest context seen in training, and shorter ones a little. */
  next(tokens: readonly number[]): Float64Array {
    const at = tokens.length;
    const full = this.key(tokens, at, Math.min(ORDER, at + 1));
    const known = this.cache.get(full);
    if (known) return known;
    let p = new Float64Array(STRUCTURED_TOKENS.length).fill(1 / STRUCTURED_TOKENS.length);
    for (let n = 0; n <= Math.min(ORDER, at + 1); n++) {
      const seen = this.counts.get(this.key(tokens, at, n));
      if (!seen) break;
      let total = 0;
      for (const c of seen.values()) total += c;
      const keep = LEAK * seen.size;
      p = p.map((v) => (v * keep) / (total + keep));
      for (const [token, c] of seen) p[token]! += c / (total + keep);
    }
    this.cache.set(full, p);
    return p;
  }
}
const models = new Map<string, SloppyModel>();
export function modelFor(id: OrderId, working: Working): SloppyModel {
  const key = id + working;
  let m = models.get(key);
  if (!m) models.set(key, (m = new SloppyModel(id, working)));
  return m;
}

/* ── Writing ─────────────────────────────────────────────────────────── */

export interface StructuredDesign extends SchemaDesign {
  readonly allow: Allow;
  readonly temperature: number;
  readonly longest: number;
  /** Write text that has only one way to go on without asking the model. */
  readonly skip: boolean;
}
export interface WrittenToken {
  readonly token: number;
  /** Written by the rules alone. */
  readonly forced: boolean;
  /** The model's favourite was not allowed here. */
  readonly blocked: boolean;
  /** Share of the model's chance that the rules took away. */
  readonly lost: number;
}
export interface Written {
  readonly tokens: readonly WrittenToken[];
  readonly text: string;
  readonly calls: number;
  readonly ended: boolean;
}

const masks = new WeakMap<Machine, Map<number, Uint8Array>>();
/** Which tokens may come next? A token may cover several parts of the rule, so walk all of its symbols. */
export function allowedTokens(machine: Machine, state: number): Uint8Array {
  let of = masks.get(machine);
  if (!of) masks.set(machine, (of = new Map()));
  let mask = of.get(state);
  if (!mask) {
    mask = Uint8Array.from(STRUCTURED_TOKENS, (t, id) => ((id === END_TOKEN ? machine.done(state) : machine.walk(state, t) >= 0) ? 1 : 0));
    of.set(state, mask);
  }
  return mask;
}

const forcedCache = new WeakMap<Machine, Map<number, string>>();
/** The text that must come next, if there is only one way. */
export function forcedText(machine: Machine, state: number): string {
  let of = forcedCache.get(machine);
  if (!of) forcedCache.set(machine, (of = new Map()));
  const known = of.get(state);
  if (known !== undefined) return known;
  const from = state;
  let out = "";
  while (!machine.done(state)) {
    const next = ["\n", ...PRINTABLE].filter((c) => machine.step(state, c) >= 0);
    if (next.length !== 1) break;
    out += next[0];
    state = machine.step(state, next[0]!);
  }
  of.set(from, out);
  return out;
}

/** The chances after temperature and rules. They add up to 1. Temperature 0 takes the largest. */
export function maskedChances(p: Float64Array, mask: Uint8Array | null, temperature: number): Float64Array {
  let top = 0;
  for (let i = 0; i < p.length; i++) if ((!mask || mask[i]) && p[i]! > top) top = p[i]!;
  let total = 0;
  const out = p.map((v, i) => {
    if (mask && !mask[i]) return 0;
    const w = temperature === 0 ? (v === top ? 1 : 0) : (v / top) ** (1 / temperature);
    total += w;
    return w;
  });
  return out.map((v) => v / total);
}

export function writeAnswer(id: OrderId, design: StructuredDesign, random: () => number): Written {
  const model = modelFor(id, design.working);
  const machine = design.allow === "anything" ? null : machineFor(design.allow, design);
  const history: number[] = [];
  const tokens: WrittenToken[] = [];
  let state = machine?.start ?? 0;
  let written = "";
  let calls = 0;
  while (tokens.length < design.longest) {
    if (machine && design.skip) {
      const forced = forcedText(machine, state);
      if (forced) {
        for (const token of structuredTokens(forced)) {
          if (tokens.length >= design.longest) break;
          history.push(token);
          tokens.push({ token, forced: true, blocked: false, lost: 0 });
          written += STRUCTURED_TOKENS[token];
          state = machine.walk(state, STRUCTURED_TOKENS[token]!);
        }
        continue;
      }
      if (allowedTokens(machine, state).every((ok, i) => (i === END_TOKEN ? ok : !ok))) return { tokens, text: written, calls, ended: true };
    }
    calls++;
    const p = model.next(history);
    const mask = machine ? allowedTokens(machine, state) : null;
    const q = maskedChances(p, mask, design.temperature);
    let u = random();
    let token = q.findIndex((v) => (u -= v) < 0);
    if (token < 0) token = q.indexOf(Math.max(...q));
    if (token === END_TOKEN) return { tokens, text: written, calls, ended: true };
    let lost = 0;
    let best = 0;
    p.forEach((v, i) => {
      if (mask && !mask[i]) lost += v;
      if (v > p[best]!) best = i;
    });
    history.push(token);
    tokens.push({ token, forced: false, blocked: mask !== null && !mask[best], lost });
    written += STRUCTURED_TOKENS[token];
    if (machine) state = machine.walk(state, STRUCTURED_TOKENS[token]!);
  }
  return { tokens, text: written, calls, ended: false };
}

/** The choice that was made at one token: the model's own chances, and what the rules left of them. Null if there was no choice. */
export function choiceAt(id: OrderId, design: StructuredDesign, written: Written, at: number): { readonly before: Float64Array; readonly after: Float64Array; readonly mask: Uint8Array | null } | null {
  if (!written.tokens[at] || written.tokens[at].forced) return null;
  const history = written.tokens.slice(0, at).map((t) => t.token);
  const machine = design.allow === "anything" ? null : machineFor(design.allow, design);
  const mask = machine && allowedTokens(machine, machine.walk(machine.start, history.map((t) => STRUCTURED_TOKENS[t]).join("")));
  const p = modelFor(id, design.working).next(history);
  return { before: maskedChances(p, null, design.temperature), after: maskedChances(p, mask, design.temperature), mask };
}

/** Which part of the schema is being written, and where did the text leave the schema (symbol number, or null)? */
export function schemaProgress(answer: string, design: SchemaDesign): { readonly part: number; readonly left: number | null } {
  const parts = schemaParts(design).map((p) => new Machine(p.rule));
  let part = 0;
  let state = parts[0]!.start;
  for (let i = 0; i < answer.length; i++) {
    let to = parts[part]!.step(state, answer[i]!);
    if (to < 0 && parts[part]!.done(state) && part + 1 < parts.length) {
      part++;
      to = parts[part]!.step(parts[part]!.start, answer[i]!);
    }
    if (to < 0) return { part, left: i };
    state = to;
  }
  return { part, left: null };
}

/* ── Judging ─────────────────────────────────────────────────────────── */

export type Verdict = "right" | "wrong" | "shape" | "broken";
export interface Judged {
  readonly verdict: Verdict;
  readonly value: Readonly<Record<string, unknown>> | null;
}
/** broken: not JSON. shape: JSON, but not what the program expects. wrong: fits, but a value is not true. */
export function judgeAnswer(id: OrderId, answer: string, design: SchemaDesign): Judged {
  let value: Record<string, unknown>;
  try {
    value = JSON.parse(answer) as Record<string, unknown>;
  } catch {
    return { verdict: "broken", value: null };
  }
  const { size, count } = value;
  const keys = ["name", "size", "count", "express", ...(design.working === "none" ? [] : ["steps"])];
  const fits =
    Object.keys(value).length === keys.length && keys.every((k) => k in value) && typeof value.name === "string" && (["S", "M", "L"].includes(size as string) || (design.orNull && size === null)) && Number.isInteger(count) && typeof value.express === "boolean";
  if (!fits) return { verdict: "shape", value };
  const want = ORDERS[id].answer;
  return { verdict: (Object.keys(want) as (keyof Order)[]).every((k) => value[k] === want[k]) ? "right" : "wrong", value };
}

export interface StructuredTally extends Readonly<Record<Verdict, number>> {
  readonly total: number;
  readonly calls: number;
  readonly tokens: number;
}
export function tallyAnswers(id: OrderId, design: StructuredDesign, total = 200, seed = 5): StructuredTally {
  const random = seededRandom(seed);
  const out = { right: 0, wrong: 0, shape: 0, broken: 0, total, calls: 0, tokens: 0 };
  for (let i = 0; i < total; i++) {
    const w = writeAnswer(id, design, random);
    out[judgeAnswer(id, w.text, design).verdict]++;
    out.calls += w.calls / total;
    out.tokens += w.tokens.length / total;
  }
  return out;
}
