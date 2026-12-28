import { MODEL_PRESETS } from "../config/presets.js";
import { seededRandom } from "../random.js";
import { GiB } from "../units.js";
import { estimateKvCache } from "./kv-cache.js";

/**
 * A server that keeps the KV values of finished prompts, cut into blocks. A block can only be reused if everything
 * before it is the same too, so the stored blocks form a tree, and a hit is always the start of a prompt.
 * All speeds and lengths are round assumptions.
 */
export const PREFIX = {
  seconds: 40,
  /** Prompt tokens a GPU reads per second. It reads one prompt at a time. */
  readSpeed: 10_000,
  /** Tokens per second of one answer while it is written. Writing does not slow reading down here. */
  writeSpeed: 80,
  /** Price of a reused prompt token, as a share of a new one. */
  reusedPrice: 0.1,
  /** Tokens: instructions and tools at the start of every prompt, and a line with the date and time. */
  instructions: 2500,
  date: 16,
  /** "Same start, unless busy" looks elsewhere when the wait is longer than this many seconds. */
  patience: 0.5,
} as const;

/** KV values of one token of the 8B model, in bytes. */
export const PREFIX_TOKEN_BYTES = estimateKvCache({ ...MODEL_PRESETS["llama3-8b"], batchSize: 1, contextLength: 1, precision: "FP16" }).bytesPerToken;

export type PrefixDate = "top" | "day" | "end";
export type PrefixTraffic = "mix" | "chats" | "documents" | "agents";
export type PrefixRoute = "turn" | "same" | "sameUnlessBusy";

export interface PrefixDesign {
  readonly reuse: boolean;
  /** Where the date goes: at the top with the time, at the top with only the day, or in the newest message. */
  readonly date: PrefixDate;
  /** Tokens per block. */
  readonly block: number;
  /** GiB for stored blocks on every GPU. */
  readonly memory: number;
  readonly gpus: number;
  readonly route: PrefixRoute;
}

export type PartKind = "instructions" | "date" | "document" | "chat" | "question" | "answer";

/** A run of tokens. The same `id` always means the same tokens. */
export interface PromptPart {
  readonly id: string;
  readonly kind: PartKind;
  readonly tokens: number;
}

export interface PrefixRequest {
  readonly at: number;
  readonly traffic: Exclude<PrefixTraffic, "mix">;
  /** Which chat, document or agent run it belongs to, and the how-manieth request of it this is, from 1. */
  readonly thread: string;
  readonly turn: number;
  readonly parts: readonly PromptPart[];
  readonly answer: PromptPart;
}

/** Requests of 40 seconds, in order of arrival. The same for every design except for where the date goes. */
export function prefixTraffic(kind: PrefixTraffic, perSecond: number, date: PrefixDate, seed: number): PrefixRequest[] {
  const random = seededRandom(seed);
  const between = (a: number, b: number) => Math.round(a + (b - a) * random());
  interface Turn { at: number; traffic: PrefixRequest["traffic"]; thread: string; turn: number; ask: number; answer: number; document: PromptPart | null; keep: boolean }
  const turns: Turn[] = [];
  const total = Math.round(perSecond * PREFIX.seconds);
  for (let thread = 0; turns.length < total * 1.4; thread++) {
    const traffic = kind === "mix" ? (["chats", "documents", "agents"] as const)[thread % 3]! : kind;
    let at = random() * PREFIX.seconds * 0.9;
    if (traffic === "documents") {
      // Popular documents get several questions, each from someone new.
      const document: PromptPart = { id: `d${thread}`, kind: "document", tokens: between(3000, 7000) };
      for (let q = 1, n = between(2, 7); q <= n; q++, at += 2 + random() * 8) turns.push({ at, traffic, thread: `d${thread}`, turn: q, ask: between(20, 60), answer: between(80, 240), document, keep: false });
    } else {
      const agent = traffic === "agents";
      for (let q = 1, n = agent ? between(5, 9) : between(2, 6); q <= n; q++) {
        const answer = agent ? between(40, 120) : between(100, 320);
        // A chat brings short messages, an agent the long results of its tools.
        turns.push({ at, traffic, thread: `${agent ? "a" : "c"}${thread}`, turn: q, ask: agent && q > 1 ? between(400, 1200) : between(20, 120), answer, document: null, keep: true });
        at += answer / PREFIX.writeSpeed + (agent ? 0.8 + random() : 3 + random() * 6);
      }
    }
  }
  // Drop whole threads until the number of requests in time fits, so that no chat has holes.
  const inTime = turns.filter((t) => t.at < PREFIX.seconds);
  const names = [...new Set(inTime.map((t) => t.thread))];
  const kept = new Set<string>();
  let count = 0;
  for (const name of names) {
    const size = inTime.filter((t) => t.thread === name).length;
    if (count + size > total) continue;
    kept.add(name);
    count += size;
  }
  const line = (id: string): PromptPart => ({ id, kind: "date", tokens: PREFIX.date });
  const history = new Map<string, PromptPart[]>();
  return inTime
    .filter((t) => kept.has(t.thread))
    .sort((a, b) => a.at - b.at)
    .map((t, i) => {
      const name = `${t.thread}.${t.turn}`;
      const past = history.get(t.thread) ?? [];
      const ask: PromptPart[] = [...(date === "end" ? [line(`t${i}`)] : []), { id: `q${name}`, kind: "question", tokens: t.ask }];
      const answer: PromptPart = { id: `r${name}`, kind: "answer", tokens: t.answer };
      const parts: PromptPart[] = [...(date === "end" ? [] : [line(date === "top" ? `t${i}` : "day")]), { id: "s", kind: "instructions", tokens: PREFIX.instructions }, ...(t.document ? [t.document] : []), ...past, ...ask];
      if (t.keep) history.set(t.thread, [...past, ...ask.map((p) => (p.kind === "question" ? { ...p, kind: "chat" as const } : p)), { ...answer, kind: "chat" }]);
      return { at: t.at, traffic: t.traffic, thread: t.thread, turn: t.turn, parts, answer };
    });
}

export const partTokens = (parts: readonly PromptPart[]): number => parts.reduce((sum, p) => sum + p.tokens, 0);

/** A 53-bit hash of a text (cyrb53): enough that two different blocks here never get the same key. */
function textHash(text: string): string {
  let [a, b] = [0xdeadbeef, 0x41c6ce57];
  for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i);
    a = Math.imul(a ^ c, 2654435761);
    b = Math.imul(b ^ c, 1597334677);
  }
  a = Math.imul(a ^ (a >>> 16), 2246822507) ^ Math.imul(b ^ (b >>> 13), 3266489909);
  b = Math.imul(b ^ (b >>> 16), 2246822507) ^ Math.imul(a ^ (a >>> 13), 3266489909);
  return (4294967296 * (2097151 & b) + (a >>> 0)).toString(36);
}

/**
 * The key of every full block: a hash of the tokens in it and of the key before it. So two blocks have the same key
 * only if the whole text up to their end is the same.
 */
export function blockKeys(parts: readonly PromptPart[], block: number): string[] {
  const keys: string[] = [];
  let [content, room, before] = ["", block, ""];
  for (const { id, tokens } of parts) {
    let from = 0;
    while (from < tokens) {
      const take = Math.min(room, tokens - from);
      content += `${id}:${from}+${take} `;
      from += take;
      room -= take;
      if (room === 0) {
        before = textHash(`${before}|${content}`);
        keys.push(before);
        [content, room] = ["", block];
      }
    }
  }
  return keys;
}

/** One time that a block was stored. */
export interface StoredSpan {
  readonly from: number;
  /** Infinity if it was still there at the end. */
  until: number;
}

export interface PrefixBlock {
  readonly id: number;
  readonly parent: number | null;
  readonly gpu: number;
  /** Place in the prompt, in blocks from the start. */
  readonly depth: number;
  readonly stored: StoredSpan[];
}

export interface PrefixServed {
  readonly gpu: number;
  readonly start: number;
  /** When the prompt is read and the first token appears. */
  readonly first: number;
  readonly end: number;
  readonly prompt: number;
  readonly reused: number;
  /** Blocks of prompt and answer, from the start. */
  readonly path: readonly number[];
}

export interface PrefixResult {
  readonly requests: readonly PrefixRequest[];
  readonly served: readonly PrefixServed[];
  readonly blocks: readonly PrefixBlock[];
  /** Share of all prompt tokens that were reused. */
  readonly reusedShare: number;
  readonly typicalWait: number;
  /** One request in twenty waits longer than this for its first token. */
  readonly slowWait: number;
  /** Price of all prompt tokens, as a share of the price without reuse. */
  readonly price: number;
  /** The most blocks stored at one time, on all GPUs together. */
  readonly peakBlocks: number;
  readonly evicted: number;
  /** Requests on each GPU. */
  readonly load: readonly number[];
}

/** Stored blocks of one GPU. The order of the map is the order of use: least recently used first. */
class BlockStore {
  readonly held = new Map<string, { block: PrefixBlock; users: number }>();
  evicted = 0;
  constructor(private readonly room: number) {}

  match(keys: readonly string[]): number {
    let n = 0;
    while (n < keys.length && this.held.has(keys[n]!)) n++;
    return n;
  }

  /** Mark as used, last block first. So a block always leaves before the one it builds on. */
  touch(keys: readonly string[]): void {
    for (let i = keys.length - 1; i >= 0; i--) {
      const entry = this.held.get(keys[i]!);
      if (entry) {
        this.held.delete(keys[i]!);
        this.held.set(keys[i]!, entry);
      }
    }
  }

  hold(keys: readonly string[], by: 1 | -1): void {
    for (const key of keys) {
      const entry = this.held.get(key);
      if (entry) entry.users += by;
    }
  }

  /** Make room for one block by dropping the least recently used one that no request is using. */
  makeRoom(at: number): boolean {
    if (this.held.size < this.room) return true;
    for (const [key, entry] of this.held) {
      if (entry.users > 0) continue;
      entry.block.stored.at(-1)!.until = at;
      this.held.delete(key);
      this.evicted++;
      return true;
    }
    return false;
  }
}

const quantile = (values: readonly number[], q: number): number => [...values].sort((a, b) => a - b)[Math.min(values.length - 1, Math.floor(q * values.length))] ?? 0;

export function simulatePrefix(design: PrefixDesign, traffic: { readonly kind: PrefixTraffic; readonly perSecond: number; readonly seed: number }): PrefixResult {
  const requests = prefixTraffic(traffic.kind, traffic.perSecond, design.date, traffic.seed);
  const room = Math.floor((design.memory * GiB) / (PREFIX_TOKEN_BYTES * design.block));
  const stores = Array.from({ length: design.gpus }, () => new BlockStore(room));
  const free = new Array<number>(design.gpus).fill(0);
  const blocks: PrefixBlock[] = [];
  const ids = stores.map(() => new Map<string, number>());
  const served: PrefixServed[] = [];
  const ending: { at: number; gpu: number; keys: string[]; held: string[] }[] = [];
  let peakBlocks = 0;

  /** Store what is missing of a chain, and keep it in use. Returns the keys that are stored now. */
  const store = (gpu: number, keys: readonly string[], at: number): string[] => {
    const s = stores[gpu]!;
    const here = s.match(keys);
    s.hold(keys.slice(0, here), 1);
    let n = here;
    for (; n < keys.length && s.makeRoom(at); n++) {
      const key = keys[n]!;
      let id = ids[gpu]!.get(key);
      if (id === undefined) {
        id = blocks.length;
        ids[gpu]!.set(key, id);
        blocks.push({ id, parent: n ? ids[gpu]!.get(keys[n - 1]!)! : null, gpu, depth: n, stored: [] });
      }
      blocks[id]!.stored.push({ from: at, until: Infinity });
      s.held.set(key, { block: blocks[id]!, users: 1 });
    }
    const now = keys.slice(0, n);
    s.touch(now);
    peakBlocks = Math.max(peakBlocks, stores.reduce((sum, x) => sum + x.held.size, 0));
    return now;
  };
  /** Finish the answers that end before `at`: their blocks are stored too, and nothing holds them any more. */
  const finishUntil = (gpu: number, at: number) => {
    for (const done of ending.filter((e) => e.gpu === gpu && e.at <= at).sort((a, b) => a.at - b.at)) {
      const now = store(gpu, done.keys, done.at);
      stores[gpu]!.hold(now, -1);
      stores[gpu]!.hold(done.held, -1);
      ending.splice(ending.indexOf(done), 1);
    }
  };

  requests.forEach((request, i) => {
    const keys = blockKeys(request.parts, design.block);
    const waits = free.map((f) => Math.max(0, f - request.at));
    const quiet = waits.indexOf(Math.min(...waits));
    let gpu = i % design.gpus;
    if (design.route !== "turn") {
      const matches = stores.map((s) => s.match(keys));
      const most = Math.max(...matches);
      // Equal matches go to the shortest wait.
      gpu = matches.reduce((best, m, g) => (m === most && (matches[best] !== most || waits[g]! < waits[best]!) ? g : best), 0);
      if (design.route === "sameUnlessBusy" && waits[gpu]! - waits[quiet]! > PREFIX.patience) gpu = quiet;
    }
    const start = Math.max(request.at, free[gpu]!);
    finishUntil(gpu, start);
    const prompt = partTokens(request.parts);
    // The last token always has to be read, because the first answer token comes out of it.
    const found = design.reuse ? keys.slice(0, stores[gpu]!.match(keys)) : [];
    const reused = Math.min(prompt - 1, found.length * design.block);
    const first = start + (prompt - reused) / PREFIX.readSpeed;
    free[gpu] = first;
    const end = first + request.answer.tokens / PREFIX.writeSpeed;
    let path: number[] = [];
    if (design.reuse) {
      // Other answers may end while this prompt is read. What it reuses must not be dropped by them.
      stores[gpu]!.hold(found, 1);
      finishUntil(gpu, first);
      const held = store(gpu, keys, first);
      stores[gpu]!.hold(found, -1);
      const all = blockKeys([...request.parts, request.answer], design.block);
      ending.push({ at: end, gpu, keys: all, held });
      path = all as unknown as number[];
    }
    served.push({ gpu, start, first, end, prompt, reused, path });
  });
  stores.forEach((_, gpu) => finishUntil(gpu, Infinity));

  const total = served.reduce((sum, s) => sum + s.prompt, 0);
  const reused = served.reduce((sum, s) => sum + s.reused, 0);
  const waits = served.map((s, i) => s.first - requests[i]!.at);
  return {
    requests,
    served: served.map((s) => ({ ...s, path: (s.path as unknown as string[]).map((key) => ids[s.gpu]!.get(key)).filter((id) => id !== undefined) })),
    blocks,
    reusedShare: reused / total,
    typicalWait: quantile(waits, 0.5),
    slowWait: quantile(waits, 0.95),
    price: (total - reused * (1 - PREFIX.reusedPrice)) / total,
    peakBlocks,
    evicted: stores.reduce((sum, s) => sum + s.evicted, 0),
    load: free.map((_, g) => served.filter((s) => s.gpu === g).length),
  };
}

/** Blocks in a row that belong to the same prompts and were stored together: one box in the picture of the tree. */
export interface PrefixRun {
  readonly gpu: number;
  readonly blocks: readonly number[];
  /** Place in the prompt of the first block, in blocks. */
  readonly depth: number;
  /** Rows it covers. Every prompt that ends its own way has a row; what several share covers all of theirs. */
  readonly top: number;
  readonly rows: number;
  /** Every time it was stored: when, and when each of its blocks was dropped. Later blocks go first. */
  readonly stored: readonly { readonly from: number; readonly until: readonly number[] }[];
}

export interface PrefixTree {
  readonly runs: readonly PrefixRun[];
  readonly rows: number;
  /** The run of every block. */
  readonly runOf: readonly number[];
}

/** The tree of all blocks that were ever stored, laid out in rows. */
export function prefixTree(blocks: readonly PrefixBlock[], gpus: number): PrefixTree {
  const children: number[][] = blocks.map(() => []);
  const roots: number[][] = Array.from({ length: gpus }, () => []);
  for (const b of blocks) (b.parent === null ? roots[b.gpu]! : children[b.parent]!).push(b.id);
  const born = (id: number) => blocks[id]!.stored.map((s) => s.from).join();
  const runs: PrefixRun[] = [];
  const runOf: number[] = [];
  let row = 0;
  const place = (first: number) => {
    const list = [first];
    let last = first;
    while (children[last]!.length === 1 && born(children[last]![0]!) === born(first)) list.push((last = children[last]![0]!));
    const at = runs.length;
    const top = row;
    runs.push(null as unknown as PrefixRun);
    for (const id of list) runOf[id] = at;
    if (children[last]!.length) children[last]!.forEach(place);
    else row++;
    runs[at] = { gpu: blocks[first]!.gpu, blocks: list, depth: blocks[first]!.depth, top, rows: row - top, stored: blocks[first]!.stored.map((s, i) => ({ from: s.from, until: list.map((id) => blocks[id]!.stored[i]!.until) })) };
  };
  roots.forEach((list) => list.forEach(place));
  return { runs, rows: row, runOf };
}

/** How many blocks of a run are stored at a moment. They always are the first ones. */
export function storedInRun(run: PrefixRun, at: number): number {
  for (const s of run.stored) if (s.from <= at) {
    const n = s.until.findIndex((until) => until <= at);
    if (n !== 0) return n < 0 ? s.until.length : n;
  }
  return 0;
}
