import { seededRandom } from "../random.js";

/**
 * One simulated minute of reads that pass a cache on their way to a database.
 *
 * Which item is read follows a Zipf distribution: the item at rank r is read in proportion to 1/r.
 * The database works on a fixed number of queries at once, each for a fixed time, first come first served.
 * A reader gives up after a while; the query it sent still runs. Times and rates are round numbers, not measurements.
 */
export type EvictPolicy = "random" | "lru" | "lfu" | "fading";
/** What happens when many readers miss the same item: all of them fetch it, one does, or one does while the rest get the old copy. */
export type RefreshMode = "all" | "one" | "old";
export type CacheTrouble = "none" | "scan" | "shift" | "restart" | "all";

export interface CacheDesign {
  /** Items the cache has room for. */
  readonly size: number;
  readonly evict: EvictPolicy;
  /** Seconds a copy may be used; null keeps it until it is pushed out. */
  readonly ttl: number | null;
  readonly deleteOnWrite: boolean;
  readonly refresh: RefreshMode;
}

export interface CacheTraffic {
  readonly perSecond: number;
  readonly trouble: CacheTrouble;
  readonly seed: number;
}

export const CACHING = {
  duration: 60,
  items: 2000,
  /** Items changed per second, all equally likely. */
  writes: 20,
  /** Queries the database works on at once, and how long each takes. */
  connections: 15,
  query: 0.05,
  timeout: 1,
  /** Counts are halved this often under the fading policy. */
  fadeEvery: 5,
  /** A job that reads old items, each once, at this rate. */
  scanRate: 100,
  /** How many of the favourites are replaced when taste changes. */
  shiftItems: 100,
  sample: 0.25,
} as const;

/** Queries per second the database can finish. */
export const DATABASE_CAPACITY = CACHING.connections / CACHING.query;

export interface CacheTimes {
  readonly scan: readonly [number, number] | null;
  readonly shift: number | null;
  readonly restart: number | null;
}

export function cacheTimes(trouble: CacheTrouble): CacheTimes {
  const has = (t: CacheTrouble) => trouble === t || trouble === "all";
  return { scan: has("scan") ? [8, 18] : null, shift: has("shift") ? 25 : null, restart: has("restart") ? 42 : null };
}

/** What one place in the cache holds: nothing, one of the most-read items right now, another item, or one the job read once. */
export const CELL = { empty: 0, popular: 1, other: 2, once: 3 } as const;

export interface CacheSample {
  readonly time: number;
  /** Totals so far. */
  readonly good: number;
  readonly failed: number;
  readonly hits: number;
  readonly outdated: number;
  readonly queries: number;
  /** Queries waiting for the database, and being worked on. */
  readonly waiting: number;
  readonly working: number;
  readonly cells: Uint8Array;
}

/** How a read was answered: from a fresh copy, from an old one, by its own query, or by waiting for someone else's. */
export const READ = { hit: 0, old: 1, query: 2, joined: 3 } as const;

export interface CacheResult {
  /** Reads by users. The job's own reads are not counted, only their load. */
  readonly reads: number;
  readonly good: number;
  readonly goodShare: number;
  readonly hitShare: number;
  /** Share of good answers that miss a change made before the read. */
  readonly outdatedShare: number;
  readonly p99: number;
  readonly queries: number;
  /** Most queries sent for one item at the same time. */
  readonly worstPile: number;
  readonly samples: readonly CacheSample[];
  readonly start: Float32Array;
  readonly end: Float32Array;
  readonly how: Uint8Array;
}

/** Share of all reads that go to the `top` most popular of `items`, when popularity falls as 1/rank. */
export function popularShare(top: number, items: number): number {
  let part = 0;
  let all = 0;
  for (let r = 1; r <= items; r++) {
    all += 1 / r;
    if (r <= top) part += 1 / r;
  }
  return part / all;
}

/** Hit rate needed so that the reads which miss, plus other queries, stay within a share of what the database can do. */
export const hitRateNeeded = (perSecond: number, capacity: number, target = 1, other = 0): number => Math.max(0, 1 - (capacity * target - other) / perSecond);

interface Entry {
  readonly slot: number;
  readonly item: number;
  version: number;
  expires: number;
  /** After this, not even the serve-old mode uses the copy. */
  gone: number;
  count: number;
  last: number;
}
interface Query {
  readonly item: number;
  readonly start: number;
  readonly end: number;
  /** Reads waiting for this answer. */
  readonly reads: number[];
}

export function simulateCache(design: CacheDesign, traffic: CacheTraffic): CacheResult {
  const { duration, items, query, connections, timeout } = CACHING;
  const times = cacheTimes(traffic.trouble);
  // Separate streams, so a change of design never changes the traffic.
  const readRandom = seededRandom(traffic.seed * 7919);
  const writeRandom = seededRandom(traffic.seed * 104729 + 1);
  const random = seededRandom(traffic.seed * 1299709 + 2);

  const cumulative = new Float64Array(items);
  let sum = 0;
  for (let r = 0; r < items; r++) cumulative[r] = sum += 1 / (r + 1);
  const drawRank = () => {
    const u = readRandom() * sum;
    let [low, high] = [0, items - 1];
    while (low < high) {
      const middle = (low + high) >> 1;
      if (cumulative[middle]! < u) low = middle + 1;
      else high = middle;
    }
    return low;
  };
  const shifted = (now: number) => times.shift !== null && now >= times.shift;
  /** New favourites trade places with items nobody cared about. The same swap turns an item back into its rank. */
  const swap = (rank: number, now: number) => (!shifted(now) || rank >= items ? rank : rank < CACHING.shiftItems ? rank + items / 2 : rank >= items / 2 && rank < items / 2 + CACHING.shiftItems ? rank - items / 2 : rank);

  const start: number[] = [];
  for (let t = -Math.log(1 - readRandom()) / traffic.perSecond; t < duration; t -= Math.log(1 - readRandom()) / traffic.perSecond) start.push(t);
  const wanted = start.map((t) => swap(drawRank(), t));
  const writes: number[][] = Array.from({ length: items }, () => []);
  const writeList: { t: number; item: number }[] = [];
  for (let t = -Math.log(1 - writeRandom()) / CACHING.writes; t < duration; t -= Math.log(1 - writeRandom()) / CACHING.writes) {
    const item = Math.floor(writeRandom() * items);
    writes[item]!.push(t);
    writeList.push({ t, item });
  }
  const versionAt = (item: number, t: number) => {
    let v = 0;
    for (const w of writes[item] ?? []) if (w <= t) v++;
    return v;
  };

  const end = new Float32Array(start.length);
  const how = new Uint8Array(start.length);
  const outdated = new Uint8Array(start.length);

  /** Oldest use first, so the first entry is the least recently used one. */
  const cache = new Map<number, Entry>();
  let free = Array.from({ length: design.size }, (_, i) => design.size - 1 - i);
  const life = design.ttl ?? Infinity;

  const evictOne = () => {
    let victim: Entry | undefined;
    if (design.evict === "lru") victim = cache.values().next().value;
    else if (design.evict === "random") {
      let k = Math.floor(random() * cache.size);
      for (const e of cache.values()) if (k-- === 0) { victim = e; break; }
    } else for (const e of cache.values()) if (!victim || e.count < victim.count || (e.count === victim.count && e.last < victim.last)) victim = e;
    cache.delete(victim!.item);
    free.push(victim!.slot);
  };
  const touch = (e: Entry, now: number) => {
    e.count++;
    e.last = now;
    cache.delete(e.item);
    cache.set(e.item, e);
  };
  const store = (item: number, version: number, now: number) => {
    if (design.size === 0) return;
    const old = cache.get(item);
    if (old) {
      Object.assign(old, { version, expires: now + life, gone: now + 2 * life });
      return;
    }
    if (free.length === 0) evictOne();
    cache.set(item, { slot: free.pop()!, item, version, expires: now + life, gone: now + 2 * life, count: 1, last: now });
  };
  // The minute starts with a cache that was filled just now, the most popular items last.
  for (let r = Math.min(design.size, items) - 1; r >= 0; r--) store(r, 0, 0);

  // Every query takes the same time, so queries finish in the order they were sent.
  const queries: Query[] = [];
  let finished = 0;
  let begun = 0;
  const inFlight = new Map<number, { query: Query; count: number }>();
  let worstPile = 0;
  const ask = (item: number, now: number, read: number | null): void => {
    const pending = inFlight.get(item);
    if (pending && design.refresh !== "all") {
      if (read !== null) pending.query.reads.push(read);
      return;
    }
    const begin = Math.max(now, queries.length >= connections ? queries[queries.length - connections]!.end : 0);
    const q: Query = { item, start: begin, end: begin + query, reads: read === null ? [] : [read] };
    queries.push(q);
    const count = (pending?.count ?? 0) + 1;
    worstPile = Math.max(worstPile, count);
    inFlight.set(item, { query: q, count });
  };
  const complete = (q: Query) => {
    const version = versionAt(q.item, q.start);
    for (const i of q.reads) {
      end[i] = q.end;
      if (versionAt(q.item, start[i]!) > version) outdated[i] = 1;
    }
    const pending = inFlight.get(q.item)!;
    if (--pending.count === 0) inFlight.delete(q.item);
    store(q.item, version, q.end);
  };

  const read = (i: number) => {
    const item = wanted[i]!;
    const now = start[i]!;
    const e = cache.get(item);
    if (e && (now < e.expires || (design.refresh === "old" && now < e.gone))) {
      how[i] = now < e.expires ? READ.hit : READ.old;
      end[i] = now;
      if (versionAt(item, now) > e.version) outdated[i] = 1;
      touch(e, now);
      if (now >= e.expires) ask(item, now, null);
      return;
    }
    how[i] = inFlight.has(item) && design.refresh !== "all" ? READ.joined : READ.query;
    ask(item, now, i);
  };

  const events: { t: number; run: () => void }[] = [];
  if (times.scan) for (let k = 0; k < (times.scan[1] - times.scan[0]) * CACHING.scanRate; k++) {
    const t = times.scan[0] + k / CACHING.scanRate;
    events.push({ t, run: () => ask(items + k, t, null) });
  }
  if (design.deleteOnWrite) for (const w of writeList) events.push({ t: w.t, run: () => {
    const e = cache.get(w.item);
    if (!e) return;
    cache.delete(w.item);
    free.push(e.slot);
  } });
  if (times.restart !== null) events.push({ t: times.restart, run: () => {
    cache.clear();
    free = Array.from({ length: design.size }, (_, i) => design.size - 1 - i);
  } });
  if (design.evict === "fading") for (let t: number = CACHING.fadeEvery; t < duration; t += CACHING.fadeEvery) events.push({ t, run: () => cache.forEach((e) => (e.count /= 2)) });

  // Answers can arrive for a while after the last read, so the picture runs a little longer than the minute.
  const frames: Omit<CacheSample, "good" | "failed" | "hits" | "outdated">[] = [];
  const last = duration + timeout;
  for (let k = 0; k <= last / CACHING.sample; k++) {
    const t = k * CACHING.sample;
    events.push({ t, run: () => {
      while (begun < queries.length && queries[begun]!.start <= t) begun++;
      const cells = new Uint8Array(design.size);
      cache.forEach((e) => {
        const rank = swap(e.item, t);
        cells[e.slot] = e.item >= items ? CELL.once : rank < design.size ? CELL.popular : CELL.other;
      });
      frames.push({ time: t, queries: queries.length, waiting: queries.length - begun, working: begun - finished, cells });
    } });
  }
  events.sort((a, b) => a.t - b.t);

  let nextRead = 0;
  let nextEvent = 0;
  for (;;) {
    const tr = start[nextRead] ?? Infinity;
    const te = events[nextEvent]?.t ?? Infinity;
    const tq = queries[finished]?.end ?? Infinity;
    if (tr === Infinity && te === Infinity && tq === Infinity) break;
    if (tq <= tr && tq <= te) complete(queries[finished++]!);
    else if (te <= tr) events[nextEvent++]!.run();
    else read(nextRead++);
  }

  // Count each read when it is answered, or when its reader gives up.
  const bins = frames.map(() => ({ good: 0, failed: 0, hits: 0, outdated: 0 }));
  const waits: number[] = [];
  start.forEach((t, i) => {
    const wait = end[i]! - t;
    const ok = wait <= timeout;
    waits.push(Math.min(Math.max(0, wait), timeout));
    const bin = bins[Math.min(bins.length - 1, Math.ceil((t + Math.min(Math.max(0, wait), timeout)) / CACHING.sample))]!;
    if (!ok) bin.failed++;
    else {
      bin.good++;
      if (how[i]! <= READ.old) bin.hits++;
      if (outdated[i]) bin.outdated++;
    }
  });
  const total = { good: 0, failed: 0, hits: 0, outdated: 0 };
  const samples = frames.map((frame, k): CacheSample => {
    for (const key of ["good", "failed", "hits", "outdated"] as const) total[key] += bins[k]![key];
    return { ...frame, ...total };
  });
  waits.sort((a, b) => a - b);
  return {
    reads: start.length,
    good: total.good,
    goodShare: total.good / start.length,
    hitShare: how.reduce((n, h) => n + (h <= READ.old ? 1 : 0), 0) / start.length,
    outdatedShare: total.good ? total.outdated / total.good : 0,
    p99: waits[Math.ceil(0.99 * waits.length) - 1]!,
    queries: queries.length,
    worstPile,
    samples,
    start: Float32Array.from(start),
    end,
    how,
  };
}
