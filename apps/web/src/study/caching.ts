import { hitRateNeeded } from "@glassbox/inference-core";
import type { AgentStage } from "./agents";

export const CACHING_STAGE: Omit<AgentStage, "id"> & { readonly id: "caching" } = {
  id: "caching",
  name: "Caching",
  questions: [
    {
      id: "cache-1",
      kind: "systems",
      q: "Every read of a popular item goes through a cache. The copy expires and the database falls over. What happened, and how do you prevent it?",
      a: "A stampede. Until the first query returns, every reader misses and sends the same query, and the slower the database gets, the longer that lasts. Let one reader fetch while the others wait for its answer. Better still, keep serving the old copy while it is refreshed in the background. For the few hottest items, refresh before they expire.",
      follow: ["You have 200 app servers. Is one fetch per server enough?", "Many items were loaded at the same moment with the same lifetime. What do you change?"],
    },
    {
      id: "cache-2",
      kind: "systems",
      q: "How do you keep a cache in step with the database?",
      a: "Change the database first, then delete the copy, and let the next read fetch it again. Deleting is safer than writing the new value into the cache, because two writers can finish in the wrong order. Add a lifetime as a safety net for deletes that get lost. If you need stronger guarantees, send deletes from the database's change log, or store version numbers so an older value cannot replace a newer one.",
      follow: ["Even so, a reader can put an old value back. How? (It read the database before the write and stored its answer after the delete.)"],
    },
    {
      id: "cache-3",
      kind: "concepts",
      q: "Compare LRU and LFU. When does each one fail?",
      a: "LRU throws out what has gone unused the longest. It adapts fast, but a job that reads many items once flushes the favourites. LFU throws out what is used least, so a scan cannot hurt it, but items that were popular yesterday keep their high counts and block new ones. Good policies mix both: let counts fade over time, or admit a new item only if it is used more than the one it would replace.",
      follow: ["Redis does not keep an exact LRU order. What does it do? (It samples a few keys and evicts the best candidate.)"],
    },
    {
      id: "cache-4",
      kind: "systems",
      q: "Your cache cluster restarts empty at peak time. What happens, and what is your plan?",
      a: "The database gets the full traffic, often many times what it can take, and may stay overloaded even after the cache starts to fill. Plan for it: merge identical queries, cap how many reach the database and refuse the rest quickly, and fill the most popular items before taking traffic. Spread the cache over several machines with copies, so that one restart loses only a part. And test it, because a cache that must never fail is really part of your database.",
    },
    {
      id: "cache-5",
      kind: "concepts",
      q: "When should you not add a cache?",
      a: "When few items are read more than once, when answers must always be up to date, or when a better index or query would solve the problem. A cache adds a second copy of the truth, with its own failures and bugs that are hard to reproduce. Measure first: how often would it hit, and what does a miss cost?",
      follow: ["Where else could the copy live? (In the browser, at a CDN, in the app's own memory.)"],
    },
  ],
  compute: [
    { id: "cache-c1", kind: "systems", q: "A site gets 12,000 reads a second. Its database can answer 1,500 a second, and you want it at most 80% busy. What hit rate does the cache need, in percent?", answer: hitRateNeeded(12000, 1500, 0.8) * 100, unit: "%", tolerance: 0.002, working: "1,500 × 0.8 = 1,200 reads a second may miss. 1,200 ÷ 12,000 = 10%, so 90% must hit." },
    { id: "cache-c2", kind: "systems", q: "After a change, the hit rate falls from 99% to 95%. By what factor does the load on the database grow?", answer: 5, unit: "times", tolerance: 0.001, working: "Only the misses reach the database. They go from 1% to 5% of reads, which is 5 times as many. A small drop in hit rate can be a large jump in load." },
  ],
};
