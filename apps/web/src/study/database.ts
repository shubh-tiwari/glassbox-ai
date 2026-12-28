import { dbCopiesNeeded } from "@glassbox/inference-core";
import type { AgentStage } from "./agents";

export const DATABASE_STAGE: Omit<AgentStage, "id"> & { readonly id: "database-scaling" } = {
  id: "database-scaling",
  name: "Database scaling",
  questions: [
    {
      id: "db-1",
      kind: "systems",
      q: "The database is at its limit. What do you try, and in which order?",
      a: "First find out what fills it: a few queries usually cause most of the work, and an index or a better query can cut that a hundredfold. Then a bigger machine, which changes nothing in the code. If reads are the problem, a cache or read copies. Move large or unrelated tables to a database of their own. Shard only when the writes or the size of the data no longer fit one machine, because sharding makes joins, transactions and every later change harder.",
      follow: ["How do you see whether reads or writes are the problem?", "Why not add an index for every query? (Each one is extra work on every write, and takes memory.)"],
    },
    {
      id: "db-2",
      kind: "systems",
      q: "Someone changes their address, reloads the page and sees the old one. Why, and how do you fix it?",
      a: "The write went to the leader and the reload was answered by a copy that had not caught up. Send that person's reads to the leader for a few seconds after a write. Or remember the position of their last write in the log, and only use copies that have reached it. The position is exact and works at any lag, but it must travel along with the user, for example in the session. Waiting for one copy before you say “saved” is not enough: the read may go to another copy.",
      follow: ["They save on the phone and look on the laptop. Does your fix still work?"],
    },
    {
      id: "db-3",
      kind: "systems",
      q: "The leader dies. What can go wrong while a copy takes over?",
      a: "Changes that had not reached any copy are lost, even if people were told they were saved. To avoid that, wait for at least one copy before confirming; the price is one network trip on every write, and writes stop if no copy answers. The bigger danger is two leaders: the old one was only slow or cut off, and still takes writes. So a majority must agree on the new leader, and the old one must be shut out, for example with a growing term number that storage and copies check.",
      follow: ["How long do you wait before you call a leader dead? What if you are too quick?"],
    },
    {
      id: "db-4",
      kind: "systems",
      q: "How do you choose a shard key?",
      a: "Look at the most frequent queries and pick a key that nearly all of them name, so that each goes to one shard. It needs many different values, and no value may carry too large a part of the traffic. A date or a counting number sends every new row to the last shard. A random ID spreads writes perfectly, but a question about one customer must then ask everywhere. For an app with many customers, the customer ID is the usual choice, with a special rule for the few very big ones.",
      follow: ["One customer makes up 30% of the traffic. What now? (Give them their own shard, or add a number to the key that spreads them over several.)"],
    },
    {
      id: "db-5",
      kind: "systems",
      q: "How do you add a shard without stopping the shop?",
      a: "Do not use the remainder of the hash: nearly every key would move. With a ring, or with a fixed large number of small partitions that are assigned to machines, only the new machine's part moves. For each part: copy it in the background, let the copy follow new changes, check that both agree, switch the routing over in one step, and delete the old data later. Limit the copying speed, because the full shards are the ones that have to send.",
      follow: ["Some app servers still have the old routing table. What must a shard do with a key it no longer owns?"],
    },
  ],
  compute: [
    {
      id: "db-c1",
      kind: "systems",
      q: "One shard gets 4,000 reads a second of 0.5 ms each and 500 writes a second of 1 ms each. Every machine repeats all writes, and reads are shared evenly. No machine should be busy more than 70% of the time. How many machines do you need, the leader included?",
      answer: dbCopiesNeeded({ reads: 4000, writes: 500, shards: 1, readTime: 0.0005, writeTime: 0.001, target: 0.7 }),
      unit: "machines",
      tolerance: 0,
      working: "Writes keep every machine busy for 500 × 1 ms = 50% of the time. That leaves 20% for reads. All reads together need 4,000 × 0.5 ms = 200%, so 200 ÷ 20 = 10 machines.",
    },
    {
      id: "db-c2",
      kind: "systems",
      q: "Each shard is slow on 1% of its queries, independently of the others. A question has to ask all 50 shards and wait for the last answer. What share of these questions is slow, in percent?",
      answer: (1 - 0.99 ** 50) * 100,
      unit: "%",
      tolerance: 0.02,
      working: "All 50 are fast with a chance of 0.99⁵⁰ ≈ 60.5%. So 39.5% of the questions are slow.",
    },
  ],
};
