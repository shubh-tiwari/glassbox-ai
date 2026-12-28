import { describe, expect, it } from "vitest";
import raw from "../../../practice/35-prefix-caching/expected.json";
import { blockKeys, partTokens, PREFIX, PREFIX_TOKEN_BYTES, prefixTraffic, prefixTree, simulatePrefix, storedInRun, type PrefixDesign, type PromptPart } from "../src/index.js";

const GOOD: PrefixDesign = { reuse: true, date: "end", block: 64, memory: 8, gpus: 1, route: "turn" };
const run = (patch: Partial<PrefixDesign> = {}, perSecond = 2, seed = 1) => simulatePrefix({ ...GOOD, ...patch }, { kind: "mix", perSecond, seed });
const part = (id: string, tokens: number): PromptPart => ({ id, kind: "chat", tokens });

describe("practice/35-prefix-caching/expected.json matches inference-core", () => {
  it("one token of the 8B model", () => expect(PREFIX_TOKEN_BYTES).toBe(raw.tokenBytes));
  it.each(raw.matches)("$block tokens per block", ({ block, a, b, blocks }) => {
    const [x, y] = [a, b].map((list) => blockKeys(list.map(([id, n]) => part(String(id), Number(n))), block));
    let n = 0;
    while (n < x!.length && n < y!.length && x![n] === y![n]) n++;
    expect(n).toBe(blocks);
  });
});

describe("block keys", () => {
  it("counts only full blocks, however the text is cut into parts", () => {
    expect(blockKeys([part("a", 130)], 64)).toHaveLength(2);
    expect(blockKeys([part("a", 63)], 64)).toHaveLength(0);
  });
  it("one difference changes every key from there on", () => {
    const [x, y] = ["m", "n"].map((id) => blockKeys([part("a", 100), part(id, 4), part("b", 200)], 32));
    expect(x!.map((k, i) => k === y![i])).toEqual([true, true, true, false, false, false, false, false, false]);
  });
});

describe("traffic", () => {
  it("is the same for every place of the date, and chats grow only at the end", () => {
    const [end, top] = (["end", "top"] as const).map((date) => prefixTraffic("chats", 2, date, 1));
    expect(top!.map((r) => [r.at, r.thread])).toEqual(end!.map((r) => [r.at, r.thread]));
    const chat = end!.filter((r) => r.thread === end!.find((q) => q.turn === 3)!.thread);
    chat.slice(1).forEach((r, i) => {
      const before = [...chat[i]!.parts, chat[i]!.answer].map((p) => p.id);
      expect(r.parts.slice(0, before.length).map((p) => p.id)).toEqual(before);
    });
  });
});

describe("the store", () => {
  it.each([[{ memory: 2 }, 2], [{ memory: 4, gpus: 2, route: "sameUnlessBusy" as const }, 4], [{ block: 16, memory: 1 }, 2]] as [Partial<PrefixDesign>, number][])("%j never holds a block without the one before it, nor more than fits", (patch, perSecond) => {
    const d = { ...GOOD, ...patch };
    const { blocks, peakBlocks } = run(patch, perSecond);
    for (const b of blocks) if (b.parent !== null) for (const s of b.stored) expect(blocks[b.parent]!.stored.some((p) => p.from <= s.from && p.until >= s.until)).toBe(true);
    expect(peakBlocks).toBeLessThanOrEqual((d.gpus * d.memory * 1024 ** 3) / (PREFIX_TOKEN_BYTES * d.block));
  });
  it("always reads at least one token, and reuses only whole blocks", () => {
    for (const s of run().served) {
      expect(s.reused).toBeLessThan(s.prompt);
      expect(s.reused % 64 === 0 || s.reused === s.prompt - 1).toBe(true);
    }
  });
  it("the tree holds every block once, and a run shows what is stored", () => {
    const { blocks } = run({ memory: 2 });
    const tree = prefixTree(blocks, 1);
    expect(tree.runs.flatMap((r) => r.blocks).sort((a, b) => a - b)).toEqual(blocks.map((b) => b.id));
    for (const at of [5, 20, 39]) expect(tree.runs.reduce((sum, r) => sum + storedInRun(r, at), 0)).toBe(blocks.filter((b) => b.stored.some((s) => s.from <= at && s.until > at)).length);
  });
  it("is repeatable", () => expect(run()).toEqual(run()));
});

describe("what the lesson says", () => {
  const share = (patch: Partial<PrefixDesign>, perSecond?: number) => Number((run(patch, perSecond).reusedShare * 100).toFixed(1));
  it("reuse shortens the wait", () => {
    expect(run({ reuse: false }).typicalWait).toBeCloseTo(4.16, 2);
    expect(run().typicalWait).toBeCloseTo(0.065, 3);
  });
  it("the date", () => expect((["top", "day", "end"] as const).map((date) => share({ date }))).toEqual([0, 81.9, 81.8]));
  it("block size", () => {
    expect([2048, 256, 16].map((block) => share({ block }))).toEqual([67.6, 79.7, 82.1]);
    expect([256, 16].map((block) => run({ block }).blocks.length)).toEqual([345, 5460]);
  });
  it("memory", () => {
    expect([2, 4, 8].map((memory) => share({ memory }))).toEqual([53.9, 62.6, 81.8]);
    // With little memory, the shared instructions are still there in the end.
    const { blocks } = run({ memory: 2 });
    expect(blocks.filter((b) => (b.depth + 1) * 64 <= PREFIX.instructions && b.stored.at(-1)!.until === Infinity)).toHaveLength(39);
  });
  it("routing", () => {
    const [turn, best, unless] = (["turn", "same", "sameUnlessBusy"] as const).map((route) => run({ gpus: 2, block: 256, route }, 6));
    expect(best!.load).toEqual([240, 0]);
    expect([turn!, best!, unless!].map((r) => [Number((r.reusedShare * 100).toFixed(1)), Number(r.slowWait.toFixed(2))])).toMatchInlineSnapshot(`
      [
        [
          60.1,
          1.55,
        ],
        [
          61.1,
          17.36,
        ],
        [
          72.2,
          0.72,
        ],
      ]
    `);
  });
});

describe("the challenge", () => {
  const passes = (patch: Partial<PrefixDesign>, seed = 1) => {
    const d = { ...GOOD, gpus: 2, route: "sameUnlessBusy" as const, ...patch };
    const r = run(d, 4, seed);
    return r.reusedShare >= 0.78 && r.slowWait <= 0.7 && d.memory * d.gpus <= 16 && d.gpus >= 2;
  };
  it("can be solved, also with other requests", () => {
    for (const seed of [1, 2, 3]) expect(passes({}, seed)).toBe(true);
    expect(passes({ date: "day" })).toBe(true);
  });
  it.each([{ date: "top" }, { block: 256 }, { memory: 4 }, { route: "turn" }, { route: "same" }, { gpus: 4, memory: 4 }, { gpus: 1, memory: 16 }, { reuse: false }] as Partial<PrefixDesign>[])("fails with %j", (patch) => expect(passes(patch)).toBe(false));
  it("the price counts reused tokens at a tenth", () => {
    const r = run();
    const [total, reused] = [r.requests.reduce((s, q) => s + partTokens(q.parts), 0), r.served.reduce((s, x) => s + x.reused, 0)];
    expect(r.price).toBeCloseTo((total - 0.9 * reused) / total, 12);
  });
});
