import { describe, expect, it } from "vitest";
import raw from "../../../practice/33-tokenizer/expected.json";
import { bytesText, encodeText, learnTokenizer, splitText, textBytes, tokenBytes, TOKENIZER_TESTS, TOKENIZER_TEXTS, trainTokenizer, type SplitRule, type TextId, type TokenizerDesign } from "../src/index.js";

const ALL: TextId[] = ["english", "german", "hindi", "code"];
const OPEN: TokenizerDesign = { texts: ["english"], rule: "letters", digits: false, merges: 100 };
const FULL: TokenizerDesign = { ...OPEN, texts: ALL, merges: 300 };
const cost = (design: TokenizerDesign) => {
  const merges = learnTokenizer(design);
  return { merges, ...(Object.fromEntries(ALL.map((id) => [id, encodeText(TOKENIZER_TESTS[id], merges, design).length])) as Record<TextId, number>) };
};
const read = (ids: readonly number[], merges: ReturnType<typeof learnTokenizer>) => bytesText(ids.flatMap((id) => tokenBytes(id, merges)));
const cut = (text: string, design: TokenizerDesign) => {
  const merges = learnTokenizer(design);
  return encodeText(text, merges, design).map((id) => read([id], merges));
};

describe("practice/33-tokenizer/expected.json matches inference-core", () => {
  const merges = trainTokenizer(splitText(raw.text, "letters", false), raw.merges.length);
  it("learns the same merges", () => expect(merges.map((m) => [m.left, m.right])).toEqual(raw.merges));
  it.each(raw.encoded)("$text", ({ text, tokens }) => expect(encodeText(text, merges, { rule: "letters", digits: false })).toEqual(tokens));
});

describe("splitting and encoding", () => {
  it("writes UTF-8", () => {
    expect(["a", "ä", "प", "🙂", "\ud83d"].map(textBytes)).toEqual([[97], [195, 164], [224, 164, 170], [240, 159, 153, 130], [239, 191, 189]]);
    expect(bytesText([224, 164])).toBeNull();
  });
  const rules: SplitRule[] = ["none", "letters", "scripts"];
  it.each(rules)("with rule %s, the pieces and the tokens add up to the text", (rule) => {
    for (const digits of [false, true]) {
      const design = { ...FULL, rule, digits };
      const merges = learnTokenizer(design);
      for (const text of [...Object.values(TOKENIZER_TESTS), "", "🙂  x_1\n\n"]) {
        expect(splitText(text, rule, digits).join("")).toBe(text);
        expect(read(encodeText(text, merges, design), merges)).toBe(text);
      }
    }
  });
  it("keeps the pair counts right while it merges", () => {
    // The count of every merge must be what a fresh count over the text would give.
    const pieces = splitText(TOKENIZER_TEXTS.hindi, "scripts", false);
    const merges = trainTokenizer(pieces, 60);
    for (const at of [0, 1, 17, 59]) {
      let count = 0;
      for (const piece of pieces) {
        const ids = encodeText(piece, merges, { rule: "none", digits: false }, at);
        for (let i = 0; i + 1 < ids.length; i++) if (ids[i] === merges[at]!.left && ids[i + 1] === merges[at]!.right) count++;
      }
      expect(merges[at]!.count).toBe(count);
      expect(merges[at]!.top[0]).toMatchObject({ left: merges[at]!.left, right: merges[at]!.right });
    }
  });
});

describe("what the lesson says", () => {
  it("joins h and e first, and shrinks new text", () => {
    const { merges, english } = cost(OPEN);
    expect(read([merges[0]!.id], merges)).toBe("he");
    expect(merges[0]!.count).toBe(45);
    expect([textBytes(TOKENIZER_TESTS.english).length, english]).toEqual([156, 64]);
  });
  it("copes with Python it has never seen", () => expect([textBytes(TOKENIZER_TESTS.code).length, cost(OPEN).code]).toEqual([128, 106]));
  it("makes Hindi pay when it has only read English", () => {
    expect(cost(OPEN)).toMatchObject({ english: 64, hindi: 330 });
    expect(cost(FULL)).toMatchObject({ english: 63, hindi: 99 });
  });
  it("saves Hindi words by keeping their vowel signs", () => {
    expect(splitText("पानी", "letters", false).length).toBeGreaterThan(1);
    expect(splitText("पानी", "scripts", false)).toEqual(["पानी"]);
    expect(cost({ ...FULL, rule: "scripts" }).hindi).toBe(80);
  });
  it("learns phrases if words are not cut", () => {
    const { merges } = cost({ ...FULL, rule: "none" });
    const last = merges.at(-1)!;
    expect(merges.slice(-20).some((m) => /\S \S/.test(read([m.id], merges) ?? ""))).toBe(true);
    expect(last.count).toBe(2);
  });
  it("cuts years in different ways, unless digits stay alone", () => {
    expect(cut(" 2024", FULL)).toEqual([" 2024"]);
    expect(cut(" 2026", FULL)).toEqual([" 202", "6"]);
    expect(cut(" 2026", { ...FULL, digits: true })).toEqual([" ", "2", "0", "2", "6"]);
  });
});

describe("the challenge", () => {
  const passes = (design: TokenizerDesign) => {
    const { merges, english, german, hindi, code } = cost(design);
    const ways = new Set(Array.from({ length: 100 }, (_, i) => encodeText(` ${2000 + i}`, merges, design).map((id) => tokenBytes(id, merges).length).join()));
    return Math.max(german, hindi) / english <= 1.3 && english <= 66 && code <= 45 && ways.size === 1 && 256 + merges.length <= 560;
  };
  it("passes with all texts, all scripts and digits alone", () => expect(passes({ texts: ALL, rule: "scripts", digits: true, merges: 300 })).toBe(true));
  it("fails when any of the choices is undone", () => {
    const good: TokenizerDesign = { texts: ALL, rule: "scripts", digits: true, merges: 300 };
    for (const patch of [{ rule: "letters" }, { digits: false }, { merges: 200 }, { merges: 400 }, ...ALL.map((id) => ({ texts: ALL.filter((t) => t !== id) }))] as Partial<TokenizerDesign>[]) expect(passes({ ...good, ...patch }), JSON.stringify(patch)).toBe(false);
  });
});
