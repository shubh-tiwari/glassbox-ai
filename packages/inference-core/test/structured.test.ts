import { describe, expect, it } from "vitest";
import { allowedTokens, choiceAt, END_TOKEN, forcedText, judgeAnswer, machineFor, maskedChances, modelFor, ORDERS, schemaProgress, seededRandom, STRUCTURED_TOKENS, structuredTokens, tallyAnswers, writeAnswer, type OrderId, type StructuredDesign } from "../src/index.js";

const OPEN: StructuredDesign = { allow: "anything", orNull: false, working: "none", temperature: 1, longest: 60, skip: false };
const SCHEMA: StructuredDesign = { ...OPEN, allow: "schema" };
const HONEST: StructuredDesign = { ...SCHEMA, orNull: true };
const CALM: StructuredDesign = { ...HONEST, working: "first", temperature: 0.4 };
const GOOD: StructuredDesign = { ...CALM, skip: true, longest: 40 };
const IDS = Object.keys(ORDERS) as OrderId[];
const ANA = '{"name": "Ana", "size": "L", "count": 2, "express": false}';
const fit = (allow: "json" | "schema", text: string, design = SCHEMA) => {
  const m = machineFor(allow, design);
  return m.done(m.walk(m.start, text));
};

describe("the state machine", () => {
  it("accepts exactly the schema", () => {
    expect(fit("schema", ANA)).toBe(true);
    for (const bad of [ANA.replace("2", '"2"'), ANA.replace("2", "02"), ANA.replace('"L"', '"XL"'), ANA.replace('"L"', "null"), ANA.replace(", ", ","), ANA.replace("}", ",}"), `${ANA} `, ANA.slice(0, -1), ANA.replace("Ana", "")]) expect(fit("schema", bad), bad).toBe(false);
    expect(fit("schema", ANA.replace('"L"', "null"), HONEST)).toBe(true);
  });
  it("agrees with JSON.parse on flat and nested objects", () => {
    const good = ["{}", '{"a": -1.50}', '{"a":{"b":[1]}}'.replace("[1]", "null"), '{ "a\\n" : "" ,\n"b":true}'];
    const bad = ["", "{", "{a: 1}", '{"a": 01}', '{"a": 1,}', '{"a" 1}', "{'a': 1}", '{"a": 1} x', '{"a": .5}', '{"a": tru}'];
    for (const s of good) expect([fit("json", s), typeof JSON.parse(s)], s).toEqual([true, "object"]);
    for (const s of bad) {
      expect(fit("json", s), s).toBe(false);
      expect(() => JSON.parse(s) as unknown, s).toThrow();
    }
  });
  it("allows a token only if there is a way on after all of its symbols", () => {
    const m = machineFor("schema", SCHEMA);
    const names = (text: string) => [...allowedTokens(m, m.walk(m.start, text))].flatMap((ok, i) => (ok ? [STRUCTURED_TOKENS[i]] : []));
    expect(names('{"name": "Ana", "size": "').sort()).toEqual(["L", "M", "S"]);
    expect(names('{"name": "Ana", "size": "L').sort()).toEqual(['"', '", "', '",'].sort());
    expect(names(ANA)).toEqual([""]);
    expect(allowedTokens(m, m.start)[END_TOKEN]).toBe(0);
  });
  it("knows which text has only one way on", () => {
    const m = machineFor("schema", SCHEMA);
    expect(forcedText(m, m.start)).toBe('{"name": "');
    expect(forcedText(m, m.walk(m.start, '{"name": "Ana", "size": "L"'))).toBe(', "count": ');
    const n = machineFor("schema", HONEST);
    expect(forcedText(n, n.walk(n.start, '{"name": "Ana"'))).toBe(', "size": ');
  });
  it("follows the parts of the schema, and finds where an answer leaves it", () => {
    expect(schemaProgress(ANA, SCHEMA).left).toBeNull();
    expect(schemaProgress('{"name": "Ana", "size": "large"', SCHEMA)).toEqual({ part: 3, left: 25 });
    expect(schemaProgress("Sure!", SCHEMA)).toEqual({ part: 0, left: 0 });
    expect(schemaProgress('{"name": "Ana", "size": "L", "count": 12', SCHEMA)).toEqual({ part: 5, left: null });
  });
});

describe("the model and the mask", () => {
  it("cuts text into tokens and back", () => expect(structuredTokens(ANA).map((t) => STRUCTURED_TOKENS[t]).join("")).toBe(ANA));
  it("gives chances that add up to 1, before and after the mask", () => {
    const p = modelFor("shirts", "none").next(structuredTokens('{"name": "Ana", "size": "'));
    expect(p.reduce((s, v) => s + v, 0)).toBeCloseTo(1, 9);
    expect(Math.min(...p)).toBeGreaterThan(0);
    const mask = Uint8Array.from(p, (_, i) => (i % 2 ? 1 : 0));
    const q = maskedChances(p, mask, 1);
    expect(q.reduce((s, v) => s + v, 0)).toBeCloseTo(1, 9);
    const kept = p.reduce((s, v, i) => s + (mask[i] ? v : 0), 0);
    q.forEach((v, i) => expect(v).toBeCloseTo(mask[i] ? p[i]! / kept : 0, 9));
  });
  it("shows the same choice that was made", () => {
    const written = writeAnswer("nosize", GOOD, seededRandom(3));
    written.tokens.forEach((t, i) => {
      const choice = choiceAt("nosize", GOOD, written, i);
      expect(choice === null).toBe(t.forced);
      if (choice) expect(choice.after[t.token]).toBeGreaterThan(0);
    });
  });
  it("judges answers", () => {
    const say = (s: string) => judgeAnswer("shirts", s, SCHEMA).verdict;
    expect([say(ANA), say(ANA.replace("2", "3")), say(ANA.replace("2", '"two"')), say(`Sure! ${ANA}`)]).toEqual(["right", "wrong", "shape", "broken"]);
  });
  it.each(IDS)("always fits the schema, also when it is hot: %s", (id) => {
    for (const skip of [false, true]) {
      const t = tallyAnswers(id, { ...SCHEMA, temperature: 1.4, longest: 80, skip }, 60);
      // What is left are answers that ran out of tokens.
      expect(t.shape).toBe(0);
      expect(t.broken).toBeLessThan(12);
    }
  });
});

describe("what the lesson says", () => {
  const share = (id: OrderId, d: StructuredDesign) => {
    const t = tallyAnswers(id, d);
    return { fits: Math.round((t.right + t.wrong) / 2), right: Math.round(t.right / 2), calls: Math.round(t.calls), tokens: Math.round(t.tokens), broken: t.broken };
  };
  it("step 1", () => {
    expect(share("shirts", OPEN)).toMatchObject({ fits: 26, right: 21 });
    expect(share("shirts", { ...OPEN, temperature: 0 }).fits).toBe(100);
    expect(share("boxes", { ...OPEN, temperature: 0 }).fits).toBe(0);
  });
  it("step 2", () => {
    expect(share("shirts", { ...OPEN, allow: "json" })).toMatchObject({ fits: 45, broken: 0 });
    expect(share("shirts", SCHEMA)).toMatchObject({ fits: 100, right: 85 });
  });
  it("step 3", () => {
    expect(share("nosize", SCHEMA)).toMatchObject({ fits: 100, right: 0 });
    expect(share("nosize", HONEST).right).toBe(52);
  });
  it("step 4", () => {
    const [none, last, first] = (["none", "last", "first"] as const).map((working) => share("boxes", { ...HONEST, working }));
    expect([none!.right, last!.right, first!.right, first!.tokens - none!.tokens]).toEqual([27, 27, 83, 10]);
  });
  it("step 5", () => {
    expect(share("boxes", CALM).calls).toBe(28);
    expect(share("boxes", { ...CALM, skip: true }).calls).toBe(15);
    expect(share("boxes", { ...CALM, skip: true, longest: 20 }).fits).toBe(0);
  });
});

describe("the challenge", () => {
  const passes = (d: StructuredDesign, seed = 5) => {
    const all = IDS.map((id) => tallyAnswers(id, d, 200, seed));
    return all.every((t) => t.right + t.wrong === 200 && t.right >= 190) && all.reduce((s, t) => s + t.calls, 0) / 3 <= 15 && d.longest <= 40;
  };
  it.each([5, 6, 7])("can be passed, seed %i", (seed) => expect(passes(GOOD, seed)).toBe(true));
  it.each([{ allow: "json" }, { allow: "anything" }, { orNull: false }, { working: "none" }, { working: "last" }, { temperature: 1 }, { skip: false }, { longest: 60 }, { longest: 20 }] as Partial<StructuredDesign>[])("fails with %o", (patch) => expect(passes({ ...GOOD, ...patch })).toBe(false));
});
