import { describe, expect, it } from "vitest";
import raw from "../../../practice/31-tool-selection/expected.json";
import { chanceOfRight, chooseTool, indexTools, rightTool, runTools, searchTools, TOOL_CHOICE, TOOL_REQUESTS, toolCatalogue, toolChances, toolRunTurns, type ToolDesign } from "../src/index.js";

const OPENING: ToolDesign = { connected: 200, wording: "vague", merged: false, loading: "all", k: 5 };
const run = (d: Partial<ToolDesign> = {}, steps = 8) => runTools({ ...OPENING, ...d }, steps);
const CLEAR = { wording: "clear" } as const;
const ADD10 = { wording: "clear", loading: "append", k: 10 } as const;

describe("practice/31-tool-selection/expected.json matches inference-core", () => {
  it.each(raw.choices)("$name", (c) => toolChances(c.scores, c.temperature, c.no_tool).forEach((p, i) => expect(p).toBeCloseTo(c.chances[i]!, 9)));
  it.each(raw.runs)("cost: $name", (c) => {
    const cost = (place: "front" | "end") => toolRunTurns(c.steps, c.sizes, place, c.base, c.per_step).reduce((sum, t) => sum + t.cost, 0);
    expect(cost("front")).toBeCloseTo(c.front, 6);
    expect(cost("end")).toBeCloseTo(c.end, 6);
  });
});

describe("the catalogue", () => {
  it.each([["vague", false], ["vague", true], ["clear", false], ["clear", true]] as const)("%s, joined %s: names are unique and every request's tool is there", (wording, merged) => {
    for (const connected of [48, 200]) {
      const tools = toolCatalogue({ connected, wording, merged });
      expect(new Set(tools.map((t) => t.name)).size).toBe(tools.length);
      expect(new Set(tools.flatMap((t) => t.covers)).size).toBe(connected);
      const index = indexTools(tools);
      for (const r of TOOL_REQUESTS) expect(rightTool(index, r)).not.toBe(-1);
    }
  });
  it("joins only the tools that are connected", () => {
    expect(toolCatalogue({ connected: 48, wording: "clear", merged: true })).toHaveLength(47);
    expect(toolCatalogue({ connected: 200, wording: "clear", merged: true })).toHaveLength(198);
  });
  it("sends valid JSON whose size is counted", () => {
    for (const t of toolCatalogue({ connected: 200, wording: "clear", merged: true })) {
      expect(JSON.parse(t.definition).name).toBe(t.name);
      expect(t.tokens).toBe(Math.ceil(t.definition.length / TOOL_CHOICE.charsPerToken));
    }
  });
});

describe("choosing", () => {
  const index = indexTools(toolCatalogue({ connected: 200, wording: "clear", merged: false }));
  it("shares the whole chance between the loaded tools and no tool", () => {
    for (const loading of ["all", "append"] as const) {
      const c = chooseTool(index, TOOL_REQUESTS[0]!.text, { loading, k: 5 });
      expect(c.chances.reduce((a, b) => a + b, c.noTool)).toBeCloseTo(1, 9);
      expect(c.loaded).toHaveLength(loading === "all" ? 200 : 5);
    }
  });
  it("agrees with the run about the first step", () => {
    const { each } = run(ADD10);
    TOOL_REQUESTS.forEach((r, i) => expect(chanceOfRight(chooseTool(index, r.text, ADD10), rightTool(index, r))).toBeCloseTo(each[i]!, 9));
  });
  it("a request that shares no word loads nothing and uses no tool", () => {
    expect(searchTools(index, "zzz", 5)).toEqual([]);
    expect(chooseTool(index, "zzz", { loading: "append", k: 5 }).noTool).toBe(1);
  });
});

describe("what the lesson says", () => {
  const right = (d: Partial<ToolDesign>, steps = 8) => (run(d, steps).right * 100).toFixed(1);
  it("more tools: 96.5% to 71.5%", () => {
    expect([right({ connected: 48 }), right({})]).toEqual(["96.5", "71.5"]);
    expect([run({ connected: 48 }).definitions, run().definitions]).toEqual([1987, 8291]);
    const index = indexTools(toolCatalogue(OPENING));
    const c = chooseTool(index, TOOL_REQUESTS[0]!.text, OPENING);
    const chance = (name: string) => c.chances[index.tools.findIndex((t) => t.name === name)];
    expect(chance("create_event")).toBeCloseTo(chance("create_call")!, 9);
  });
  it("words: the guide goes 33%, 77%, 93%, and all requests 71% to 87%", () => {
    const guide = (d: Partial<ToolDesign>) => Math.round(run(d).each[13]! * 100);
    expect([guide({}), guide(CLEAR), guide({ ...CLEAR, merged: true })]).toEqual([33, 77, 93]);
    expect(right(CLEAR)).toBe("87.4");
  });
  it("loading: 28% on vague text, then 83%, 91% and 88%", () => {
    expect(right({ loading: "append" })).toBe("27.6");
    expect([5, 10, 20].map((k) => right({ ...ADD10, k }))).toEqual(["83.2", "90.7", "88.2"]);
  });
  it("cost: swapping is dearer than sending everything, adding is cheapest", () => {
    expect([run({ ...CLEAR, k: 10 }), run({ ...ADD10, loading: "swap" }), run(ADD10)].map((r) => Math.round(r.cost))).toEqual([24394, 26777, 10369]);
  });
  it("errors multiply", () => {
    expect([1, 4, 8].map((s) => Math.round(run(ADD10, s).whole * 100))).toEqual([91, 69, 46]);
    expect([1, 4, 8].map((s) => Math.round(run(ADD10, s).right * 100))).toEqual([91, 91, 91]);
  });
});

it("the challenge can be met, but not by the opening design, nor without any of the four steps", () => {
  const ok = (d: Partial<ToolDesign>) => {
    const r = run(d);
    return r.right >= 0.9 && r.cost <= 10_500 && r.abilities >= 180;
  };
  expect(ok({})).toBe(false);
  expect(ok(ADD10)).toBe(true);
  for (const d of [{ wording: "vague" }, { loading: "swap" }, { loading: "all" }, { k: 5 }, { k: 20 }, { connected: 48 }] as const) expect(ok({ ...ADD10, ...d })).toBe(false);
});
