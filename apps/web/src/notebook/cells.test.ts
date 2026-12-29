import { describe, expect, it } from "vitest";
import { buildCells, splitBlocks, type CodeCell } from "./cells";

const FILES = import.meta.glob<string>("../../../../practice/*/*.{py,md}", { query: "?raw", import: "default", eager: true });
const file = (folder: string, name: string) => FILES[`../../../../practice/${folder}/${name}`] ?? "";
const folders = [...new Set(Object.keys(FILES).map((path) => path.split("/").at(-2)!))].sort();
const cellsOf = (folder: string) => buildCells({ readme: file(folder, "README.md"), starter: file(folder, "starter.py"), solution: file(folder, "solution.py"), extras: file(folder, "notebook.py") });
const codeOf = (folder: string) => cellsOf(folder).filter((c): c is CodeCell => c.kind === "code");
const bare = (code: string) => code.replace(/#.*$/gm, "").replace(/\s+/g, "");

describe("splitting Python into statements", () => {
  it("keeps brackets, strings, decorators and comments together", () => {
    const blocks = splitBlocks('import a\n\nX = {\n"b": 1,\n}\n\n# about f\n@wrap\ndef f(x):\n    """Text\nat the left edge: def g():\n"""\n    return "(" \n\nY: int = 2\n');
    expect(blocks.map((b) => b.names)).toEqual([[], ["X"], ["f"], ["Y"]]);
    expect(blocks[2]!.code).toMatch(/^# about f\n@wrap\ndef f/);
  });
});

describe("every exercise as a notebook", () => {
  it("finds all of them", () => expect(folders.length).toBeGreaterThanOrEqual(49));

  it.each(folders)("%s loses no code, and every cell to write has an answer", (folder) => {
    const cells = codeOf(folder);
    const starter = splitBlocks(file(folder, "starter.py")).slice(1);
    expect(bare(cells.filter((c) => c.role !== "try").map((c) => c.code).join("\n"))).toBe(bare(starter.map((b) => b.code).join("\n")));
    const todo = cells.filter((c) => c.role === "todo");
    expect(todo.length).toBeGreaterThan(0);
    for (const cell of todo) expect(cell.answer, cell.id).toBeTruthy();
    const ids = cellsOf(folder).map((c) => c.id);
    expect(new Set(ids).size).toBe(ids.length);
  });
});

describe("charts", () => {
  const charted = folders.filter((folder) => file(folder, "notebook.py") !== "");

  it.each(charted)("%s shows all of its charts and never overwrites a name of the exercise", (folder) => {
    const cells = codeOf(folder);
    const charts = cells.filter((c) => c.role === "try");
    expect(charts.length).toBe(file(folder, "notebook.py").match(/^# %% /gm)!.length);
    const taken = new Set(cells.filter((c) => c.role !== "try").flatMap((c) => c.names));
    for (const { code } of charts) {
      const targets = [...code.matchAll(/^ *(?:for )?([\w, ()*]+?)(?: = | in )|^def (\w+)/gm)].flatMap((m) => (m[1] ?? m[2])!.match(/\w+/g)!);
      expect(targets.filter((name) => taken.has(name))).toEqual([]);
    }
  });
});

describe("the text of a notebook", () => {
  const outline = (folder: string) => cellsOf(folder).filter((c) => !c.id.startsWith("try-")).map((c) => (c.kind === "text" ? c.text.split("\n")[0]!.replace(/^## /, "") : c.role === "todo" ? c.names[0]! : "")).filter(Boolean);

  it("keeps all parts in order and none without code, in every exercise", () => {
    for (const folder of folders) {
      const parts = outline(folder).filter((line) => line.startsWith("Part "));
      expect(parts, folder).toEqual([...file(folder, "README.md").matchAll(/^## (Part .*)/gm)].map((m) => m[1]));
    }
  });

  it("puts a part that names no function below what it is about", () => {
    const lines = outline("21-backpropagation");
    expect(lines.slice(lines.indexOf("Part 3: check it"))).toEqual(["Part 3: check it", "nudge", "Part 4: a shortcut", "Part 5: train", "train", "Go further"]);
  });

  it("does not take one name for the beginning of another", () => {
    const lines = outline("33-tokenizer");
    expect(lines.slice(lines.indexOf("Part 3: use it"), -1)).toEqual(["Part 3: use it", "encode", "decode", "Part 4: a chat", "encode_chat"]);
  });
});

describe("the KV cache notebook", () => {
  it("puts each part above the code it is about", () => {
    const order = cellsOf("01-kv-cache").map((c) => (c.kind === "text" ? c.text.split("\n")[0]! : `${c.role} ${c.names.at(-1) ?? ""}`.trim()));
    expect(order.filter((o) => !o.startsWith("try"))).toEqual(expect.arrayContaining(["# 01 · KV cache", "given QUANTIZED", "## Part 1: how big is it?", "todo bytes_per_vector", "todo kv_cache_bytes", "## Part 2: make generation use it", "given softmax", "todo TinyAttention", "## Go further"]));
    expect(order.indexOf("## Part 2: make generation use it")).toBeLessThan(order.indexOf("given softmax"));
    expect(order.some((o) => o.startsWith("## Run"))).toBe(false);
  });
});
