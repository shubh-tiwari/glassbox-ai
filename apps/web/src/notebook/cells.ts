/**
 * Turns the files of an exercise into the cells of a notebook, so that no exercise has to be written twice:
 * README.md gives the text, starter.py the code, solution.py the answers, and the optional notebook.py adds
 * charts and experiments.
 */

export interface TextCell {
  readonly id: string;
  readonly kind: "text";
  readonly text: string;
}

export interface CodeCell {
  readonly id: string;
  readonly kind: "code";
  /** given: complete code. todo: to be written. try: a chart or an experiment. own: added by the reader. */
  readonly role: "given" | "todo" | "try" | "own";
  readonly code: string;
  /** What the cell defines. The checks of a cell are the tests that use one of these names. */
  readonly names: readonly string[];
  /** What to call it: "kv_cache_bytes", or "TinyAttention.step" if only that method is to be written. */
  readonly title?: string;
  readonly answer?: string;
}

export type Cell = TextCell | CodeCell;

export interface NotebookSource {
  readonly readme: string;
  readonly starter: string;
  readonly solution: string;
  /** notebook.py, or an empty string. */
  readonly extras: string;
}

interface Block {
  readonly code: string;
  readonly names: readonly string[];
}

/** How deep in brackets, and in which triple-quoted string, a line of Python ends. */
function scan(line: string, depth: number, quote: string | null): { depth: number; quote: string | null } {
  let i = 0;
  while (i < line.length) {
    if (quote) {
      const end = line.indexOf(quote, i);
      if (end < 0) return { depth, quote };
      i = end + quote.length;
      quote = null;
      continue;
    }
    const c = line[i]!;
    if (c === "#") break;
    if (c === '"' || c === "'") {
      if (line.startsWith(c.repeat(3), i)) {
        quote = c.repeat(3);
        i += 3;
        continue;
      }
      for (i++; i < line.length && line[i] !== c; i++) if (line[i] === "\\") i++;
    } else if ("([{".includes(c)) depth++;
    else if (")]}".includes(c)) depth--;
    i++;
  }
  return { depth, quote };
}

/** The top-level statements of a Python file. Comments and decorators stay with the statement below them. */
export function splitBlocks(source: string): Block[] {
  const blocks: string[][] = [];
  let depth = 0;
  let quote: string | null = null;
  let open = false; // the current block still waits for its statement
  for (const line of source.replace(/\r/g, "").split("\n")) {
    const top = depth === 0 && quote === null && /^\S/.test(line);
    const prefix = /^(#|@)/.test(line);
    if (top && !open && !/^(else|elif|except|finally)\b/.test(line)) blocks.push([]);
    if (top) open = prefix;
    (blocks.at(-1) ?? (blocks.push([]), blocks[0]!)).push(line);
    ({ depth, quote } = scan(line, depth, quote));
  }
  return blocks
    .map((lines) => lines.join("\n").trimEnd())
    .filter((code) => code !== "")
    .map((code) => ({ code, names: [...code.matchAll(/^(?:(?:async )?def|class) (\w+)|^(\w+)(?:\s*:[^=\n]+)?\s*=(?!=)/gm)].map((m) => (m[1] ?? m[2])!) }));
}

const isDocstring = (code: string) => /^[rR]?("""|''')/.test(code);
const isDefinition = (code: string) => /^(?:async def|def|class) /m.test(code);
/** Some imports carry a note for the linter, with one for the reader in brackets. */
const forReaders = (code: string) => code.replace(/#\s*noqa(?::\s*\w+)?(?:\s*\(([^)]*)\))?.*$/gm, (_, note: string | undefined) => (note ? `# ${note}` : "")).replace(/[ \t]+$/gm, "");

/** Blank lines between statements as in the file: none between imports or constants, two around definitions. */
const join = (blocks: readonly Block[]) =>
  blocks.reduce((text, block, i) => {
    if (i === 0) return block.code;
    const wide = isDefinition(block.code) || isDefinition(blocks[i - 1]!.code);
    const imports = /^(import|from) /.test(block.code) && /^(import|from) /.test(blocks[i - 1]!.code);
    return `${text}${wide ? "\n\n\n" : imports ? "\n" : "\n\n"}${block.code}`;
  }, "");

/** The answer to each cell to write. Helpers that only the answer has go with the first one that uses them. */
function answersOf(solution: string, starter: readonly Block[], todos: readonly Block[]): Map<Block, string> {
  const known = new Set(starter.flatMap((b) => b.names));
  const blocks = splitBlocks(solution).filter((b) => !isDocstring(b.code));
  const helpers = blocks.filter((b) => b.names.length > 0 && b.names.every((n) => !known.has(n)));
  const used = new Set<Block>();
  const answers = new Map<Block, string>();
  for (const todo of todos) {
    const own = blocks.filter((b) => b.names.some((n) => todo.names.includes(n)));
    const parts = [...own];
    for (let i = 0; i < parts.length; i++) {
      for (const helper of helpers) {
        if (!used.has(helper) && helper.names.some((n) => new RegExp(`\\b${n}\\b`).test(parts[i]!.code))) {
          used.add(helper);
          parts.push(helper);
        }
      }
    }
    const imports = blocks.filter((b) => /^(import|from) /.test(b.code) && !starter.some((s) => forReaders(s.code).split("#")[0]!.trim() === b.code.split("#")[0]!.trim()));
    const needed = imports.filter((b) => (b.code.match(/\w+$/) ?? []).some((n) => parts.some((p) => new RegExp(`\\b${n}\\b`).test(p.code))));
    if (own.length > 0) answers.set(todo, forReaders(join([...needed, ...blocks.filter((b) => parts.includes(b))])));
  }
  return answers;
}

/** For a class, the methods that are still to be written say more than its name. */
function titleOf({ code, names }: Block): string {
  const name = names[0]!;
  if (!/^class /m.test(code)) return name;
  const methods = code.split(/^(?= {4}(?:async )?def )/m).slice(1).filter((m) => /\bTODO\b|\bNotImplementedError\b/.test(m)).map((m) => /def (\w+)/.exec(m)![1]!);
  return methods.length === 1 ? `${name}.${methods[0]}` : name;
}

interface Section {
  readonly title: string;
  readonly text: string;
}

/** The README in parts, without how to run it: the notebook does that itself. */
function sectionsOf(readme: string): Section[] {
  return readme
    .split(/^(?=## )/m)
    .map((part) => ({ title: /^## (.*)/.exec(part)?.[1] ?? "", text: part.trim().replace(/ in `starter\.py`/g, " in the cells below") }))
    .filter((s) => s.title !== "Run" && s.text !== "");
}

interface Extra extends CodeCell {
  readonly after: string;
  readonly text: string;
}

/** notebook.py: cells that start with "# %% after: name". The comment right below is their text. */
function extrasOf(source: string): Extra[] {
  return source
    .split(/^(?=# %% )/m)
    .filter((part) => part.startsWith("# %% "))
    .map((part, i) => {
      const [head = "", ...rest] = part.split("\n");
      const at = rest.findIndex((line) => !line.startsWith("#"));
      const text = rest.slice(0, at).map((line) => line.replace(/^# ?/, ""));
      return { id: `try-${i + 1}`, kind: "code", role: "try", names: [], after: head.replace(/^# %% after: */, "").trim(), text: text.join("\n"), code: rest.slice(at).join("\n").trim() };
    });
}

export function buildCells({ readme, starter, solution, extras }: NotebookSource): Cell[] {
  const blocks = splitBlocks(starter).filter((b, i) => !(i === 0 && isDocstring(b.code)));
  const isTodo = (b: Block) => /\bTODO\b|\bNotImplementedError\b/.test(b.code) && b.names.length > 0;
  const answers = answersOf(solution, blocks, blocks.filter(isTodo));

  // Neighbouring blocks that are complete make one cell; everything to be written gets its own.
  const groups: { todo: boolean; blocks: Block[] }[] = [];
  for (const block of blocks) {
    const last = groups.at(-1);
    if (!isTodo(block) && last && !last.todo) last.blocks.push(block);
    else groups.push({ todo: isTodo(block), blocks: [block] });
  }

  const sections = sectionsOf(readme);
  const closing = sections.filter((s) => s.title === "Go further");
  const body = sections.filter((s) => s.title !== "Go further");
  // Each section goes above the first cell it names that no earlier section has claimed. One that names none is about
  // what was just written, so it goes below that.
  const place = new Map<number, Section[]>();
  let at = 0;
  let after = 0;
  for (const section of body) {
    const names = (name: string) => new RegExp(`[\`.]${name}\\b`).test(section.text);
    const named = (g: (typeof groups)[number]) => g.todo && g.blocks.some((b) => b.names.some(names));
    const inside = (g: (typeof groups)[number]) => g.todo && g.blocks.some((b) => [...b.code.matchAll(/^ +def (\w+)/gm)].some((m) => names(m[1]!)));
    const matches = groups.some((g, i) => i >= at && named(g)) ? named : inside;
    const found = groups.findIndex((g, i) => i >= at && matches(g));
    at = found >= 0 ? found : after;
    after = found >= 0 ? groups.findLastIndex(matches) + 1 : at;
    // Complete code right above belongs to what follows it, except for the imports at the very top.
    const spot = at > 1 && !groups[at - 1]!.todo ? at - 1 : at;
    place.set(spot, [...(place.get(spot) ?? []), section]);
  }

  const cells: Cell[] = [];
  const text = (id: string, content: string) => cells.push({ id, kind: "text", text: content });
  const more = extrasOf(extras);
  const addExtras = (name: string) => {
    for (const { after, text: words, ...cell } of more.filter((e) => e.after === name)) {
      if (words) text(`${cell.id}-text`, words);
      cells.push(cell);
    }
  };
  const [intro] = body;
  const addSections = (i: number) => {
    for (const section of place.get(i) ?? []) if (section !== intro) text(`text-${sections.indexOf(section)}`, section.text);
  };
  groups.forEach((group, i) => {
    // The introduction comes before everything, even the imports.
    addSections(i);
    if (i === 0 && intro) text("text-0", intro.text);
    const names = group.blocks.flatMap((b) => b.names);
    const answer = group.todo ? answers.get(group.blocks[0]!) : undefined;
    cells.push({
      id: group.todo ? names[0]! : `given-${i}`,
      kind: "code",
      role: group.todo ? "todo" : "given",
      code: forReaders(join(group.blocks)),
      names,
      ...(group.todo ? { title: titleOf(group.blocks[0]!) } : {}),
      ...(answer === undefined ? {} : { answer }),
    });
    for (const name of names) addExtras(name);
  });
  addSections(groups.length);
  addExtras("end");
  for (const section of closing) text("text-further", section.text);
  return cells;
}
