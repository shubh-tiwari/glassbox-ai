/** One notebook: its cells, what the reader wrote, and the Python it runs in. */
import * as React from "react";
import { buildCells, type Cell, type CodeCell, type NotebookSource } from "./cells";
import type { CheckResult, FromWorker, PythonError, ToWorker } from "./messages";

export type Output = { readonly kind: "text"; readonly text: string } | { readonly kind: "figure"; readonly svg: string } | { readonly kind: "value"; readonly text: string };

export interface Run {
  readonly state: "waiting" | "running" | "checking" | "done" | "error" | "stopped";
  /** The code as it was when the cell ran. */
  readonly code: string;
  readonly output: readonly Output[];
  readonly error: PythonError | null;
  readonly ms: number | null;
  readonly checks: readonly CheckResult[] | null;
  readonly problem: string;
  /** Python was restarted since: the output is still shown, but its variables are gone. */
  readonly forgotten: boolean;
  /** Cells the reader has not written yet, for which the reference answer stood in. */
  readonly borrowed: readonly string[];
}

export interface NotebookState {
  readonly cells: readonly Cell[];
  /** What the reader changed, by cell. */
  readonly edits: Readonly<Record<string, string>>;
  readonly runs: Readonly<Record<string, Run>>;
  readonly python: "off" | "loading" | "ready" | "busy" | "failed";
  readonly note: string;
}

export interface NotebookFiles extends NotebookSource {
  readonly folder: string;
  readonly testFile: string;
  readonly tests: string;
  /** expected.json, or an empty string. */
  readonly expected: string;
}

interface Saved {
  readonly edits: Record<string, string>;
  readonly own: readonly { id: string; after: string }[];
}

const EMPTY: Omit<Run, "code"> = { state: "waiting", output: [], error: null, ms: null, checks: null, problem: "", forgotten: false, borrowed: [] };

class Stopped extends Error {}

export class Session {
  readonly files: NotebookFiles;
  state: NotebookState;
  private readonly listeners = new Set<() => void>();
  private readonly key: string;
  private worker: Worker | null = null;
  private interrupt: Uint8Array | null = null;
  private starting: Promise<void> | null = null;
  private queue: Promise<void> = Promise.resolve();
  /** Goes up with every Stop, so that whatever was still waiting is dropped. */
  private turn = 0;
  private reply: { message: (m: FromWorker) => void; fail: (e: Error) => void } | null = null;
  /** The code each cell last ran with in this Python. */
  private ran = new Map<string, string>();

  constructor(files: NotebookFiles) {
    this.files = files;
    this.key = `glassbox-notebook-v1:${files.folder}`;
    const { edits, own } = this.load();
    let cells: readonly Cell[] = buildCells(files);
    for (const { id, after } of own) cells = insertAfter(cells, after, ownCell(id));
    this.state = { cells, edits, runs: {}, python: "off", note: "" };
  }

  subscribe = (listener: () => void) => {
    this.listeners.add(listener);
    return () => void this.listeners.delete(listener);
  };

  private set(patch: Partial<NotebookState>) {
    this.state = { ...this.state, ...patch };
    this.listeners.forEach((listener) => listener());
  }

  private setRun(id: string, patch: Partial<Run>) {
    const run = this.state.runs[id] ?? { ...EMPTY, code: "" };
    this.set({ runs: { ...this.state.runs, [id]: { ...run, ...patch } } });
  }

  // ── what the reader wrote ──

  private load(): Saved {
    try {
      const saved = JSON.parse(window.localStorage.getItem(this.key) ?? "{}") as Partial<Saved>;
      return { edits: saved.edits ?? {}, own: saved.own ?? [] };
    } catch {
      return { edits: {}, own: [] };
    }
  }

  private save() {
    const { cells, edits } = this.state;
    const own = cells.flatMap((c, i) => (c.kind === "code" && c.role === "own" ? [{ id: c.id, after: cells[i - 1]?.id ?? "" }] : []));
    try {
      if (own.length === 0 && Object.keys(edits).length === 0) window.localStorage.removeItem(this.key);
      else window.localStorage.setItem(this.key, JSON.stringify({ edits, own } satisfies Saved));
    } catch {
      // Storage can be unavailable (private mode); the work then lasts for this visit only.
    }
  }

  code(cell: CodeCell): string {
    return this.state.edits[cell.id] ?? cell.code;
  }

  edit(cell: CodeCell, code: string) {
    const edits = { ...this.state.edits, [cell.id]: code };
    if (code === cell.code) delete edits[cell.id];
    this.set({ edits });
    this.save();
  }

  add(after: string): string {
    const id = `own-${Date.now().toString(36)}`;
    this.set({ cells: insertAfter(this.state.cells, after, ownCell(id)) });
    this.save();
    return id;
  }

  remove(cell: CodeCell) {
    const { [cell.id]: _code, ...edits } = this.state.edits;
    const { [cell.id]: _run, ...runs } = this.state.runs;
    this.set({ cells: this.state.cells.filter((c) => c.id !== cell.id), edits, runs });
    this.save();
  }

  /** Back to the exercise as it was, with a fresh Python. */
  reset() {
    this.restart();
    this.set({ cells: this.state.cells.filter((c) => c.kind === "text" || c.role !== "own"), edits: {} });
    this.save();
  }

  // ── Python ──

  private get codeCells(): readonly CodeCell[] {
    return this.state.cells.filter((c): c is CodeCell => c.kind === "code");
  }

  titles(ids: readonly string[]): string[] {
    return this.codeCells.filter((c) => ids.includes(c.id)).map((c) => c.title ?? c.id);
  }

  number(cell: CodeCell): number {
    return this.codeCells.findIndex((c) => c.id === cell.id) + 1;
  }

  /**
   * Runs a cell. Cells of the exercise above it that have not run, or have changed since, run first.
   * Its tests may also need what is defined further down, so a check runs those cells too.
   */
  run(cell: CodeCell, thenCheck = false): Promise<void> {
    const { above, below } = this.stale(cell);
    return this.enqueue([...above, cell], thenCheck ? { cell, below } : null);
  }

  runAll(): Promise<void> {
    return this.enqueue(this.codeCells, null);
  }

  private stale(cell: CodeCell): { above: CodeCell[]; below: CodeCell[] } {
    const cells = this.codeCells;
    const at = cells.findIndex((c) => c.id === cell.id);
    const old = (c: CodeCell) => {
      if (c.role === "given" || c.role === "todo") return this.ran.get(c.id) !== this.code(c);
      // A chart may go on with what an earlier chart has set up, unless that was made with answers the reader has replaced.
      const missing = this.missing(c);
      return c.role === "try" && cell.role === "try" && (this.ran.get(c.id) !== this.code(c) || this.state.runs[c.id]?.borrowed.some((id) => !missing.some((m) => m.id === id)) === true);
    };
    return { above: cells.slice(0, at).filter(old), below: cells.slice(at + 1).filter(old) };
  }

  private enqueue(cells: readonly CodeCell[], check: { cell: CodeCell; below: readonly CodeCell[] } | null): Promise<void> {
    const turn = this.turn;
    const all = [...cells, ...(check?.below ?? [])];
    for (const cell of all) this.setRun(cell.id, { ...EMPTY, code: this.code(cell) });
    this.queue = this.queue.then(async () => {
      try {
        for (const cell of cells) {
          if (turn !== this.turn) throw new Stopped();
          await this.start();
          // What waits for unwritten code does not hold up the cells below it.
          const fine = cell.role === "try" ? await this.drawNow(cell) : await this.runNow(cell);
          if (!fine && this.state.runs[cell.id]?.error?.type !== "NotImplementedError") throw new Stopped();
        }
        // A mistake further down is shown there, but does not keep this cell from being checked.
        for (const cell of check?.below ?? []) {
          if (turn !== this.turn) throw new Stopped();
          await this.runNow(cell);
        }
        if (check && turn === this.turn) await this.checkNow(check.cell);
      } catch (error) {
        for (const cell of all) if (["waiting", "running", "checking"].includes(this.state.runs[cell.id]?.state ?? "")) this.setRun(cell.id, { state: "stopped" });
        if (!(error instanceof Stopped)) this.set({ python: "failed", note: "Python could not be loaded. Check your connection, then run a cell again." });
      }
      if (this.state.python === "busy") this.set({ python: "ready", note: "" });
    });
    return this.queue;
  }

  /** Someone is about to write: have Python there by the time they run it. */
  warm() {
    if (this.state.python === "off") void this.start().catch(() => this.set({ python: "off", note: "" }));
  }

  private start(): Promise<void> {
    this.starting ??= (async () => {
      this.set({ python: "loading", note: "Starting Python" });
      this.worker = new Worker(new URL("./python.worker.ts", import.meta.url), { type: "module" });
      this.worker.onmessage = (event: MessageEvent<FromWorker>) => this.reply?.message(event.data);
      this.worker.onerror = () => this.reply?.fail(new Error("The worker could not start."));
      // Shared memory lets Stop interrupt Python and keep its variables. Without it, Stop has to restart Python.
      this.interrupt = typeof SharedArrayBuffer !== "undefined" && window.crossOriginIsolated ? new Uint8Array(new SharedArrayBuffer(1)) : null;
      const { testFile, tests, expected } = this.files;
      const files = { [testFile]: tests, ...(expected ? { "expected.json": expected } : {}) };
      await this.ask({ type: "start", files, interrupt: this.interrupt }, "ready", () => {});
      this.set({ python: "ready", note: "" });
    })().catch((error: unknown) => {
      this.endWorker();
      throw error;
    });
    return this.starting;
  }

  /** Sends a message and waits for its answer; other messages on the way go to `also`. */
  private ask<T extends FromWorker["type"]>(message: ToWorker, until: T, also: (m: FromWorker) => void): Promise<Extract<FromWorker, { type: T }>> {
    return new Promise((resolve, reject) => {
      this.reply = {
        fail: reject,
        message: (m) => {
          if (m.type === "loading") this.set({ python: "loading", note: `Loading ${m.what}` });
          else if (m.type === "started") this.set({ python: "busy", note: "" });
          if (m.type === "broken") reject(new Error(m.message));
          else if (m.type === until) resolve(m as Extract<FromWorker, { type: T }>);
          else also(m);
        },
      };
      // A late Stop must not end the next cell.
      if (this.interrupt) this.interrupt[0] = 0;
      this.worker!.postMessage(message);
    });
  }

  private async runNow(cell: CodeCell): Promise<boolean> {
    const code = this.code(cell);
    this.setRun(cell.id, { ...EMPTY, state: "running", code });
    const add = (output: Output) => {
      const before = this.state.runs[cell.id]!.output;
      const last = before.at(-1);
      const joined = output.kind === "text" && last?.kind === "text" ? [...before.slice(0, -1), { kind: "text" as const, text: last.text + output.text }] : [...before, output];
      this.setRun(cell.id, { output: joined });
    };
    const { value, error, ms } = await this.ask({ type: "run", code, label: `cell ${this.number(cell)}` }, "ran", (m) => {
      if (m.type === "text") add({ kind: "text", text: m.text });
      if (m.type === "figure") add({ kind: "figure", svg: m.svg });
    });
    if (value !== null) add({ kind: "value", text: value });
    const stopped = error?.type === "Stopped";
    if (error) this.ran.delete(cell.id);
    else this.ran.set(cell.id, code);
    this.setRun(cell.id, { state: stopped ? "stopped" : error ? "error" : "done", error: stopped ? null : error, ms });
    return !error;
  }

  /** What a cell builds on and the reader has not written yet. */
  private missing(cell: CodeCell): readonly CodeCell[] {
    return this.codeCells.slice(0, this.number(cell) - 1).filter((c) => c.answer && isUnwritten(this.code(c)));
  }

  /**
   * Runs a chart. The reference answers stand in for whatever is not written yet, so that there is always something
   * to see. Right after it the reader's own code is back, so checks and other cells never get to see an answer.
   */
  private async drawNow(cell: CodeCell): Promise<boolean> {
    const missing = this.missing(cell);
    const label = (c: CodeCell) => `cell ${this.number(c)}`;
    for (const c of missing) {
      this.ran.delete(c.id);
      await this.ask({ type: "run", code: c.answer!, label: label(c) }, "ran", () => {});
    }
    const fine = await this.runNow(cell);
    this.setRun(cell.id, { borrowed: missing.map((c) => c.id) });
    for (const c of missing) {
      const { error } = await this.ask({ type: "run", code: this.code(c), label: label(c) }, "ran", () => {});
      if (!error) this.ran.set(c.id, this.code(c));
    }
    return fine;
  }

  private async checkNow(cell: CodeCell) {
    this.setRun(cell.id, { state: "checking" });
    let { results, stopped, problem } = await this.ask({ type: "check", names: cell.names }, "checked", () => {});
    if (results.length === 0 && !stopped && !problem) {
      // A helper without a test of its own is checked by the tests of the code that uses it.
      const users = this.codeCells.filter((c) => c.role === "todo" && c.id !== cell.id && cell.names.some((n) => new RegExp(`\\b${n}\\b`).test(c.answer ?? "")));
      if (users.length > 0) ({ results, stopped, problem } = await this.ask({ type: "check", names: users.flatMap((c) => c.names) }, "checked", () => {}));
    }
    this.setRun(cell.id, { state: stopped ? "stopped" : "done", checks: stopped ? null : results, problem });
  }

  /** Ends what is running. Variables stay if the browser allows an interrupt; otherwise Python starts anew. */
  stop() {
    this.turn++;
    const { python } = this.state;
    if (python === "busy" && this.interrupt) {
      this.interrupt[0] = 2;
      const turn = this.turn;
      // Some calculations inside NumPy do not listen.
      window.setTimeout(() => {
        if (this.turn === turn && this.state.python === "busy") this.restart("Python did not stop, so it was restarted. Its variables are gone.");
      }, 2500);
    } else if (python === "busy" || python === "loading") {
      this.restart(python === "busy" ? "Stopped. Python was restarted, so its variables are gone." : "");
    }
  }

  private endWorker() {
    this.worker?.terminate();
    this.worker = null;
    this.starting = null;
    this.ran.clear();
  }

  /** Forgets all variables and outputs. */
  restart(note?: string) {
    this.turn++;
    this.endWorker();
    this.reply?.fail(new Stopped());
    this.reply = null;
    // After Stop, what was printed so far stays readable. After Restart, everything is cleared.
    const runs = note === undefined ? {} : Object.fromEntries(Object.entries(this.state.runs).map(([id, run]) => [id, { ...run, forgotten: true }]));
    this.set({ python: "off", note: note ?? "", runs });
  }
}

/** Still the exercise's placeholder, or part of it. */
export const isUnwritten = (code: string) => /\bNotImplementedError\b/.test(code);

const ownCell = (id: string): CodeCell => ({ id, kind: "code", role: "own", code: "", names: [] });

function insertAfter(cells: readonly Cell[], after: string, cell: Cell): readonly Cell[] {
  const at = cells.findIndex((c) => c.id === after);
  return at < 0 ? [...cells, cell] : [...cells.slice(0, at + 1), cell, ...cells.slice(at + 1)];
}

/** The open notebook is kept while its reader looks at other tabs. Opening another one ends its Python. */
let open: Session | null = null;

export function sessionFor(files: NotebookFiles): Session {
  if (open?.files.folder !== files.folder) {
    open?.restart();
    open = new Session(files);
  }
  return open;
}

export const useNotebook = (session: Session): NotebookState => React.useSyncExternalStore(session.subscribe, () => session.state);
