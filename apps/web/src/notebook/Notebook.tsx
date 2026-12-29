import * as React from "react";
import { Markdown } from "../components/Markdown";
import type { CodeCell } from "./cells";
import { Editor } from "./Editor";
import { download, toIpynb } from "./ipynb";
import type { CheckResult } from "./messages";
import { isUnwritten, sessionFor, useNotebook, type NotebookFiles, type Run, type Session } from "./session";
import "./notebook.css";

/** Charts are drawn in stand-in colours (see runtime.py); these are the page's own ones. */
const COLOURS: readonly (readonly [string, string])[] = [
  ["#010203", "--anatomy-text"],
  ["#010204", "--anatomy-strong"],
  ["#010205", "--anatomy-mid"],
  ["#010206", "--anatomy-faint"],
  ["#010207", "--data-1"],
  ["#010208", "--data-2"],
  ["#010209", "--anatomy-green"],
  ["#01020a", "--anatomy-hi"],
  ["#01020b", "--anatomy-red"],
];

/** The theme the page is in, so that charts can follow it. */
function useTheme(at: React.RefObject<HTMLElement | null>): string {
  const [theme, setTheme] = React.useState("");
  React.useLayoutEffect(() => {
    const shell = at.current?.closest("[data-theme]");
    if (!shell) return;
    const read = () => setTheme(shell.getAttribute("data-theme") ?? "");
    read();
    const watch = new MutationObserver(read);
    watch.observe(shell, { attributes: true, attributeFilter: ["data-theme"] });
    return () => watch.disconnect();
  }, [at]);
  return theme;
}

/** As a picture rather than part of the page, so nothing inside a chart can act on the page. */
function Figure({ svg }: { svg: string }) {
  const ref = React.useRef<HTMLImageElement>(null);
  const theme = useTheme(ref);
  React.useLayoutEffect(() => {
    const image = ref.current!;
    const style = getComputedStyle(image);
    const painted = COLOURS.reduce((text, [from, to]) => text.replaceAll(from, style.getPropertyValue(to).trim() || from), svg);
    const url = URL.createObjectURL(new Blob([painted], { type: "image/svg+xml" }));
    image.src = url;
    return () => URL.revokeObjectURL(url);
  }, [svg, theme]);
  return <img ref={ref} className="nb-figure" alt="Chart drawn by this cell" />;
}

const MARK = { passed: "✓", failed: "✕", waiting: "…", skipped: "–" } as const;

/** One line per test; its cases are only listed if some went wrong. */
function Checks({ unwritten, results, problem }: { unwritten: boolean; results: readonly CheckResult[]; problem: string }) {
  if (problem) return <pre className="nb-error">{problem}</pre>;
  if (results.length === 0) return <p className="nb-note">No test looks at this cell alone.</p>;
  const tests = [...new Set(results.map((r) => r.name))].map((name) => ({ name, all: results.filter((r) => r.name === name) }));
  const passed = results.filter((r) => r.state === "passed").length;
  const skipped = results.filter((r) => r.state === "skipped").length;
  const good = passed > 0 && passed + skipped === results.length;
  const failed = results.some((r) => r.state === "failed");
  // Some tests also use other cells. Those that wait for one say nothing about this cell.
  const others = [...new Set(results.filter((r) => r.state === "waiting" && r.detail).map((r) => r.detail))];
  const soFar = !unwritten && !failed && others.length > 0;
  return (
    <div className="nb-checks">
      <p className="nb-verdict" data-good={good || (soFar && passed > 0) ? "" : undefined}>
        {good ? (skipped ? "All checks that can run here passed" : "All checks passed") : skipped === results.length ? "These checks only run on your computer" : unwritten && !failed ? "Not written yet" : soFar ? (passed > 0 ? "Right so far" : "Nothing to check yet") : `${passed} of ${results.length} checks passed`}
      </p>
      {soFar ? <p className="nb-note">{passed > 0 ? `${passed} of ${results.length} checks passed. The others wait for` : "Its checks wait for"} {others.join(", ")}.</p> : null}
      <ul>
        {tests.map(({ name, all }) => {
          const bad = all.filter((r) => r.state !== "passed");
          const state = bad.find((r) => r.state === "failed")?.state ?? bad[0]?.state ?? "passed";
          // The same reason for every case needs saying only once.
          const reasons = [...new Map(bad.map((r) => [r.state === "waiting" ? r.detail : `${r.case}${r.detail}`, r])).values()].slice(0, 3);
          return (
            <li key={name} data-state={state}>
              <span aria-hidden="true">{MARK[state]}</span>
              <div>
                {name}
                {all.length > 1 ? <small> {all.length - bad.length} of {all.length}</small> : null}
                {reasons.map((r) => (
                  <React.Fragment key={r.case + r.detail}>
                    {r.state === "waiting" ? (
                      <small className="nb-why">needs {r.detail || "a part that is not written yet"}</small>
                    ) : r.state === "skipped" ? (
                      <small className="nb-why">{r.detail}</small>
                    ) : (
                      <pre>
                        {r.case ? `${r.case}\n` : ""}
                        {r.detail}
                        {r.where ? `\n${r.where}` : ""}
                      </pre>
                    )}
                  </React.Fragment>
                ))}
              </div>
            </li>
          );
        })}
      </ul>
    </div>
  );
}

/** How a cell stands. Its border shows this in colour, and its heading in words. */
type Tone = "new" | "busy" | "ran" | "wrong";

function standing(run: Run | undefined, code: string, unwritten: boolean): { tone: Tone; label: string } {
  if (!run) return { tone: "new", label: "not run" };
  if (run.state === "waiting") return { tone: "busy", label: "waiting" };
  if (run.state === "running") return { tone: "busy", label: "running" };
  if (run.state === "checking") return { tone: "busy", label: "checking" };
  if (run.code !== code) return { tone: "new", label: "changed, not run" };
  if (run.forgotten) return { tone: "new", label: "Python restarted" };
  if (run.state === "stopped") return { tone: "new", label: "stopped" };
  if (run.error) return run.error.type === "NotImplementedError" ? { tone: "new", label: "needs your code" } : { tone: "wrong", label: "error" };
  if (run.problem || run.checks?.some((c) => c.state === "failed")) return { tone: "wrong", label: "check failed" };
  // It runs, but only defines something that still says "not implemented".
  if (unwritten) return { tone: "new", label: "needs your code" };
  if (run.checks?.some((c) => c.state === "waiting")) return { tone: "ran", label: run.checks.some((c) => c.state === "passed") ? "right so far" : "ran" };
  if (run.checks?.some((c) => c.state === "passed")) return { tone: "ran", label: "checked" };
  if (run.borrowed.length > 0) return { tone: "ran", label: "drawn with the answers" };
  const ms = run.ms ?? 0;
  return { tone: "ran", label: ms < 1 ? "ran" : `ran in ${ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`}` };
}

const ROLE = { given: "ready to use", todo: "your turn", try: "chart", own: "your cell" } as const;

function Code({ session, cell, run, onAdvance }: { session: Session; cell: CodeCell; run: Run | undefined; onAdvance: (from: CodeCell) => void }) {
  const [answer, setAnswer] = React.useState(false);
  const code = session.code(cell);
  const busy = run?.state === "waiting" || run?.state === "running" || run?.state === "checking";
  const changed = code !== cell.code;
  const { tone, label } = standing(run, code, cell.role === "todo" && isUnwritten(code));
  const number = session.number(cell);
  const start = (check: boolean) => void session.run(cell, check);
  return (
    <section className="nb-cell" id={`nb-${cell.id}`} data-role={cell.role} data-state={run?.state} data-tone={tone} aria-label={`Cell ${number}`}>
      <div className="nb-code">
      <header>
        <span className="nb-number">{number}</span>
        <span className="nb-role">{cell.role === "todo" ? `${ROLE.todo}: ${cell.title}` : ROLE[cell.role]}</span>
        <span className="nb-tone">{label}</span>
        <span className="nb-actions">
          {changed && cell.role !== "own" ? (
            <button type="button" onClick={() => session.edit(cell, cell.code)}>
              Undo changes
            </button>
          ) : null}
          {cell.role === "own" ? (
            <button type="button" onClick={() => session.remove(cell)}>
              Delete
            </button>
          ) : null}
          {cell.answer ? (
            <button type="button" aria-expanded={answer} onClick={() => setAnswer(!answer)}>
              {answer ? "Hide answer" : "Answer"}
            </button>
          ) : null}
          <button type="button" disabled={busy} onClick={() => start(false)} title="Shift + Enter">
            Run
          </button>
          {cell.role === "todo" ? (
            <button type="button" className="nb-main" disabled={busy} onClick={() => start(true)} title="Runs the cell, then its tests">
              Check
            </button>
          ) : null}
        </span>
      </header>
      <Editor
        code={code}
        label={`Code of cell ${session.number(cell)}`}
        onChange={(text) => session.edit(cell, text)}
        onFocus={() => session.warm()}
        onRun={(advance) => {
          start(false);
          if (advance) onAdvance(cell);
        }}
      />
      {answer && cell.answer ? (
        <div className="nb-answer">
          <p>One way to write it</p>
          <Editor code={cell.answer} label="Reference answer" readOnly />
        </div>
      ) : null}
      </div>
      <div className="nb-output" aria-label={`Output of cell ${number}`} aria-live="polite">
        <p className="nb-out">Output</p>
        {run ? (
          <>
          {busy ? <p className="nb-note">{run.state === "waiting" ? "Waiting" : run.state === "checking" ? "Checking" : "Running"}…</p> : null}
          {run.output.map((o, i) => (o.kind === "figure" ? <Figure key={i} svg={o.svg} /> : <pre key={i} data-kind={o.kind}>{o.text}</pre>))}
          {run.error?.type === "NotImplementedError" && cell.role !== "todo" ? (
            <p className="nb-note">This cell uses {run.error.message ? <code>{run.error.message}</code> : "a part"}, which you have not written yet.</p>
          ) : run.error ? (
            <pre className="nb-error">{run.error.text}</pre>
          ) : null}
          {run.borrowed.length > 0 ? <p className="nb-note">Drawn with the reference answer for {session.titles(run.borrowed).join(", ")}. Write your own, then run this cell again to see yours.</p> : null}
          {run.state === "stopped" ? <p className="nb-note">Stopped.</p> : null}
          {run.checks ? <Checks unwritten={cell.role === "todo" && isUnwritten(code)} results={run.checks} problem={run.problem} /> : null}
          {run.state === "done" && run.output.length === 0 && !run.checks ? (
            <p className="nb-note">{cell.role === "todo" && isUnwritten(code) ? "This part is yours to write. Fill in the TODOs above, then press Check." : "Ran without output."}</p>
          ) : null}
          {!busy && run.code !== code ? <p className="nb-note">From before your last change.</p> : null}
          </>
        ) : (
          <p className="nb-note">Nothing yet. Run the cell to see its output here.</p>
        )}
      </div>
    </section>
  );
}

const isDone = (run: Run | undefined, code: string) => run?.checks != null && run.code === code && run.checks.some((c) => c.state === "passed") && run.checks.every((c) => c.state === "passed" || c.state === "skipped");

export default function Notebook({ files }: { files: NotebookFiles }) {
  const [session] = React.useState(() => sessionFor(files));
  const { cells, runs, python, note, edits } = useNotebook(session);
  const root = React.useRef<HTMLDivElement>(null);
  const todos = cells.filter((c): c is CodeCell => c.kind === "code" && c.role === "todo");
  const done = todos.filter((c) => isDone(runs[c.id], session.code(c)));
  const working = python === "busy" || python === "loading";

  const focus = (id: string) => {
    const cell = root.current?.querySelector(`#nb-${CSS.escape(id)}`);
    cell?.scrollIntoView({ block: "nearest" });
    cell?.querySelector<HTMLElement>(".cm-content")?.focus({ preventScroll: true });
  };
  const advance = (from: CodeCell) => {
    const code = cells.filter((c) => c.kind === "code");
    const next = code[code.findIndex((c) => c.id === from.id) + 1];
    if (next) focus(next.id);
  };
  const add = (after: string) => {
    const id = session.add(after);
    window.requestAnimationFrame(() => focus(id));
  };
  const reset = () => {
    const touched = Object.keys(edits).length > 0 || cells.some((c) => c.kind === "code" && c.role === "own");
    if (!touched || window.confirm("Remove everything you wrote in this notebook?")) session.reset();
  };

  return (
    <div className="nb" ref={root}>
      <div className="nb-cells">
        {cells.map((cell) =>
          cell.kind === "text" ? (
            <Markdown key={cell.id} text={cell.text} />
          ) : (
            <div key={cell.id} className="nb-slot">
              <Code session={session} cell={cell} run={runs[cell.id]} onAdvance={advance} />
              <button type="button" className="nb-add" onClick={() => add(cell.id)}>
                + Cell
              </button>
            </div>
          ),
        )}
      </div>

      <aside className="nb-side" aria-label="Notebook">
        <p className="nb-status" data-state={python} role="status">
          <i aria-hidden="true" />
          {note || { off: "Python starts with your first run", loading: "Loading Python", ready: "Python is ready", busy: "Running", failed: "" }[python]}
          {python === "loading" ? "…" : ""}
        </p>
        <div className="nb-buttons">
          {working ? (
            <button type="button" className="nb-main" onClick={() => session.stop()}>
              Stop
            </button>
          ) : (
            <button type="button" className="nb-main" onClick={() => void session.runAll()}>
              Run all
            </button>
          )}
          <button type="button" onClick={() => session.restart()} title="Forget all variables and outputs. Your code stays.">
            Restart
          </button>
          <button type="button" onClick={reset} title="Back to the exercise as it was">
            Reset
          </button>
          <button type="button" onClick={() => download(`${files.folder}.ipynb`, toIpynb(cells, (c) => session.code(c), files))} title="For Jupyter, VS Code or Colab">
            Download .ipynb
          </button>
        </div>
        <h2>
          To write <small>{done.length} of {todos.length}</small>
        </h2>
        <ol>
          {todos.map((cell) => (
            <li key={cell.id} data-done={done.includes(cell) ? "" : undefined}>
              <button type="button" onClick={() => focus(cell.id)}>
                <span aria-hidden="true">{done.includes(cell) ? "✓" : "○"}</span> {cell.title}
              </button>
            </li>
          ))}
        </ol>
        <ul className="nb-key" aria-label="Border colours">
          <li data-tone="new">not run yet, or changed</li>
          <li data-tone="ran">has run</li>
          <li data-tone="wrong">went wrong</li>
        </ul>
        <p className="nb-hint">
          Shift + Enter runs a cell and goes on. Python runs in your browser. It is about 12 MB, and charts take 10 MB more, fetched once. Your code is saved here, on this computer.
        </p>
      </aside>
    </div>
  );
}
