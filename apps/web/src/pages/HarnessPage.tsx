import * as React from "react";
import { HARNESS, simulateHarness, type HarnessRun, type Approval, type HarnessDesign, type HarnessResult, type RunOutcome, type SpanKind } from "@glassbox/inference-core";
import { Segmented, Slider } from "../components/controls";
import { Lesson, type LessonStep } from "../components/Lesson";
import { useTooltip } from "../components/Tooltip";
import { Pile, PlayerBar, pileUnit, usePlayer } from "../components/motion";
import { VisualizerPage } from "../components/VisualizerPage";
import { EXERCISES } from "../practice-files";
import { systemStage } from "../study/systems";
import { go } from "../study/route";
import "./viz.css";

const STAGE = systemStage("agent-harness");
const TASKS = 400;
const BARE: HarnessDesign = { retries: 0, timeout: false, turnLimit: null, repeatCheck: false, compaction: false, checkpoints: false, sandbox: false, approval: "none" };
const FULL: HarnessDesign = { retries: 3, timeout: true, turnLimit: 50, repeatCheck: true, compaction: true, checkpoints: true, sandbox: true, approval: "risky" };
const LOAD = { tasksPerHour: 150, workers: 8, turns: 15, toolFailRate: 0.05, seed: 1 };
type Load = typeof LOAD;
const OUTCOME: Record<RunOutcome, { label: string; group: "done" | "harm" | "failed" }> = {
  done: { label: "finished", group: "done" },
  harm: { label: "did harm", group: "harm" },
  tool: { label: "ended by a tool error", group: "failed" },
  killed: { label: "stuck, then killed", group: "failed" },
  limit: { label: "hit the turn limit", group: "failed" },
  context: { label: "ran out of context", group: "failed" },
};
const SPAN: Record<SpanKind, string> = { model: "model thinking", tool: "tool running", retry: "retrying a tool", hang: "tool hanging", person: "waiting for a person", crash: "crashed, restarting", other: "setup or compaction" };
const pct = (x: number) => `${(x * 100).toFixed(x > 0.99 && x < 1 ? 1 : 0)}%`;
const time = (s: number) => (s < 90 ? `${s.toFixed(0)} s` : s < 5400 ? `${(s / 60).toFixed(0)} min` : `${(s / 3600).toFixed(1)} h`);
const money = (x: number) => (Number.isFinite(x) ? `$${x.toFixed(2)}` : "–");
const people = (r: HarnessResult) => (r.approvalsPerHour * HARNESS.approvalTime) / 3600;
const same = (a: object, b: object) => JSON.stringify(a) === JSON.stringify(b);

type TaskState = "coming" | "waiting" | "running" | "stuck" | "over";
interface Moment {
  /** The same run, counting only what has happened by now. */
  readonly result: HarnessResult;
  readonly states: readonly TaskState[];
  readonly waiting: number;
  /** What each occupied worker is doing. */
  readonly working: readonly ("busy" | "stuck" | "person")[];
}

/** The system at one moment of its run, in seconds from the first arrival. */
function momentOf(result: HarnessResult, clock: number, checkpoints: boolean): Moment {
  const outcomes: Record<RunOutcome, number> = { done: 0, harm: 0, tool: 0, killed: 0, limit: 0, context: 0 };
  const runs: HarnessRun[] = [];
  const waits: number[] = [];
  const working: Moment["working"][number][] = [];
  const states = result.runs.map((run, i): TaskState => {
    const start = result.arrivals[i]! + result.waits[i]!;
    if (clock < result.arrivals[i]!) return "coming";
    if (clock < start) return "waiting";
    waits.push(result.waits[i]!);
    if (clock >= start + run.seconds) {
      outcomes[run.outcome]++;
      runs.push(run);
      return "over";
    }
    const span = run.spans.find((s) => clock - start < s.end);
    const stuck = span?.kind === "hang";
    // The queue counts a task's worker time in one block; time with a person is left out when its state is saved.
    if (clock < start + run.workerSeconds) working.push(stuck ? "stuck" : span?.kind === "person" && !checkpoints ? "person" : "busy");
    return stuck ? "stuck" : "running";
  });
  return { result: { ...result, outcomes, runs, meanWait: waits.reduce((a, b) => a + b, 0) / Math.max(1, waits.length) }, states, waiting: states.filter((s) => s === "waiting").length, working };
}

export function HarnessPage({ tab }: { tab: string | null }) {
  const [design, setDesign] = React.useState<HarnessDesign>(BARE);
  const [load, setLoad] = React.useState<Load>(LOAD);
  const [picked, setPicked] = React.useState<number | null>(null);
  const player = usePlayer(15);
  // A changed setting shows its result at once; new tasks and examples are played.
  const change = (patch: Partial<HarnessDesign>) => {
    setDesign((d) => ({ ...d, ...patch }));
    player.finish();
  };
  const press = (patch: Partial<Load>) => {
    setLoad((l) => ({ ...l, ...patch }));
    if (patch.seed === undefined) player.finish();
    else player.show(0, 1);
  };
  const result = React.useMemo(() => simulateHarness(design, { ...load, tasks: TASKS }), [design, load]);
  const shown = picked ?? Math.max(0, result.runs.findIndex((r) => r.outcome !== "done"));
  const preset = (label: string, d: HarnessDesign, l: Partial<Load> = {}) => {
    const goal = { ...LOAD, ...l };
    return { label, run: () => (setDesign(d), setLoad(goal), setPicked(null), player.show(0, 1)), on: same(design, d) && same(load, goal) };
  };
  const asked = people(result);
  const end = React.useMemo(() => Math.max(...result.runs.map((r, i) => result.arrivals[i]! + result.waits[i]! + r.seconds)), [result]);
  const clock = player.t < 1 ? player.t * end : null;
  const now = clock === null ? null : momentOf(result, clock, design.checkpoints);
  const mostWaiting = React.useMemo(() => {
    const events = result.runs.flatMap((_, i) => (result.waits[i]! > 0 ? [{ t: result.arrivals[i]!, d: 1 }, { t: result.arrivals[i]! + result.waits[i]!, d: -1 }] : [])).sort((a, b) => a.t - b.t);
    let count = 0;
    return events.reduce((most, e) => Math.max(most, (count += e.d)), 0);
  }, [result]);
  const live = now?.result ?? result;
  const over = live.runs.length;

  const goals = [
    { text: "99% of tasks finish", now: pct(result.doneShare), ok: result.doneShare >= 0.99 },
    { text: "at most 2 of 400 do harm", now: `${result.outcomes.harm}`, ok: result.outcomes.harm <= 2 },
    { text: "average wait under a minute", now: time(result.meanWait), ok: result.meanWait < 60 },
    { text: "at most 5 people approving", now: asked.toFixed(1), ok: asked <= 5 },
    { text: "under $0.45 per finished task", now: money(result.dollarsPerDone), ok: result.dollarsPerDone < 0.45 },
  ];

  const T3 = { ...BARE, retries: 3, timeout: true };
  const steps: LessonStep[] = [
    {
      title: "A bare loop does not survive",
      body: (
        <>
          <p>
            An agent is a model in a loop: think, use a tool, look at the result, repeat. The <b>harness</b> is the software around that loop.
          </p>
          <p>
            Here there is almost none. Each tool call fails 5% of the time, which sounds fine. But a task makes about 15 calls, and one failure ends it. <b>Small failures add up over a long run.</b>
          </p>
        </>
      ),
      tries: [preset("Bare loop", BARE), preset("Shorter tasks", BARE, { turns: 5 }), preset("Longer tasks", BARE, { turns: 40 })],
      watch: "Finished: two thirds of short tasks, one third of the usual ones, and 6% of long ones. The model is the same each time.",
    },
    {
      title: "Retries need a timeout",
      body: (
        <>
          <p>
            Most tool errors go away if you try again, so retries help at once. But look at the queue. Some calls do not fail, they <b>hang</b>. Runs now live long enough to meet one, and each hung run holds its
            worker for an hour.
          </p>
          <p>A timeout turns a hang into an ordinary failure, which the retry then handles.</p>
        </>
      ),
      tries: [preset("Bare loop", BARE), preset("+ 3 retries", { ...BARE, retries: 3 }), preset("+ timeout", T3)],
      watch: "The average wait: 14 minutes, then over 2 hours, then a minute and a half. The traffic never changed.",
    },
    {
      title: "Stop runs that go in circles",
      body: (
        <>
          <p>
            Sometimes a model repeats the same step for ever. Without a limit, it goes on until its context is full. <b>Compaction</b> alone makes this worse: it keeps clearing the context, so nothing stops the
            loop at all.
          </p>
          <p>
            A <b>turn limit</b> bounds the damage. A <b>repeat check</b> does better: it notices three turns without progress and tells the model to try something else, so the task can still finish.
          </p>
        </>
      ),
      tries: [preset("Compaction only", { ...T3, compaction: true }), preset("+ turn limit", { ...T3, compaction: true, turnLimit: 50 }), preset("+ repeat check", { ...T3, compaction: true, turnLimit: 50, repeatCheck: true })],
      watch: "The cost per finished task falls from $1.15 to $0.73 to $0.44, and the runs that hit the limit disappear.",
    },
    {
      title: "Limit what it can break",
      body: (
        <>
          <p>
            Now and then the model tries something harmful, like deleting the wrong files. A <b>sandbox</b> contains most of it, but not an email that has already been sent.
          </p>
          <p>
            A <b>person</b> can catch the rest. But ask about every step and people stop reading. Here they catch 60% of the harm when asked every time, and 95% when asked only about risky actions.
          </p>
        </>
      ),
      tries: [preset("Neither", { ...FULL, sandbox: false, approval: "none" }), preset("Sandbox", { ...FULL, approval: "none" }), preset("+ ask every time", { ...FULL, approval: "all" }), preset("+ ask if risky", FULL)],
      watch: "Asking every time takes 78 people and still lets more harm through than asking 4 people about the risky actions.",
    },
    {
      title: "Save the state",
      body: (
        <>
          <p>
            With <b>checkpoints</b>, the run is saved after every turn. A crash then costs half a minute instead of the whole task.
          </p>
          <p>The bigger gain is less obvious. A saved run does not need its worker while a person decides. Another task uses it, and any worker can pick the run up later.</p>
        </>
      ),
      tries: [preset("Without checkpoints", { ...FULL, checkpoints: false }), preset("With checkpoints", FULL)],
      watch: "The average wait drops from 22 minutes to 18 seconds, with the same workers and the same approvals.",
    },
    {
      title: "Longer tasks, new limits",
      body: (
        <>
          <p>This design meets every goal for tasks of about 15 turns. Now the tasks grow to 40, with 20 workers. The turn limit that protected you is suddenly cutting off honest work.</p>
          <p>A harness is tuned to its tasks. When the tasks change, check every limit again.</p>
        </>
      ),
      tries: [preset("40 turns, limit 50", FULL, { turns: 40, workers: 20 }), preset("40 turns, limit 100", { ...FULL, turnLimit: 100 }, { turns: 40, workers: 20 })],
      watch: "Finished: 72% with the old limit, 99.8% with the new one. The cost and approval goals no longer fit, because the work is bigger.",
    },
  ];

  return (
    <VisualizerPage
      route="agent-harness"
      tab={tab}
      name="Agent harness"
      title="The model is one box. The harness is the rest."
      lede="400 tasks go through this system. Tools fail and hang, workers crash, the model loops, and sometimes it tries something harmful. Add safeguards until every goal is met."
      code={{
        title: "A small harness that works, in plain Python",
        body: (
          <>
            <code>run_agent</code> is the loop, with retries, timeouts, a repeat check, approvals and checkpoints. Swap in a real model and it runs. This is the reference answer to the exercise in the Practice
            tab, so try that first if you want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.agentHarness}
      questions={STAGE.questions}
      compute={STAGE.compute}
    >
      {(learning) => (
        <>
          <div className="lab" data-learning={learning ? "" : undefined}>
            <aside className="panel controls" aria-label="Load and safeguards">
              <Slider label="Tasks per hour" value={load.tasksPerHour} min={50} max={400} step={10} onChange={(tasksPerHour) => press({ tasksPerHour })} />
              <Slider label="Workers" value={load.workers} min={2} max={40} onChange={(workers) => press({ workers })} />
              <Slider label="Turns a task needs" value={load.turns} min={5} max={60} step={5} display={`about ${load.turns}`} onChange={(turns) => press({ turns })} />
              <Slider label="Tool calls that fail" value={load.toolFailRate * 100} min={0} max={20} display={`${(load.toolFailRate * 100).toFixed(0)}%`} onChange={(v) => press({ toolFailRate: v / 100 })} />
              <Segmented label="Retries" value={design.retries} options={[0, 1, 3].map((v) => ({ value: v, label: `${v}` }))} onChange={(retries) => change({ retries })} />
              <Segmented label="Turn limit" value={design.turnLimit ?? 0} options={[0, 25, 50, 100].map((v) => ({ value: v, label: v ? `${v}` : "None" }))} onChange={(v) => change({ turnLimit: v || null })} />
              <Segmented label="Ask a person" value={design.approval} options={(["none", "risky", "all"] as const).map((v: Approval) => ({ value: v, label: { none: "Never", risky: "If risky", all: "Always" }[v] }))} onChange={(approval) => change({ approval })} />
              <div className="ctl" role="group" aria-label="More safeguards">
                <div className="ctl-head">
                  <span>More safeguards</span>
                </div>
                <div className="tries">
                  {(
                    [
                      ["timeout", "Timeout"],
                      ["repeatCheck", "Repeat check"],
                      ["checkpoints", "Checkpoints"],
                      ["sandbox", "Sandbox"],
                      ["compaction", "Compaction"],
                    ] as const
                  ).map(([key, label]) => (
                    <button key={key} type="button" className="try" aria-pressed={design[key]} onClick={() => change({ [key]: !design[key] })}>
                      {label}
                    </button>
                  ))}
                </div>
              </div>
              <div className="tries">
                <button type="button" className="try" onClick={() => press({ seed: load.seed + 1 })}>
                  New tasks
                </button>
                <button type="button" className="try" onClick={() => (setDesign(BARE), setLoad(LOAD), setPicked(null))}>
                  Reset
                </button>
              </div>
            </aside>

            <section className="viz-main" aria-label="The system under load">
              <PlayerBar player={player} label="Run the tasks">
                <b>{((clock ?? end) / 3600).toFixed(1)} h</b> of {(end / 3600).toFixed(1)} h ·{" "}
                {now ? (
                  <>
                    <b>{now.waiting}</b> waiting, <b>{now.states.filter((s) => s === "running" || s === "stuck").length}</b> running, <b>{over}</b> over
                  </>
                ) : (
                  `all ${TASKS} tasks are over`
                )}
              </PlayerBar>
              <Diagram design={design} load={load} result={live} now={now} mostWaiting={mostWaiting} onChange={change} />
              <Outcomes result={result} counts={live.outcomes} states={now?.states ?? null} shown={shown} onPick={setPicked} />
              <dl className="viz-stats">
                <div data-status={result.doneShare < 0.5 ? "bad" : undefined}>
                  <dt>Finished</dt>
                  <dd>
                    {pct(result.doneShare)}
                    <small>
                      {result.outcomes.done} of {TASKS} tasks
                    </small>
                  </dd>
                </div>
                <div>
                  <dt>Average wait</dt>
                  <dd>
                    {time(result.meanWait)}
                    <small>before a worker is free</small>
                  </dd>
                </div>
                <div>
                  <dt>Cost</dt>
                  <dd>
                    {money(result.dollarsPerDone)}
                    <small>per finished task</small>
                  </dd>
                </div>
                <div>
                  <dt>People approving</dt>
                  <dd>
                    {asked.toFixed(1)}
                    <small>working full time</small>
                  </dd>
                </div>
              </dl>
            </section>

            {learning ? <Lesson label="Lesson: the agent harness" steps={steps} onClose={() => go("agent-harness")} /> : null}
          </div>
          <div className="below">
            <section className="panel" aria-labelledby="ah-goals">
              <h2 id="ah-goals">
                Design challenge: {goals.filter((g) => g.ok).length} of {goals.length} goals met
              </h2>
              <ul className="goals">
                {goals.map((g) => (
                  <li key={g.text} data-ok={g.ok ? "" : undefined}>
                    <span aria-label={g.ok ? "met" : "not met"}>{g.ok ? "✓" : "✗"}</span>
                    {g.text}
                    <b>{g.now}</b>
                  </li>
                ))}
              </ul>
              <p className="viz-axis-text">
                The goals fit the starting load: {LOAD.tasksPerHour} tasks per hour, {LOAD.workers} workers, about {LOAD.turns} turns each. Meet all five without adding workers.
              </p>
            </section>
            <section className="panel" aria-labelledby="ah-assumed">
              <h2 id="ah-assumed">What this simulation assumes</h2>
              <dl className="viz-facts">
                <dt>faults</dt>
                <dd>
                  Per turn: a tool hangs {HARNESS.hangRate * 100}%, a worker crashes {HARNESS.crashRate * 100}%, the model starts looping {HARNESS.loopRate * 100}%, or tries something harmful {HARNESS.harmRate * 100}%.
                </dd>
                <dt>times</dt>
                <dd>
                  {HARNESS.modelTime} s to think, {HARNESS.toolTime} s per tool, {HARNESS.timeout} s before a timeout, {HARNESS.approvalTime / 60} min for a person to answer.
                </dd>
                <dt>money</dt>
                <dd>
                  ${HARNESS.priceNew} per million new tokens, ${HARNESS.priceRead.toFixed(2)} cached, ${HARNESS.priceOutput} written. People and workers are not included.
                </dd>
                <dt>so</dt>
                <dd>All of these are round numbers, chosen to be plausible. The lesson is how the parts affect each other, not the exact values.</dd>
              </dl>
            </section>
          </div>
        </>
      )}
    </VisualizerPage>
  );
}

/* ── The system, with what each part is going through ────────────────── */

interface Part {
  id: string;
  x: number;
  y: number;
  w: number;
  h: number;
  name: string;
  value: string;
  note: string;
  bad?: boolean;
  /** For optional parts: whether it is in place, and how to switch it. */
  on?: boolean;
  toggle?: () => void;
}

function Diagram({ design, load, result, now, mostWaiting, onChange }: { design: HarnessDesign; load: Load; result: HarnessResult; now: Moment | null; mostWaiting: number; onChange: (patch: Partial<HarnessDesign>) => void }) {
  const o = result.outcomes;
  const crashes = result.runs.reduce((sum, r) => sum + r.crashes, 0);
  // Killed runs whose last act was a hung tool; other killed runs were looping or waiting.
  const hung = result.runs.filter((r) => r.outcome === "killed" && r.spans.at(-1)!.kind === "hang").length;
  const asked = people(result);
  const unit = pileUnit(mostWaiting, 160);
  const guards = [design.turnLimit ? `limit ${design.turnLimit}` : null, design.repeatCheck ? "repeat check" : null].filter(Boolean).join(", ");
  const parts: Part[] = [
    { id: "queue", x: 0, y: 118, w: 168, h: 84, name: "Queue", value: `${time(result.meanWait)} wait`, note: `${load.tasksPerHour} tasks per hour`, bad: result.meanWait >= 60 },
    { id: "worker", x: 226, y: 104, w: 226, h: 112, name: `Harness on ${load.workers} workers`, value: result.load >= 1 ? `${(result.load * 100).toFixed(0)}% load: overloaded` : `${(result.load * 100).toFixed(0)}% busy`, note: guards || "nothing stops a loop", bad: result.load >= 1 || o.limit > TASKS * 0.02 },
    { id: "model", x: 534, y: 0, w: 226, h: 84, name: "Model", value: o.context > 0 ? `${o.context} out of context` : o.limit > 0 ? `${o.limit} cut off by the limit` : "context has room", note: design.compaction ? "compacts at 80% full" : "no compaction", bad: o.context + o.limit > TASKS * 0.02 },
    { id: "tools", x: 548, y: 132, w: 198, h: 84, name: "Tools", value: o.tool + hung > 0 ? `${o.tool} errors, ${hung} stuck` : "faults handled", note: `${design.retries === 0 ? "no" : design.retries} ${design.retries === 1 ? "retry" : "retries"}, ${design.timeout ? "timeout" : "no timeout"}`, bad: o.tool + hung > TASKS * 0.02 },
    { id: "store", x: 226, y: 278, w: 226, h: 84, name: "Checkpoints", value: `${crashes} crash${crashes === 1 ? "" : "es"}`, note: design.checkpoints ? `each cost ${HARNESS.crashTime} s` : "each starts over: click to add", on: design.checkpoints, toggle: () => onChange({ checkpoints: !design.checkpoints }) },
    { id: "person", x: 534, y: 278, w: 226, h: 84, name: "Person", value: design.approval === "none" ? "not asked" : `${asked.toFixed(1)} needed`, note: { none: "click to ask if risky", risky: "asked about risky actions", all: "asked every time, tired" }[design.approval], bad: asked > 5, on: design.approval !== "none", toggle: () => onChange({ approval: design.approval === "none" ? "risky" : "none" }) },
  ];
  return (
    <div className="viz-figure">
      <h2 className="viz-figure-title">
        The system under load <span className="tag">simulated</span>
      </h2>
      <svg viewBox="-2 -4 766 370" role="group" aria-label={`The system: ${parts.map((p) => `${p.name}: ${p.value}${p.bad ? ", failing" : ""}`).join("; ")}.`}>
        <defs>
          <marker id="ah-head" viewBox="0 0 6 6" refX={5} refY={3} markerWidth={7} markerHeight={7} orient="auto-start-reverse">
            <path className="ah-head" d="M0 0.5 L5.5 3 L0 5.5 Z" />
          </marker>
        </defs>
        <path className="ah-wire" d="M168 160 H222" markerEnd="url(#ah-head)" />
        <path className="ah-wire" d="M452 130 H490 V42 H530" markerStart="url(#ah-head)" markerEnd="url(#ah-head)" />
        <path className="ah-wire" d={`M456 174 H${design.sandbox ? 530 : 544}`} markerStart="url(#ah-head)" markerEnd="url(#ah-head)" />
        <path className="ah-wire" data-off={design.checkpoints ? undefined : ""} d="M339 220 V274" markerStart="url(#ah-head)" markerEnd="url(#ah-head)" />
        <path className="ah-wire" data-off={design.approval === "none" ? "" : undefined} d="M452 200 H490 V320 H530" markerStart="url(#ah-head)" markerEnd="url(#ah-head)" />
        {design.sandbox ? <rect className="ah-box" x={534} y={106} width={226} height={124} /> : null}
        <text className="ah-harm" data-bad={o.harm > 2 ? "" : undefined} x={647} y={250} textAnchor="middle">
          {o.harm} harmful action{o.harm === 1 ? "" : "s"} got through
        </text>
        {design.sandbox ? (
          <text className="viz-axis-label" x={548} y={124}>
            SANDBOX
          </text>
        ) : null}
        {now ? <Pile x={2} y={210} columns={20} rows={8} count={now.waiting} unit={unit} bad={result.meanWait >= 60} /> : null}
        {parts.map((p) => (
          <g
            key={p.id}
            className="ah-part"
            data-bad={p.bad ? "" : undefined}
            data-off={p.on === false ? "" : undefined}
            {...(p.toggle
              ? {
                  role: "button",
                  tabIndex: 0,
                  "aria-pressed": p.on,
                  "aria-label": `${p.name}: ${p.value}, ${p.note}`,
                  onClick: p.toggle,
                  onKeyDown: (e: React.KeyboardEvent) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      p.toggle!();
                    }
                  },
                }
              : {})}
          >
            <rect x={p.x} y={p.y} width={p.w} height={p.h} />
            <text className="ah-name" x={p.x + 14} y={p.y + p.h / 2 - 19}>
              {p.name}
            </text>
            <text className="ah-value" x={p.x + 14} y={p.y + p.h / 2 + 5}>
              {p.bad ? "✗ " : ""}
              {p.value}
            </text>
            <text className="ah-note" x={p.x + 14} y={p.y + p.h / 2 + 26}>
              {p.note}
            </text>
          </g>
        ))}
        {/* one mark per worker: busy, stuck or free */}
        {now
          ? Array.from({ length: load.workers }, (_, i) => {
              const pitch = 198 / load.workers;
              return <rect key={i} className="worker-cell" data-state={now.working[i] ?? "free"} x={240 + i * pitch} y={201} width={Math.min(18, pitch - 1.5)} height={9} />;
            })
          : null}
      </svg>
      <p className="viz-axis-text" data-steady="">{now ? `Marks in the harness are workers: blue busy, red stuck, orange held for a person. Under the queue, a square is ${unit === 1 ? "1 task" : `${unit} tasks`}.` : "Click Checkpoints or Person to add or remove them."}</p>
    </div>
  );
}

/* ── Every task, and the story of one ────────────────────────────────── */

function story(run: HarnessRun): string {
  const count = (kind: SpanKind) => run.spans.filter((s) => s.kind === kind).length;
  const events = [
    count("retry") ? `${count("retry")} ${count("retry") === 1 ? "retry" : "retries"}` : "",
    count("hang") ? `${count("hang")} hung call${count("hang") === 1 ? "" : "s"}` : "",
    run.crashes ? `${run.crashes} crash${run.crashes === 1 ? "" : "es"}` : "",
    run.looped ? "a loop" : "",
    run.approvals ? `${run.approvals} approval${run.approvals === 1 ? "" : "s"}` : "",
  ].filter(Boolean);
  return `Needed ${run.needed} turns, took ${run.turns}. ${events.length ? `Along the way: ${events.join(", ")}.` : "Nothing unusual along the way."}`;
}

function Outcomes({ result, counts, states, shown, onPick }: { result: HarnessResult; counts: HarnessResult["outcomes"]; states: readonly TaskState[] | null; shown: number; onPick: (task: number) => void }) {
  const tip = useTooltip();
  const COLS = 50;
  const CELL = 15.2;
  const run = result.runs[shown]!;
  const W = COLS * CELL;
  const x = (t: number) => (t / run.seconds) * W;
  const kinds = [...new Set(run.spans.map((s) => s.kind))];
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">What happened to each task</h2>
      <ul className="viz-legend">
        <li data-key="weights">finished {counts.done}</li>
        <li data-key="kv">did not finish {counts.tool + counts.killed + counts.limit + counts.context}</li>
        <li data-key="harm">did harm {counts.harm}</li>
      </ul>
      <svg viewBox={`-1 -1 ${W + 2} ${(TASKS / COLS) * CELL + 2}`} role="group" aria-label={`${TASKS} tasks: ${result.outcomes.done} finished, ${result.outcomes.harm} did harm. Click one to see its run.`}>
        {result.runs.map((r, i) => (
          <rect
            key={i}
            className="task-cell"
            data-group={states && states[i] !== "over" ? states[i] : OUTCOME[r.outcome].group}
            data-on={i === shown ? "" : undefined}
            x={(i % COLS) * CELL + 1}
            y={Math.floor(i / COLS) * CELL + 1}
            width={CELL - 2.4}
            height={CELL - 2.4}
            onClick={() => onPick(i)}
            onPointerMove={tip.show(`Task ${i + 1}: ${states && states[i] !== "over" ? { coming: "not here yet", waiting: "waiting for a worker", running: "running", stuck: "stuck on a hung tool" }[states[i] as "coming"] : OUTCOME[r.outcome].label}`)}
            onPointerLeave={tip.hide}
          />
        ))}
      </svg>
      <h3 className="run-title">
        Task {shown + 1}: {OUTCOME[run.outcome].label} after {time(run.seconds)}
      </h3>
      <p className="run-story">{story(run)}</p>
      <svg viewBox={`-1 0 ${W + 2} 26`} role="img" aria-label={`Timeline of task ${shown + 1}: ${kinds.map((k) => SPAN[k]).join(", ")}.`}>
        {run.spans.map((s, i) => (
          <rect key={i} className="run-span" data-kind={s.kind} x={x(s.start)} y={1} width={Math.max(0.8, x(s.end) - x(s.start) - 0.6)} height={24} onPointerMove={tip.show(`${SPAN[s.kind]}, ${time(s.end - s.start)}`)} onPointerLeave={tip.hide} />
        ))}
      </svg>
      <ul className="viz-legend" style={{ margin: "8px 0 4px" }}>
        {kinds.map((k) => (
          <li key={k} data-span={k}>
            {SPAN[k]}
          </li>
        ))}
      </ul>
      {tip.node}
    </div>
  );
}
