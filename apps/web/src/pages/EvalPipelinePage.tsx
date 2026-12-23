import * as React from "react";
import { RELEASES, logOdds, perfectQuality, simulateReleases, summarizeReleases, type GateRule, type History, type JudgeKind, type PipelineDesign, type PipelineSummary } from "@glassbox/inference-core";
import { Segmented, Slider } from "../components/controls";
import { Lesson, type LessonStep } from "../components/Lesson";
import { useTooltip } from "../components/Tooltip";
import { PlayerBar, usePlayer } from "../components/motion";
import { VisualizerPage } from "../components/VisualizerPage";
import { EXERCISES } from "../practice-files";
import { systemStage } from "../study/systems";
import { along } from "../study/journey";
import { go } from "../study/route";
import type { Point } from "../study/types";
import "./viz.css";

const STAGE = systemStage("eval-pipeline");
const NONE: PipelineDesign = { tasks: 200, judge: "quick", gate: "none", paired: false, fresh: false, canary: false, monitoring: false, bundle: 1 };
const WEAK: PipelineDesign = { ...NONE, gate: "higher" };
const FULL: PipelineDesign = { tasks: 2000, judge: "tuned", gate: "higher", paired: true, fresh: true, canary: true, monitoring: true, bundle: 1 };
const YEARS = 300;
const TASKS = [50, 200, 500, 1000, 2000, 5000];
const JUDGE: Record<JudgeKind, string> = { quick: "Quick", tuned: "Tuned", people: "People" };
const GATES: readonly { value: GateRule; label: string; note: string }[] = [
  { value: "none", label: "nothing", note: "ships everything" },
  { value: "notWorse", label: "a clear drop", note: "blocks a clear drop" },
  { value: "higher", label: "any drop", note: "blocks any drop" },
  { value: "better", label: "no clear gain", note: "needs a clear gain" },
];
const n = (x: number) => x.toLocaleString("en-US");
const pct = (x: number, digits = 0) => `${(x * 100).toFixed(digits)}%`;
const money = (x: number) => `$${n(Math.round(x))}`;
const same = (a: object, b: object) => JSON.stringify(a) === JSON.stringify(b);
const IDEAL = perfectQuality(YEARS, 1);
const SHIP_ALL = summarizeReleases(NONE, YEARS, 1).quality;

/** Length of the year on screen, and how long one change takes to cross the pipeline. */
const SECONDS = 17;
const TRIP = 2.4;
/** The first changes leave slowly, so that single ones can be followed; then they come faster. */
const launch = (i: number) => (i / (RELEASES.count - 1)) ** 0.7 * (SECONDS - TRIP - 0.1);

export function EvalPipelinePage({ tab }: { tab: string | null }) {
  const [design, setDesign] = React.useState<PipelineDesign>(WEAK);
  const [year, setYear] = React.useState(1);
  const player = usePlayer(SECONDS);
  // A changed setting shows its result at once; another year and examples are played.
  const change = (patch: Partial<PipelineDesign>) => {
    setDesign((d) => ({ ...d, ...patch }));
    player.finish();
  };
  const history = React.useMemo(() => simulateReleases(design, year), [design, year]);
  const clock = player.t < 1 ? player.t * SECONDS : null;
  const done = clock === null ? RELEASES.count : history.releases.filter((_, i) => launch(i) + TRIP <= clock).length;
  const past = history.releases.slice(0, done);
  const reached = past.filter((r) => r.kind === "hurts" && (r.fate === "live" || r.fate === "rolledBack")).length;
  const average = React.useMemo(() => summarizeReleases(design, YEARS, 1), [design]);
  const preset = (label: string, d: PipelineDesign) => ({ label, run: () => (setDesign(d), player.show(0, 1)), on: same(design, d) });
  const goals = [
    { text: "at least 91% good answers at year end", now: pct(average.finalQuality, 1), ok: average.finalQuality >= 0.91 },
    { text: "at most 1.2 harmful changes reach everyone", now: average.harmfulToAll.toFixed(1), ok: average.harmfulToAll <= 1.2 },
    { text: "at most 6 improvements lost", now: average.helpfulLost.toFixed(1), ok: average.helpfulLost <= 6 },
    { text: "a big drop is undone within 2 days", now: `${average.daysToUndo} ${average.daysToUndo === 1 ? "day" : "days"}`, ok: average.daysToUndo <= 2 },
    { text: "at most $12,000 a year", now: money(average.dollarsPerYear), ok: average.dollarsPerYear <= 12_000 },
  ];

  const TUNED: PipelineDesign = { ...WEAK, judge: "tuned" };
  const MANY: PipelineDesign = { ...TUNED, tasks: 2000 };
  const PAIRED: PipelineDesign = { ...MANY, paired: true };
  const FRESH: PipelineDesign = { ...PAIRED, fresh: true };
  const steps: LessonStep[] = [
    {
      title: "A weak eval can be worse than none",
      body: (
        <>
          <p>
            A team makes {RELEASES.count} changes to its AI product in a year: new prompts, new models, new tools. Some help, some do harm, and nobody can tell which by looking. So they run an <b>eval</b> before
            each release and block it if the score drops.
          </p>
          <p>But this eval has only 200 tasks and a judge that is wrong a quarter of the time. Its score is mostly noise.</p>
        </>
      ),
      tries: [preset("Ship everything", NONE), preset("Small eval, quick judge", WEAK)],
      watch: "It does stop harm. But it also throws away 11 of 24 improvements, and the year ends at 84% good answers. Shipping everything ends at 87%.",
    },
    {
      title: "Measure more precisely",
      body: (
        <>
          <p>
            There are three ways to cut the noise: a <b>better judge</b>, <b>more tasks</b>, and running both versions on the <b>same tasks</b>, so that easy and hard tasks cancel out.
          </p>
          <p>People judge best. But at 2,000 tasks a week that is about 67 hours of reading for every release. A tuned model judge, checked against people, gets close.</p>
        </>
      ),
      tries: [preset("Tuned judge", TUNED), preset("+ 2,000 tasks", MANY), preset("+ same tasks", PAIRED), preset("People", { ...PAIRED, judge: "people" })],
      watch: "Improvements lost fall from 9.6 to 5.9 to 4.8. The same rule now makes far fewer mistakes.",
    },
    {
      title: "Choose which mistake you prefer",
      body: (
        <>
          <p>No eval is perfect, so the rule decides which way it fails. Block only a clear drop, and small harm slips through. Demand a clear gain, and most real improvements never ship.</p>
          <p>Many improvements are small. Proving each one takes more tasks than most teams have.</p>
        </>
      ),
      tries: [preset("Block a clear drop", { ...PAIRED, gate: "notWorse" }), preset("Block any drop", PAIRED), preset("Demand a clear gain", { ...PAIRED, gate: "better" })],
      watch: "Compare the hollow bars. Demanding proof stops nearly all harm, and loses 16 of 24 improvements.",
    },
    {
      title: "Test what the test set misses",
      body: (
        <>
          <p>Users ask things your tasks do not cover, so some harm is invisible to the eval at any size. Add failures from production to the test set, and it covers more.</p>
          <p>
            Then release to a few users first: a <b>canary</b>. Real questions, real answers, and only {pct(RELEASES.canaryShare)} of users see the harm.
          </p>
        </>
      ),
      tries: [preset("Fixed test set", PAIRED), preset("Add failures", FRESH), preset("+ canary", { ...FRESH, canary: true })],
      watch: "Harmful changes that reach everyone fall from 4.2 to 1.8 to 0.9 a year.",
    },
    {
      title: "Watch, and ship small",
      body: (
        <>
          <p>
            Something will still get through. <b>Monitoring</b> grades a sample of live answers and rolls a bad release back in a day. Otherwise you wait for complaints, and small drops never cause any.
          </p>
          <p>Ship changes one at a time too. In a release with four changes, one bad change takes the good ones down with it, and you cannot tell which it was.</p>
        </>
      ),
      tries: [preset("+ monitoring", FULL), preset("4 changes at a time", { ...FULL, bundle: 4 })],
      watch: "Batches of four cost a quarter as much to test. But they lose 12 improvements, and the year ends at 83% instead of 91%.",
    },
  ];

  return (
    <VisualizerPage
      route="eval-pipeline"
      tab={tab}
      name="Eval pipeline"
      title="Every week, decide what to ship without knowing if it is better."
      lede={`${RELEASES.count} changes in a year, some good and some harmful. Build the pipeline that lets the good ones through and stops the rest.`}
      code={{
        title: "The parts of the pipeline, in plain Python",
        body: (
          <>
            Checking a judge against people, a paired comparison, a gate with must-pass tasks, a stable canary, a monitor, and turning failures into tasks. This is the reference answer to the exercise in the
            Practice tab, so try that first if you want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.evalPipeline}
      questions={STAGE.questions}
      compute={STAGE.compute}
    >
      {(learning) => (
        <>
          <div className="lab" data-learning={learning ? "" : undefined}>
            <aside className="panel controls" aria-label="Pipeline design">
              <div className="ctl" role="group" aria-label="Block a release for">
                <div className="ctl-head">
                  <span>Block a release for</span>
                </div>
                <div className="tries">
                  {GATES.map((g) => (
                    <button key={g.value} type="button" className="try" aria-pressed={design.gate === g.value} onClick={() => change({ gate: g.value })}>
                      {g.label}
                    </button>
                  ))}
                </div>
              </div>
              <Slider label="Test tasks" value={TASKS.indexOf(design.tasks)} min={0} max={TASKS.length - 1} display={n(design.tasks)} onChange={(i) => change({ tasks: TASKS[i]! })} />
              <Segmented label="Judge" value={design.judge} options={(["quick", "tuned", "people"] as const).map((v) => ({ value: v, label: JUDGE[v] }))} onChange={(judge) => change({ judge })} />
              <Segmented label="Changes in each release" value={design.bundle} options={[1, 2, 4].map((v) => ({ value: v, label: `${v}` }))} onChange={(bundle) => change({ bundle })} />
              <div className="ctl" role="group" aria-label="More design choices">
                <div className="ctl-head">
                  <span>More design choices</span>
                </div>
                <div className="tries">
                  {(
                    [
                      ["paired", "Same tasks for both"],
                      ["fresh", "Add failures to tests"],
                      ["canary", "Canary"],
                      ["monitoring", "Monitoring"],
                    ] as const
                  ).map(([key, label]) => (
                    <button key={key} type="button" className="try" aria-pressed={design[key]} onClick={() => change({ [key]: !design[key] })}>
                      {label}
                    </button>
                  ))}
                </div>
              </div>
              <div className="tries">
                <button type="button" className="try" onClick={() => (setYear((y) => y + 1), player.show(0, 1))}>
                  Another year
                </button>
                <button type="button" className="try" onClick={() => (setDesign(WEAK), setYear(1), player.show(0, 1))}>
                  Reset
                </button>
              </div>
            </aside>

            <section className="viz-main" aria-label="The pipeline">
              <PlayerBar player={player} label="Play the year">
                Change <b>{done}</b> of {RELEASES.count} · <b>{reached}</b> harmful {reached === 1 ? "one" : "ones"} reached everyone · {pct(history.quality[done]!, 1)} good answers
              </PlayerBar>
              <Diagram design={design} average={average} history={history} clock={clock} onChange={change} />
              <Year design={design} year={year} history={history} done={done} />
              <QualityChart average={average} done={done} />
              <dl className="viz-stats">
                <div>
                  <dt>Good answers</dt>
                  <dd>
                    {pct(average.finalQuality, 1)}
                    <small>at year end, from {pct(RELEASES.startQuality)}</small>
                  </dd>
                </div>
                <div data-status={average.harmfulToAll > 5 ? "bad" : undefined}>
                  <dt>Harm to everyone</dt>
                  <dd>
                    {average.harmfulToAll.toFixed(1)}
                    <small>of {average.harmful.toFixed(0)} harmful changes</small>
                  </dd>
                </div>
                <div data-status={average.helpfulLost > 8 ? "bad" : undefined}>
                  <dt>Improvements lost</dt>
                  <dd>
                    {average.helpfulLost.toFixed(1)}
                    <small>of {average.helpful.toFixed(0)} that help</small>
                  </dd>
                </div>
                <div>
                  <dt>Cost of testing</dt>
                  <dd>
                    {money(average.dollarsPerYear)}
                    <small>{average.personHoursPerYear > 0 ? `and ${n(Math.round(average.personHoursPerYear))} hours, a year` : "a year"}</small>
                  </dd>
                </div>
              </dl>
            </section>

            {learning ? <Lesson label="Lesson: an eval pipeline" steps={steps} onClose={() => go("eval-pipeline")} /> : null}
          </div>
          <div className="below">
            <section className="panel" aria-labelledby="ep-goals">
              <h2 id="ep-goals">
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
              <p className="viz-axis-text">Goals use the average of {YEARS} simulated years, so one lucky year does not decide.</p>
            </section>
            <section className="panel" aria-labelledby="ep-assumed">
              <h2 id="ep-assumed">What this simulation assumes</h2>
              <dl className="viz-facts">
                <dt>changes</dt>
                <dd>
                  {pct(RELEASES.helps)} help a little, {pct(RELEASES.hurts)} do harm, sometimes a lot, and the rest do almost nothing.
                </dd>
                <dt>tests</dt>
                <dd>
                  A fixed test set cannot see {pct(RELEASES.blindFixed)} of harmful changes; one that grows with failures misses {pct(RELEASES.blindFresh)}. The judges are right{" "}
                  {(["quick", "tuned", "people"] as const).map((j) => pct(RELEASES.judge[j].accuracy)).join(", ")} of the time.
                </dd>
                <dt>live</dt>
                <dd>
                  A canary grades {n(RELEASES.canaryGraded)} answers and monitoring {n(RELEASES.monitorGraded)}. Without monitoring, users complain about drops of {pct(RELEASES.complaintDrop)} or more after{" "}
                  {RELEASES.complaintDays} days.
                </dd>
                <dt>so</dt>
                <dd>These are round numbers, not data from any company. Your own changes will help and harm at other rates; the trade-offs are the same.</dd>
              </dl>
            </section>
          </div>
        </>
      )}
    </VisualizerPage>
  );
}

/* ── The pipeline as a loop ──────────────────────────────────────────── */

function Diagram({ design, average, history, clock, onChange }: { design: PipelineDesign; average: PipelineSummary; history: History; clock: number | null; onChange: (patch: Partial<PipelineDesign>) => void }) {
  const gated = design.gate !== "none";
  const accuracy = RELEASES.judge[design.judge].accuracy;
  const blind = design.fresh ? RELEASES.blindFresh : RELEASES.blindFixed;
  const W = 176;
  const H = 92;
  const LOW = 150;
  const at = (i: number) => i * (W + 19.5);
  // Each change runs along a lane under the boxes and ends where the pipeline stopped it.
  const [UP, DOWN] = [H + 10, LOW + H + 12];
  // Down the right edge, clear of the text in the canary box.
  const right = at(3) + W - 9;
  const ROUTE: Record<History["releases"][number]["fate"], readonly Point[]> = {
    blocked: [[0, UP], [at(3) + 30, UP], [at(3) + 34, UP + 22]],
    canary: [[0, UP], [right, UP], [right, DOWN], [right - 6, DOWN + 20]],
    live: [[0, UP], [right, UP], [right, DOWN], [at(2) + W / 2, DOWN]],
    rolledBack: [[0, UP], [right, UP], [right, DOWN], [at(1) + W / 2, DOWN], [at(1) + W / 2 - 4, DOWN + 20]],
  };
  const dots =
    clock === null
      ? []
      : history.releases.flatMap((r, i) => {
          const f = (clock - launch(i)) / TRIP;
          return f < 0 || f > 1 ? [] : [{ i, kind: r.kind, at: along(ROUTE[r.fate], f), fade: Math.min(1, (1 - f) * 8) }];
        });
  const next = GATES[(GATES.findIndex((g) => g.value === design.gate) + 1) % GATES.length]!;
  const parts = [
    { id: "changes", x: at(0), y: 0, name: "Changes", value: `${RELEASES.count} a year`, note: design.bundle === 1 ? "shipped one by one" : `shipped ${design.bundle} at a time`, bad: false, off: false },
    { id: "tasks", x: at(1), y: 0, name: "Test tasks", value: gated ? `miss ${pct(blind)} of harm` : "not used", note: `${n(design.tasks)}, ${design.fresh ? "growing" : "never updated"}`, bad: gated && !design.fresh, off: !gated, pressed: design.fresh, toggle: () => onChange({ fresh: !design.fresh }) },
    { id: "judge", x: at(2), y: 0, name: "Judge", value: `right ${pct(accuracy)}`, note: { quick: "quick model judge", tuned: "tuned model judge", people: "people" }[design.judge], bad: accuracy < 0.8 && (gated || design.canary || design.monitoring), off: !gated && !design.canary && !design.monitoring, pressed: design.judge !== "quick", toggle: () => onChange({ judge: design.judge === "quick" ? "tuned" : "quick" }) },
    { id: "gate", x: at(3), y: 0, name: "Gate", value: gated ? `stops ${average.harmfulBlocked.toFixed(1)} harmful` : "not in use", note: GATES.find((g) => g.value === design.gate)!.note, bad: false, off: !gated, pressed: gated, toggle: () => onChange({ gate: next.value }) },
    { id: "canary", x: at(3), y: LOW, name: "Canary", value: design.canary ? `stops ${average.harmfulInCanary.toFixed(1)} harmful` : "not in use", note: design.canary ? `${pct(RELEASES.canaryShare)} of users, ${RELEASES.canaryDays} days` : "click to add", bad: false, off: !design.canary, pressed: design.canary, toggle: () => onChange({ canary: !design.canary }) },
    { id: "everyone", x: at(2), y: LOW, name: "Everyone", value: `gets ${average.harmfulToAll.toFixed(1)} harmful`, note: `and loses ${average.helpfulLost.toFixed(1)} good`, bad: average.harmfulToAll > 1.2, off: false },
    { id: "monitoring", x: at(1), y: LOW, name: "Monitoring", value: design.monitoring ? "undone in 1 day" : "not in use", note: design.monitoring ? "rolls back by itself" : `complaints: ${RELEASES.complaintDays} days`, bad: false, off: !design.monitoring, pressed: design.monitoring, toggle: () => onChange({ monitoring: !design.monitoring }) },
  ];
  return (
    <div className="viz-figure">
      <h2 className="viz-figure-title">
        The pipeline <span className="tag">simulated</span>
      </h2>
      <svg viewBox="-2 -20 768 302" role="group" aria-label={`The pipeline. ${parts.map((p) => `${p.name}: ${p.value}`).join("; ")}.`}>
        <defs>
          <marker id="ep-head" viewBox="0 0 6 6" refX={5} refY={3} markerWidth={7} markerHeight={7} orient="auto">
            <path className="ah-head" d="M0 0.5 L5.5 3 L0 5.5 Z" />
          </marker>
        </defs>
        <text className="viz-axis-label" x={0} y={-8}>
          BEFORE RELEASE
        </text>
        <text className="viz-axis-label" x={at(2)} y={LOW - 10}>
          AFTER RELEASE
        </text>
        {[0, 1, 2].map((i) => (
          <path key={i} className="ah-wire" d={`M${at(i) + W} ${H / 2} H${at(i + 1) - 2}`} markerEnd="url(#ep-head)" />
        ))}
        <path className="ah-wire" d={`M${at(3) + W / 2} ${H} V${LOW - 3}`} markerEnd="url(#ep-head)" />
        {[3, 2].map((i) => (
          <path key={i} className="ah-wire" d={`M${at(i)} ${LOW + H / 2} H${at(i - 1) + W + 3}`} markerEnd="url(#ep-head)" />
        ))}
        <path className="ah-wire" data-off={design.fresh ? undefined : ""} d={`M${at(1) + W / 2} ${LOW} V${H + 3}`} markerEnd="url(#ep-head)" />
        <text className="ah-note" x={at(1) + W / 2 - 12} y={(H + LOW) / 2 + 5} textAnchor="end" opacity={design.fresh ? 1 : 0.6}>
          {design.fresh ? "failures become new tasks" : "failures are not used"}
        </text>
        <path className="lane" d={`M0 ${UP} H${right} V${DOWN} H${at(1) + W / 2}`} />
        {dots.map((d) => (
          <circle key={d.i} className="lane-dot" data-kind={d.kind} cx={d.at[0]} cy={d.at[1]} r={5} opacity={d.fade} />
        ))}
        {parts.map((p) => (
          <g
            key={p.id}
            className="ah-part"
            data-bad={p.bad ? "" : undefined}
            data-off={p.off ? "" : undefined}
            {...(p.toggle
              ? {
                  role: "button",
                  tabIndex: 0,
                  "aria-pressed": p.pressed,
                  "aria-label": `${p.name}: ${p.value}, ${p.note}`,
                  onClick: p.toggle,
                  onKeyDown: (e: React.KeyboardEvent) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      p.toggle();
                    }
                  },
                }
              : {})}
          >
            <rect x={p.x} y={p.y} width={W} height={H} />
            <text className="ah-name" x={p.x + 13} y={p.y + 27}>
              {p.name}
            </text>
            <text className="ah-value" x={p.x + 13} y={p.y + 51}>
              {p.bad ? "✗ " : ""}
              {p.value}
            </text>
            <text className="ah-note" x={p.x + 13} y={p.y + 72}>
              {p.note}
            </text>
          </g>
        ))}
      </svg>
      <p className="viz-axis-text">Each dot is a change: blue helps, orange does harm, grey does neither. Counts are averages of {YEARS} simulated years. Click Test tasks, Judge, Gate, Canary or Monitoring to change them.</p>
    </div>
  );
}

/* ── One year: what each change truly did, and what became of it ─────── */

const FATE = { live: "shipped", blocked: "blocked before release", canary: "stopped in the canary", rolledBack: "reached everyone, then rolled back" } as const;

function Year({ design, year, history, done }: { design: PipelineDesign; year: number; history: History; done: number }) {
  const tip = useTooltip();
  const W = 760;
  const H = 190;
  const M = { left: 46, right: 6, top: 10, bottom: 10 };
  const step = (W - M.left - M.right) / RELEASES.count;
  // Points of quality the change is truly worth at the time it was made.
  const worth = history.releases.map((r, i) => {
    const q = history.quality[i]!;
    return (1 / (1 + Math.exp(-(logOdds(q) + r.change))) - q) * 100;
  });
  const [low, high] = [-11, 4];
  const y = (v: number) => M.top + ((high - Math.max(low, Math.min(high, v))) / (high - low)) * (H - M.top - M.bottom);
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">Year {year}: the true effect of each change, which nobody can see</h2>
      <ul className="viz-legend">
        <li data-year="helps">helps</li>
        <li data-year="hurts">does harm</li>
        <li data-year="stopped">hollow: stopped or undone</li>
      </ul>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Of ${RELEASES.count} changes, ${history.releases.filter((r) => r.fate === "live").length} shipped and stayed. Quality ends at ${pct(history.quality.at(-1)!, 1)}.`}>
        {[3, 0, -5, -10].map((v) => (
          <g key={v}>
            <path className="chart-grid" d={`M${M.left} ${y(v)} H${W - M.right}`} />
            <text className="chart-tick" x={M.left - 8} y={y(v) + 4} textAnchor="end">
              {v > 0 ? `+${v}` : `${v}`.replace("-", "−")}
            </text>
          </g>
        ))}
        {history.releases.slice(0, done).map((r, i) => {
          const v = worth[i]!;
          const x = M.left + i * step;
          const height = Math.max(2, Math.abs(y(v) - y(0)));
          return (
            <g key={i}>
              <rect className="year-bar" data-up={v >= 0 ? "" : undefined} data-stopped={r.fate === "live" ? undefined : ""} x={x + 2} y={v >= 0 ? y(0) - height : y(0)} width={step - 4} height={height} />
              <rect
                className="chart-hit"
                x={x}
                y={M.top}
                width={step}
                height={H - M.top - M.bottom}
                onPointerMove={tip.show(
                  `Change ${i + 1}: truly ${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(1)} points · ${r.measured === null ? "not tested" : `eval ${design.bundle > 1 ? "of the release " : ""}says ${r.measured >= 0 ? "+" : "−"}${Math.abs(r.measured * 100).toFixed(1)}`} · ${FATE[r.fate]}${r.blind && design.gate !== "none" ? " · the tasks do not cover this harm" : ""}`,
                )}
                onPointerLeave={tip.hide}
              />
            </g>
          );
        })}
      </svg>
      <p className="viz-axis-text">Points of quality, one bar for each change in order. Hover to compare the truth with what the eval said. This year ends at {pct(history.quality.at(-1)!, 1)} good answers.</p>
      {tip.node}
    </div>
  );
}

/* ── Quality over the year ───────────────────────────────────────────── */

function QualityChart({ average, done }: { average: PipelineSummary; done: number }) {
  const tip = useTooltip();
  const W = 760;
  const H = 230;
  const M = { left: 46, right: 128, top: 14, bottom: 40 };
  const count = RELEASES.count;
  const x = (i: number) => M.left + (i / count) * (W - M.left - M.right);
  const y = (v: number) => M.top + ((0.97 - v) / (0.97 - 0.68)) * (H - M.top - M.bottom);
  const lines = [
    { label: "Perfect knowledge", values: IDEAL, on: false },
    { label: "Ship everything", values: SHIP_ALL, on: false },
    { label: "Your pipeline", values: average.quality, on: true },
  ];
  // Labels sit at the line ends; push them apart when lines finish close together.
  const labels = lines.map((l) => ({ ...l, y: y(l.values.at(-1)!) + 4 })).sort((a, b) => a.y - b.y);
  labels.forEach((l, i) => {
    if (i > 0) l.y = Math.max(l.y, labels[i - 1]!.y + 15);
  });
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">Good answers over the year</h2>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Share of good answers after ${count} changes: ${lines.map((l) => `${l.label} ${pct(l.values.at(-1)!, 1)}`).join(", ")}.`}>
        {[0.7, 0.8, 0.9].map((v) => (
          <g key={v}>
            <path className="chart-grid" d={`M${M.left} ${y(v)} H${W - M.right}`} />
            <text className="chart-tick" x={M.left - 8} y={y(v) + 4} textAnchor="end">
              {pct(v)}
            </text>
          </g>
        ))}
        {[0, 20, 40, 60].map((i) => (
          <text key={i} className="chart-tick" x={x(i)} y={H - M.bottom + 17} textAnchor="middle">
            {i}
          </text>
        ))}
        <text className="viz-axis-label" x={M.left} y={H - 5}>
          CHANGES SO FAR
        </text>
        {lines.map((l) => (
          <path key={l.label} className="chart-line recall-line" data-on={l.on ? "" : undefined} d={(l.on ? l.values.slice(0, done + 1) : l.values).map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)} ${y(v).toFixed(1)}`).join(" ")} />
        ))}
        {labels.map((l) => (
          <text key={l.label} className="chart-here" opacity={l.on ? 1 : 0.65} x={W - M.right + 9} y={l.y}>
            {l.label}
          </text>
        ))}
        <rect
          className="chart-hit"
          x={M.left}
          y={M.top}
          width={W - M.left - M.right}
          height={H - M.top - M.bottom}
          onPointerMove={(e) => {
            const box = e.currentTarget.getBoundingClientRect();
            const i = Math.round(Math.min(1, Math.max(0, (e.clientX - box.left) / box.width)) * count);
            tip.show(`After ${i} changes: ${lines.map((l) => `${l.label.toLowerCase()} ${pct(l.values[i]!, 1)}`).join(" · ")}`)(e);
          }}
          onPointerLeave={tip.hide}
        />
      </svg>
      <p className="viz-axis-text">Averages of {YEARS} simulated years. The axis starts at 68%. Perfect knowledge ships only what truly helps, so no pipeline can beat it.</p>
      {tip.node}
    </div>
  );
}
