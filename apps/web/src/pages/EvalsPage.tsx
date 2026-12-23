import * as React from "react";
import { passAll, scoreGaps, simulateEval, tasksNeeded, wilson } from "@glassbox/inference-core";
import { Slider } from "../components/controls";
import { Lesson, type LessonStep } from "../components/Lesson";
import { useTooltip } from "../components/Tooltip";
import { PlayerBar, usePlayer } from "../components/motion";
import { VisualizerPage } from "../components/VisualizerPage";
import { EXERCISES } from "../practice-files";
import { agentStage } from "../study/agents";
import { go } from "../study/route";
import "./viz.css";

const STAGE = agentStage("evals");
const SIZES = [20, 50, 100, 200, 500, 1000, 2000];
const RUNS = 400;
const n = (x: number) => x.toLocaleString("en-US");
const pct = (x: number, digits = 1) => `${(x * 100).toFixed(digits)}%`;

interface State {
  /** True pass rates, in percent. In real life you never see these. */
  a: number;
  b: number;
  tasks: number;
  seed: number;
  k: number;
}

export function EvalsPage({ tab }: { tab: string | null }) {
  const [s, setS] = React.useState<State>({ a: 70, b: 75, tasks: 100, seed: 1, k: 4 });
  const player = usePlayer(8);
  const change = (patch: Partial<State>, then: () => void) => {
    setS((prev) => ({ ...prev, ...patch }));
    // k belongs to the table below, not to the run.
    if ((["a", "b", "tasks", "seed"] as const).some((key) => patch[key] !== undefined && patch[key] !== s[key])) then();
  };
  const set = (patch: Partial<State>) => change(patch, player.finish);
  const watch = (patch: Partial<State>) => change(patch, () => player.show(0, 1));
  // The first few results come slowly, so that the wide interval can be seen.
  const done = player.t >= 1 ? s.tasks : Math.max(1, Math.ceil(s.tasks * player.t ** 1.8));
  const results = React.useMemo(() => [simulateEval(s.a / 100, s.tasks, 2 * s.seed), simulateEval(s.b / 100, s.tasks, 2 * s.seed + 1)] as const, [s.a, s.b, s.tasks, s.seed]);
  const score = (all: readonly boolean[]) => {
    const passes = all.slice(0, done).filter(Boolean).length;
    return { passes, rate: passes / done, ...wilson(passes, done) };
  };
  const A = score(results[0]);
  const B = score(results[1]);
  const better = Math.max(s.a, s.b) / 100;
  const worse = Math.min(s.a, s.b) / 100;
  const gaps = React.useMemo(() => scoreGaps(better, worse, s.tasks, RUNS, 1), [better, worse, s.tasks]);
  const repeats = player.t >= 1 ? RUNS : Math.max(1, Math.floor(player.t * RUNS));
  const wrong = gaps.slice(0, repeats).filter((g) => g <= 0).length / repeats;
  const same = s.a === s.b;
  const needed = tasksNeeded(s.a / 100, s.b / 100);
  const winner = A.passes === B.passes ? null : A.passes > B.passes ? "A" : "B";
  const truth = same ? null : s.a > s.b ? "A" : "B";

  const steps: LessonStep[] = [
    {
      title: "A score is a sample",
      body: (
        <>
          <p>
            An <b>eval</b> runs a model on a set of tasks and counts the passes. But those tasks are only a sample. Another set, or another run, would give a different score.
          </p>
          <p>Here we know each model's true pass rate because we chose it. In real life you see only the score.</p>
        </>
      ),
      tries: [
        { label: "Run the eval again", run: () => watch({ seed: s.seed + 1 }) },
        { label: "Reset", run: () => watch({ a: 70, b: 75, tasks: 100, seed: 1 }), on: s.seed === 1 && s.tasks === 100 },
      ],
      watch: "The dots jump around with each run. The true rates, the vertical ticks, never move.",
    },
    {
      title: "Report the interval, not just the score",
      body: (
        <>
          <p>
            A <b>95% interval</b> is the range of true rates that fit the score you saw. The bar around each dot shows it.
          </p>
          <p>It shrinks slowly: to halve it you need four times as many tasks.</p>
        </>
      ),
      tries: [50, 200, 1000].map((tasks) => ({ label: `${n(tasks)} tasks`, run: () => watch({ tasks }), on: s.tasks === tasks })),
      watch: "The bars narrow as tasks are added, and the dots settle near the true rates.",
    },
    {
      title: "Small evals pick the wrong winner",
      body: (
        <>
          <p>
            B really is better, by 5 points. The lower chart runs the whole comparison {RUNS} times. Orange marks the times A tied or won.
          </p>
          <p>If you picked a model from one such run, that is how often you would be misled.</p>
        </>
      ),
      tries: [50, 200, 1000].map((tasks) => ({ label: `${n(tasks)} tasks`, run: () => watch({ a: 70, b: 75, tasks }), on: s.tasks === tasks })),
      watch: "The “wrong or tied” share: 34% with 50 tasks, 17% with 200, under 1% with 1,000.",
    },
    {
      title: "Small gaps need huge evals",
      body: (
        <>
          <p>The tasks you need grow with one over the gap squared. Halve the gap and you need about four times as many.</p>
          <p>So decide first what difference would matter to you. If a 2-point gain would not change your decision, do not try to measure it.</p>
        </>
      ),
      tries: [
        { label: "70 vs. 80", run: () => watch({ a: 70, b: 80 }), on: s.a === 70 && s.b === 80 },
        { label: "70 vs. 75", run: () => watch({ a: 70, b: 75 }), on: s.a === 70 && s.b === 75 },
        { label: "70 vs. 72", run: () => watch({ a: 70, b: 72 }), on: s.a === 70 && s.b === 72 },
      ],
      watch: "“Tasks needed”: 291, then 1,247, then 8,068 per model.",
    },
    {
      title: "Reliable means every time",
      body: (
        <>
          <p>
            An average hides unreliability. If an agent passes 90% of the time, the chance it succeeds on k attempts in a row is 0.9<sup>k</sup>, written <b>pass^k</b>.
          </p>
          <p>The same sum applies to steps: a job of 8 steps, each 90% reliable, finishes only 43% of the time.</p>
        </>
      ),
      tries: [
        { label: "90%, k = 1", run: () => watch({ b: 90, k: 1 }), on: s.b === 90 && s.k === 1 },
        { label: "90%, k = 8", run: () => watch({ b: 90, k: 8 }), on: s.b === 90 && s.k === 8 },
        { label: "99%, k = 8", run: () => watch({ b: 99, k: 8 }), on: s.b === 99 && s.k === 8 },
      ],
      watch: "The “every time” panel below the charts.",
    },
  ];

  return (
    <VisualizerPage
      route="evals"
      tab={tab}
      name="Evals"
      title="Is the new version better, or did it get lucky?"
      lede="Set the true quality of two models, then run an eval and see what you would have concluded. Change the number of tasks to find out when a score can be trusted."
      code={{
        title: "The statistics of an eval, in plain Python",
        body: (
          <>
            <code>wilson</code> puts an interval around a score, <code>tasks_needed</code> sizes an eval, and <code>score_gaps</code> replays a comparison hundreds of times. This is the reference answer to
            the exercise in the Practice tab, so try that first if you want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.evals}
      questions={STAGE.questions}
      compute={STAGE.compute}
    >
      {(learning) => (
        <>
          <div className="lab" data-learning={learning ? "" : undefined}>
            <aside className="panel controls" aria-label="Eval settings">
              <Slider label="Model A · true pass rate" value={s.a} min={5} max={99} display={`${s.a}%`} onChange={(a) => set({ a })} />
              <Slider label="Model B · true pass rate" value={s.b} min={5} max={99} display={`${s.b}%`} hint="You set these. An eval only ever estimates them." onChange={(b) => set({ b })} />
              <Slider label="Tasks per model" value={SIZES.indexOf(s.tasks)} min={0} max={SIZES.length - 1} display={n(s.tasks)} onChange={(i) => set({ tasks: SIZES[i]! })} />
              <div className="tries">
                <button type="button" className="try" onClick={() => watch({ seed: s.seed + 1 })}>
                  Run the eval again
                </button>
              </div>
              <Slider label="Attempts in a row · k" value={s.k} min={1} max={10} onChange={(k) => set({ k })} />
              <p className="ctl-hint">Simulated tasks: each passes at random with the rate you set. Run {s.seed}.</p>
            </aside>

            <section className="viz-main" aria-label="Eval results">
              <PlayerBar player={player} label="Run the eval">
                <b>{n(done)}</b> of {n(s.tasks)} tasks done per model. The more tasks, the narrower the interval.
              </PlayerBar>
              <Intervals a={s.a / 100} b={s.b / 100} A={A} B={B} tasks={s.tasks} done={done} results={results} />
              <p className="viz-caption" aria-live={player.playing ? "off" : "polite"}>
                {done < s.tasks ? (winner === null ? "So far it is a tie." : `So far ${winner} is ahead.`) : winner === null ? "This run is a tie." : `This run says ${winner} is better.`}{" "}
                {truth === null ? "The two are equally good, so any difference is luck." : winner === truth ? "That is correct." : `In truth, ${truth} is better.`}
              </p>
              {same ? null : <GapChart gaps={gaps} shown={repeats} tasks={s.tasks} better={truth!} worse={truth === "A" ? "B" : "A"} />}
              <dl className="viz-stats">
                <div>
                  <dt>Gap in this run</dt>
                  <dd>{`${B.rate >= A.rate ? "+" : "−"}${Math.abs((B.rate - A.rate) * 100).toFixed(1)}`} pts for B</dd>
                </div>
                <div>
                  <dt>True gap</dt>
                  <dd>{s.b >= s.a ? "+" : "−"}{Math.abs(s.b - s.a)} pts for B</dd>
                </div>
                <div>
                  <dt>Wrong or tied</dt>
                  <dd>
                    {same ? "n/a" : pct(wrong)}
                    {same ? null : <small>of {repeats} simulated evals</small>}
                  </dd>
                </div>
                <div>
                  <dt>Tasks needed</dt>
                  <dd>
                    {same ? "no gap to find" : n(needed)}
                    {same ? null : <small>per model, 80% power</small>}
                  </dd>
                </div>
              </dl>
            </section>

            {learning ? <Lesson label="Lesson: reading an eval" steps={steps} onClose={() => go("evals")} /> : null}
          </div>

          <div className="below">
            <section className="panel" aria-labelledby="eval-passk">
              <h2 id="eval-passk">
                Success every time, {s.k} in a row <span className="tag">calculated</span>
              </h2>
              <table className="viz-table">
                <thead>
                  <tr>
                    <th scope="col">Model</th>
                    <th scope="col">Once</th>
                    <th scope="col">All {s.k}</th>
                  </tr>
                </thead>
                <tbody>
                  {([["A", s.a], ["B", s.b]] as const).map(([name, rate]) => (
                    <tr key={name}>
                      <th scope="row">{name}</th>
                      <td>{rate}%</td>
                      <td>
                        <span className="viz-meter">
                          <span style={{ width: pct(passAll(rate / 100, s.k)) }} />
                        </span>
                        {pct(passAll(rate / 100, s.k))}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="note">Assumes attempts are independent. In practice some tasks always fail and others always pass, so the real figure is usually higher than p to the power k.</p>
            </section>
            <section className="panel" aria-labelledby="eval-notes">
              <h2 id="eval-notes">Using this on a real eval</h2>
              <dl className="viz-facts">
                <dt>same tasks</dt>
                <dd>Run both models on the same tasks and look at the ones where they differ. This usually needs fewer tasks than the figure above, which assumes separate ones.</dd>
                <dt>repeats</dt>
                <dd>Running 50 tasks four times is not the same as 200 tasks. Repeats measure the model's randomness, not the variety of the tasks.</dd>
                <dt>overlap</dt>
                <dd>Overlapping intervals do not prove two models are equal. They mean this eval cannot tell yet.</dd>
              </dl>
            </section>
          </div>
        </>
      )}
    </VisualizerPage>
  );
}

interface Score {
  passes: number;
  rate: number;
  low: number;
  high: number;
}

/* ── One eval run: score, interval and the hidden truth ──────────────── */

function Intervals({ a, b, A, B, tasks, done, results }: { a: number; b: number; A: Score; B: Score; tasks: number; done: number; results: readonly (readonly boolean[])[] }) {
  const tip = useTooltip();
  const W = 720;
  const X = 40;
  const x = (p: number) => X + p * (W - X - 100);
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">One eval run of {n(tasks)} tasks per model</h2>
      <ul className="viz-legend">
        <li data-key="dot">score</li>
        <li data-key="interval">95% interval</li>
        <li data-key="truth">true rate (hidden in real life)</li>
        <li data-key="fails">a failed task</li>
      </ul>
      <svg viewBox={`0 0 ${W} 150`} role="img" aria-label={`Model A scored ${pct(A.rate)}, interval ${pct(A.low)} to ${pct(A.high)}. Model B scored ${pct(B.rate)}, interval ${pct(B.low)} to ${pct(B.high)}.`}>
        {[0, 0.25, 0.5, 0.75, 1].map((t) => (
          <g key={t}>
            <path className="chart-grid" d={`M${x(t)} 6 V122`} />
            <text className="chart-tick" x={x(t)} y={138} textAnchor="middle">
              {t * 100}%
            </text>
          </g>
        ))}
        {([["A", a, A, 24, results[0]!], ["B", b, B, 84, results[1]!]] as const).map(([name, truth, r, y, all]) => (
          <g key={name} onPointerMove={tip.show(`${name}: ${r.passes} of ${n(done)} passed · 95% interval ${pct(r.low)} to ${pct(r.high)} · true rate ${pct(truth, 0)}`)} onPointerLeave={tip.hide}>
            <rect className="chart-hit" x={0} y={y - 20} width={W} height={40} />
            <text className="eval-name" x={8} y={y + 5}>
              {name}
            </text>
            <rect className="eval-interval" x={x(r.low)} y={y - 6} width={Math.max(2, x(r.high) - x(r.low))} height={12} rx={2} />
            <path className="eval-truth" d={`M${x(truth)} ${y - 15} V${y + 15}`} />
            <circle className="eval-dot" cx={x(r.rate)} cy={y} r={6} />
            {/* one tick per task, in the order they were run */}
            {[true, false].map((passed) => (
              <path
                key={String(passed)}
                className="eval-tasks"
                data-failed={passed ? undefined : ""}
                style={{ strokeWidth: Math.max(0.5, ((W - X - 100) / tasks) * 0.7) }}
                d={all.slice(0, done).map((ok, i) => (ok === passed ? `M${(x(0) + ((i + 0.5) / tasks) * (x(1) - x(0))).toFixed(1)} ${y + 21} v${passed ? 5 : 11}` : "")).join("")}
              />
            ))}
            <text className="chart-here" x={W - 8} y={y + 5} textAnchor="end">
              {pct(r.rate)}
            </text>
          </g>
        ))}
      </svg>
      {tip.node}
    </div>
  );
}

/* ── The same comparison, 400 times ──────────────────────────────────── */

function GapChart({ gaps, shown, tasks, better, worse }: { gaps: readonly number[]; shown: number; tasks: number; better: string; worse: string }) {
  const tip = useTooltip();
  const W = 720;
  const H = 210;
  const M = { left: 40, right: 12, top: 14, bottom: 40 };
  const min = Math.min(0, ...gaps);
  const max = Math.max(1, ...gaps);
  // Whole-number bins, aligned so that one bin ends exactly at 0: ties and losses never share a bin with wins.
  const size = Math.max(1, Math.ceil((max - min + 1) / 36));
  const first = Math.floor((min - 1) / size);
  const last = Math.floor((max - 1) / size);
  const bins = Array.from({ length: last - first + 1 }, (_, i) => ({ from: (first + i) * size + 1, to: (first + i + 1) * size, count: 0, all: 0 }));
  for (const [i, g] of gaps.entries()) {
    const bin = bins[Math.floor((g - 1) / size) - first]!;
    bin.all++;
    if (i < shown) bin.count++;
  }
  // The scale is set by the finished chart, so it holds still while the bars grow.
  const peak = Math.max(...bins.map((b) => b.all));
  const slot = (W - M.left - M.right) / bins.length;
  const y = (count: number) => H - M.bottom - (count / peak) * (H - M.top - M.bottom);
  const zero = M.left + (-first) * slot;
  const points = (g: number) => `${g > 0 ? "+" : g < 0 ? "−" : ""}${Math.abs((g / tasks) * 100).toFixed(1)}`;
  const step = [1, 2, 5, 10, 20, 50, 100].find((v) => peak / v <= 4) ?? 100;
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">
        The same comparison, {shown === gaps.length ? shown : `${shown} of ${gaps.length}`} times <span className="tag">simulated</span>
      </h2>
      <ul className="viz-legend">
        <li data-key="weights">{better} wins (correct)</li>
        <li data-key="kv">
          {worse} ties or wins
        </li>
      </ul>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Score of ${better} minus ${worse} across ${gaps.length} simulated evals, from ${points(min)} to ${points(max)} points.`}>
        {Array.from({ length: Math.floor(peak / step) + 1 }, (_, i) => i * step).map((t) => (
          <g key={t}>
            <path className="chart-grid" d={`M${M.left} ${y(t)} H${W - M.right}`} />
            <text className="chart-tick" x={M.left - 8} y={y(t) + 4} textAnchor="end">
              {t}
            </text>
          </g>
        ))}
        {bins.map((b, i) => (
          <g key={b.from} onPointerMove={tip.show(`${b.from === b.to ? `${points(b.from)}` : `${points(b.from)} to ${points(b.to)}`} points · ${b.count} of ${gaps.length} evals`)} onPointerLeave={tip.hide}>
            <rect className="chart-hit" x={M.left + i * slot} y={M.top} width={slot} height={H - M.top - M.bottom} />
            <rect className={b.to <= 0 ? "mem-kv" : "mem-weights"} x={M.left + i * slot + 1} y={y(b.count)} width={Math.max(1, slot - 2)} height={H - M.bottom - y(b.count)} />
          </g>
        ))}
        <path className="mem-limit" d={`M${zero} ${M.top - 6} V${H - M.bottom + 5}`} />
        <text className="chart-tick" x={M.left} y={H - M.bottom + 17}>
          {points(bins[0]!.from)}
        </text>
        {zero - M.left > 60 && W - M.right - zero > 60 ? (
          <text className="chart-tick" x={zero} y={H - M.bottom + 17} textAnchor="middle">
            tie
          </text>
        ) : null}
        <text className="chart-tick" x={W - M.right} y={H - M.bottom + 17} textAnchor="end">
          {points(bins.at(-1)!.to)}
        </text>
        <text className="viz-axis-label" x={M.left} y={H - 5}>
          SCORE OF {better} MINUS {worse}, IN POINTS
        </text>
      </svg>
      {tip.node}
    </div>
  );
}
