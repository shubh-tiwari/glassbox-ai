import * as React from "react";
import { arrival, RACE, RATE_STOPS, runFate, runOptimizer, settledAt, SLOPES, TRIAL, tryEverywhere, type OptimizerDesign, type OptimizerId, type OptimizerRun, type RateSchedule, type RunFate, type SlopeId } from "@glassbox/inference-core";
import { Segmented, Slider } from "../components/controls";
import { Lesson, type LessonStep } from "../components/Lesson";
import { useTooltip } from "../components/Tooltip";
import { PlayerBar, usePlayer } from "../components/motion";
import { VisualizerPage } from "../components/VisualizerPage";
import { EXERCISES } from "../practice-files";
import { OPTIMIZERS_STAGE } from "../study/optimizers";
import { go } from "../study/route";
import "./viz.css";
import "./optimizers.css";

const NAMES: Readonly<Record<OptimizerId, string>> = { sgd: "SGD", momentum: "Momentum", rmsprop: "RMSProp", adam: "Adam" };
const IDS = Object.keys(NAMES) as OptimizerId[];
const SLOPE_IDS = Object.keys(SLOPES) as SlopeId[];
const SCHEDULES: Readonly<Record<RateSchedule, string>> = { constant: "Constant", warmup: "Warm-up", cosine: "Cosine", warmupCosine: "Both" };

interface View extends OptimizerDesign {
  readonly slope: SlopeId;
}
const OPEN: View = { slope: "ravine", optimizer: "sgd", rate: 0.1, schedule: "constant", noise: 0, scale: 1 };
const SEED = 1;
const same = (a: View, b: View) => (Object.keys(OPEN) as (keyof View)[]).every((k) => a[k] === b[k]);
const pct = (x: number) => (x < 0.0005 ? "0%" : `${(x * 100).toFixed(x < 0.1 ? 1 : 0)}%`);
const num = (x: number) => (Math.abs(x) < 0.0005 ? "0" : Math.abs(x) >= 1e4 ? x.toExponential(0) : Math.abs(x) >= 100 ? x.toFixed(0) : x.toFixed(3)).replace("-", "−");
const FATES: Readonly<Record<RunFate, string>> = { there: "gets there and stays", bounces: "gets close, but keeps bouncing", slow: "still on the way", blewUp: "blows up" };

export function OptimizersPage({ tab }: { tab: string | null }) {
  const player = usePlayer(12);
  const [view, setView] = React.useState<View>(OPEN);
  const [seed, setSeed] = React.useState(SEED);
  const change = (patch: Partial<View>) => (player.finish(), setView((v) => ({ ...v, ...patch })));
  const slope = SLOPES[view.slope];

  const runs = React.useMemo(() => Object.fromEntries(IDS.map((optimizer) => [optimizer, runOptimizer(slope, { ...view, optimizer }, seed)])) as Record<OptimizerId, OptimizerRun>, [slope, view, seed]);
  const run = runs[view.optimizer];
  const everywhere = React.useMemo(() => tryEverywhere(view), [view.optimizer, view.rate, view.schedule]);
  // The first steps are the busiest, so the clock starts slowly.
  const at = RACE.steps * player.t ** 1.7;
  const fate = runFate(slope, run);
  const reached = arrival(slope, run);
  const left = settledAt(slope, run);

  const working = React.useMemo(() => RATE_STOPS.filter((rate) => runFate(slope, runOptimizer(slope, { ...view, rate }, seed)) === "there").length, [slope, view, seed]);

  const preset = (label: string, d: Partial<View>) => {
    const goal = { ...OPEN, ...d };
    return { label, run: () => (setView(goal), setSeed(SEED), player.show(0, 1)), on: same(view, goal) && seed === SEED };
  };

  const worst = (list: typeof everywhere) => (list.some((r) => r.blewUp) ? "blows up" : pct(Math.max(...list.map((r) => r.settled))));
  const good = (list: typeof everywhere) => list.every((r) => !r.blewUp && r.settled <= 0.01);
  const normal = everywhere.filter((r) => r.scale === 1);
  const scaled = everywhere.filter((r) => r.scale !== 1);
  const broken = everywhere.filter((r) => r.blewUp).length;
  const goals = [
    { text: "never blows up", now: broken ? `${broken} of ${everywhere.length} do` : "none do", ok: broken === 0 },
    { text: "ends within 1% on all four landscapes", now: worst(normal), ok: good(normal) },
    { text: "also with a loss 10 times smaller or larger", now: worst(scaled), ok: good(scaled) },
  ];

  const steps: LessonStep[] = [
    {
      title: "One rate for every direction",
      body: (
        <>
          <p>
            The gradient points uphill. <b>SGD</b> steps the other way: gradient × learning rate. The ravine is 40 times steeper across than along.
          </p>
          <p>A small rate crawls along the bottom. A large one jumps from wall to wall. Beyond a sharp limit, every jump lands higher than the last.</p>
        </>
      ),
      tries: [preset("Rate 0.02", { rate: 0.02 }), preset("Rate 0.1", {}), preset("Rate 0.15", { rate: 0.15 })],
      watch: "0.02 needs 148 steps, 0.1 only 30. At 0.15 it blows up. The limit is 2 ÷ steepness = 2 ÷ 18 = 0.11, so the steep direction sets the pace for the flat one.",
    },
    {
      title: "Remember where you were going",
      body: (
        <>
          <p>
            <b>Momentum</b> adds up past gradients, and lets old ones fade by 10% a step. Along the ravine they all agree, so it speeds up, to 10 times the step. Across it they cancel out.
          </p>
          <p>It also leaves a flat saddle sooner, where one gradient alone says almost nothing.</p>
        </>
      ),
      tries: [preset("Ravine, SGD", { rate: 0.01 }), preset("Ravine, momentum", { rate: 0.01, optimizer: "momentum" }), preset("Saddle, momentum", { rate: 0.01, slope: "saddle", optimizer: "momentum" })],
      watch: "At rate 0.01, SGD is not there after 200 steps. Momentum arrives at step 44, after swinging past. On the saddle it takes 80 steps, and SGD still has 17% of the way down to go.",
    },
    {
      title: "A step size for each weight",
      body: (
        <>
          <p>
            <b>Adam</b> also tracks how large each weight's gradients usually are, and divides by that. Steep or flat, a weight moves by about one learning rate.
          </p>
          <p>So the size of the loss stops mattering. In a real model, gradients differ widely between layers, and this is why one rate can serve them all.</p>
        </>
      ),
      tries: [preset("SGD, loss × 10", { scale: 10 }), preset("Adam, loss × 10", { scale: 10, optimizer: "adam" }), preset("Adam, loss × 0.1", { scale: 0.1, optimizer: "adam" })],
      watch: "With the loss times 10, SGD and momentum blow up at once. Adam takes exactly the same path as before: 40 steps. Compare the two weights under “One step up close”.",
    },
    {
      title: "Slow down to settle",
      body: (
        <>
          <p>A batch is only a sample, so its gradient is a little wrong. Near the lowest point that error is all that is left, and the steps never stop.</p>
          <p>
            Smaller steps bounce less but arrive later. A schedule gives you both: large steps first, then smaller and smaller. <b>Cosine</b> is the usual shape.
          </p>
        </>
      ),
      tries: [preset("Constant rate", { slope: "bowl", rate: 0.3, noise: 1 }), preset("Cosine", { slope: "bowl", rate: 0.3, noise: 1, schedule: "cosine" })],
      watch: "In the noisy bowl, SGD at a constant rate keeps bouncing about 2.7% above the bottom. With cosine decay it settles at 0.6%.",
    },
    {
      title: "Start gently",
      body: (
        <>
          <p>
            The first gradients are often the largest, and Adam's averages have seen almost nothing yet. A few steps of <b>warm-up</b> let the model leave the steep edge before the rate is at its highest.
          </p>
          <p>Large models usually train with both: a short warm-up, then a long decay.</p>
        </>
      ),
      tries: [preset("No warm-up", { slope: "curved" }), preset("Warm-up", { slope: "curved", schedule: "warmup" }), preset("Both", { slope: "curved", schedule: "warmupCosine" })],
      watch: "At rate 0.1, SGD is thrown out of the curved valley within 6 steps. With 20 steps of warm-up, the same rate arrives at step 34.",
    },
  ];

  return (
    <VisualizerPage
      route="optimizers"
      tab={tab}
      name="Optimizers and schedules"
      title="Same slope, four ways down."
      lede="The gradient says which way is down, not how far to go. Race four optimizers from the same spot, and find the rate at which each one falls off."
      code={{
        title: "Momentum, AdamW, clipping and a schedule, in NumPy",
        body: (
          <>
            <code>momentum_step</code> and <code>adamw_step</code> turn a gradient into a step, <code>clip</code> tames one that is too large, <code>learning_rate</code> gives warm-up and cosine decay, and <code>train</code> puts them together. This
            is the reference answer to the exercise in the Practice tab, so try that first if you want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.optimizers}
      questions={OPTIMIZERS_STAGE.questions}
      compute={OPTIMIZERS_STAGE.compute}
    >
      {(learning) => (
        <>
          <div className="lab" data-learning={learning ? "" : undefined}>
            <aside className="panel controls" aria-label="The race">
              <Segmented label="Optimizer to follow" value={view.optimizer} options={IDS.map((value) => ({ value, label: NAMES[value] }))} onChange={(optimizer) => change({ optimizer })} />
              <Slider label="Learning rate" value={RATE_STOPS.indexOf(view.rate)} min={0} max={RATE_STOPS.length - 1} display={String(view.rate)} onChange={(i) => change({ rate: RATE_STOPS[i]! })} />
              <Segmented label="Schedule" value={view.schedule} options={(Object.keys(SCHEDULES) as RateSchedule[]).map((value) => ({ value, label: SCHEDULES[value] }))} onChange={(schedule) => change({ schedule })} />
              <Segmented label="Landscape" value={view.slope} options={SLOPE_IDS.map((value) => ({ value, label: SLOPES[value].name.split(" ").at(-1)!.replace(/^./, (c) => c.toUpperCase()), title: SLOPES[value].name }))} onChange={(slope) => change({ slope })} />
              <Segmented label="Noise from small batches" value={view.noise} options={[0, 1, 2].map((value) => ({ value, label: ["None", "Some", "A lot"][value]! }))} onChange={(noise) => change({ noise })} />
              <Segmented label="Multiply the loss by" value={view.scale} options={TRIAL.scales.map((value) => ({ value, label: String(value) }))} onChange={(scale) => change({ scale })} />
              <div className="tries">
                <button type="button" className="try" disabled={view.noise === 0} onClick={() => (setSeed((s) => s + 1), player.show(0, 1))}>
                  New noise
                </button>
                <button type="button" className="try" onClick={() => (setView(OPEN), setSeed(SEED), player.show(0, 1))}>
                  Reset
                </button>
              </div>
            </aside>

            <section className="viz-main" aria-label="The race down the slope">
              <PlayerBar player={player} label="Race">
                Step <b>{Math.min(Math.floor(at), run.steps.length)}</b> of {RACE.steps} · {NAMES[view.optimizer]}{" "}
                {run.blewUp && at >= run.steps.length ? (
                  <b>blew up</b>
                ) : (
                  <>
                    has <b>{pct(share(view.slope, run, Math.floor(at)))}</b> of the height left
                  </>
                )}
              </PlayerBar>
              <MapFigure view={view} runs={runs} at={at} />
              <div className="viz-pair">
                <RateChart run={run} view={view} at={at} />
                <StepFigure run={run} view={view} at={at} />
              </div>
              <dl className="viz-stats">
                <div data-status={fate === "there" ? undefined : "bad"}>
                  <dt>{NAMES[view.optimizer]} at {view.rate}</dt>
                  <dd>
                    {run.blewUp ? "Blows up" : fate === "there" ? "Gets there" : fate === "bounces" ? "Bounces" : "Too slow"}
                    <small>{run.blewUp ? `off the map for good at step ${run.steps.length}` : FATES[fate]}</small>
                  </dd>
                </div>
                <div>
                  <dt>Steps needed</dt>
                  <dd>
                    {(fate === "there" && reached) || "—"}
                    <small>to stay within 1% of the starting height</small>
                  </dd>
                </div>
                <div>
                  <dt>Height left at the end</dt>
                  <dd>
                    {run.blewUp ? "—" : pct(left)}
                    <small>mean of the last 20 steps</small>
                  </dd>
                </div>
                <div>
                  <dt>Rates that work here</dt>
                  <dd>
                    {working} of {RATE_STOPS.length}
                    <small>for {NAMES[view.optimizer]}, from the table below</small>
                  </dd>
                </div>
              </dl>
              <SweepFigure view={view} slope={view.slope} seed={seed} onPick={(optimizer, rate) => change({ optimizer, rate })} />
            </section>

            {learning ? <Lesson label="Lesson: optimizers and schedules" steps={steps} onClose={() => go("optimizers")} /> : null}
          </div>
          <div className="below">
            <section className="panel" aria-labelledby="opt-goals">
              <h2 id="opt-goals">
                One setting for everything: {goals.filter((g) => g.ok).length} of {goals.length} goals met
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
              <table className="viz-table opt-table" data-plain="">
                <thead>
                  <tr>
                    <th scope="col">Height left</th>
                    {TRIAL.scales.map((s) => (
                      <th key={s} scope="col">
                        loss × {s}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {SLOPE_IDS.map((id) => (
                    <tr key={id}>
                      <th scope="row">{SLOPES[id].name}</th>
                      {everywhere
                        .filter((r) => r.slope === id)
                        .map((r) => (
                          <td key={r.scale}>
                            <span className="opt-result" data-bad={r.blewUp || r.settled > 0.01 ? "" : undefined}>
                              {r.blewUp ? "blows up" : pct(r.settled)}
                            </span>
                          </td>
                        ))}
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="viz-axis-text">Your optimizer, rate and schedule are always tested on all 12 cases, with some noise, {TRIAL.seeds} times each.</p>
            </section>
            <section className="panel" aria-labelledby="opt-paper">
              <h2 id="opt-paper">
                On paper <span className="tag">calculated</span>
              </h2>
              <dl className="viz-facts">
                <dt>SGD</dt>
                <dd>step = rate × gradient</dd>
                <dt>momentum</dt>
                <dd>
                  sum = 0.9 × sum + gradient. If all gradients agree it grows to 1 ÷ (1 − 0.9) = <b>10 gradients</b>
                </dd>
                <dt>Adam</dt>
                <dd>step = rate × mean gradient ÷ typical size of the gradient</dd>
                <dt>limit</dt>
                <dd>
                  SGD blows up when the rate passes 2 ÷ (steepness × loss scale). In the ravine: 2 ÷ (18 × {view.scale}) = <b>{num(2 / (18 * view.scale))}</b>
                </dd>
                <dt>memory</dt>
                <dd>
                  Adam stores two extra numbers per weight. For 7 billion weights in 32 bits: 7 × 2 × 4 = <b>56 GB</b>
                </dd>
                <dt>simplified</dt>
                <dd>Two weights instead of billions, and the noise is random numbers. The four rules are the real ones; Adam here uses 0.9 and 0.99, for a run this short</dd>
              </dl>
            </section>
          </div>
        </>
      )}
    </VisualizerPage>
  );
}

/** Height above the lowest point, as a share of the start. */
function share(id: SlopeId, run: OptimizerRun, step: number): number {
  const slope = SLOPES[id];
  const low = slope.height(...slope.goal);
  return Math.max(0, (run.heights[Math.min(step, run.heights.length - 1)]! - low) / (run.heights[0]! - low));
}

/* ── The landscape from above, and the height over time ──────────────── */

const [MAP_W, MAP_H] = [468, 340];
const LEVELS = [0.004, 0.02, 0.06, 0.14, 0.28, 0.5, 0.8, 1.2, 1.8, 2.8, 4.5];

/** Lines of equal height, by marching squares. */
function contours(id: SlopeId): string[] {
  const { height, goal, start, view } = SLOPES[id];
  const [nx, ny] = [104, 76];
  const low = height(...goal);
  const top = height(...start) - low;
  const value = Array.from({ length: ny + 1 }, (_, j) => Array.from({ length: nx + 1 }, (_, i) => (height(view[0] + ((view[1] - view[0]) * i) / nx, view[3] - ((view[3] - view[2]) * j) / ny) - low) / top));
  const [cw, ch] = [MAP_W / nx, MAP_H / ny];
  return LEVELS.map((level) => {
    let d = "";
    for (let j = 0; j < ny; j++)
      for (let i = 0; i < nx; i++) {
        const corner = [value[j]![i]!, value[j]![i + 1]!, value[j + 1]![i + 1]!, value[j + 1]![i]!];
        const places: string[] = [];
        for (let k = 0; k < 4; k++) {
          const [a, b] = [corner[k]!, corner[(k + 1) % 4]!];
          if (a > level === b > level) continue;
          const f = (level - a) / (b - a);
          const [x, y] = [[i + f, j], [i + 1, j + f], [i + 1 - f, j + 1], [i, j + 1 - f]][k]!;
          places.push(`${(x! * cw).toFixed(1)} ${(y! * ch).toFixed(1)}`);
        }
        for (let k = 0; k + 1 < places.length; k += 2) d += `M${places[k]}L${places[k + 1]}`;
      }
    return d;
  });
}

function MapFigure({ view, runs, at }: { view: View; runs: Record<OptimizerId, OptimizerRun>; at: number }) {
  const tip = useTooltip();
  const slope = SLOPES[view.slope];
  const lines = React.useMemo(() => contours(view.slope), [view.slope]);
  const clip = React.useId();
  const [x0, x1, y0, y1] = slope.view;
  const place = ([x, y]: readonly [number, number]) => [((x - x0) / (x1 - x0)) * MAP_W, ((y1 - y) / (y1 - y0)) * MAP_H] as const;
  const inside = ([x, y]: readonly [number, number]) => x > x0 && x < x1 && y > y0 && y < y1;
  // The followed one is drawn last, on top.
  const order = [...IDS.filter((id) => id !== view.optimizer), view.optimizer];

  const L = { left: 526, right: 756, top: 26, bottom: 306 };
  const sx = (s: number) => L.left + (s / RACE.steps) * (L.right - L.left);
  const sy = (v: number) => L.top + ((1 - Math.log10(Math.min(10, Math.max(1e-4, v)))) / 5) * (L.bottom - L.top);
  const goals = view.slope === "saddle" ? [slope.goal, [slope.goal[0], -slope.goal[1]] as const] : [slope.goal];
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">
        {slope.name}, seen from above <span className="tag">simulated</span>
      </h2>
      <ul className="viz-legend">
        {IDS.map((id) => (
          <li key={id} data-opt={id}>
            {NAMES[id]}
            {runs[id].blewUp && at >= runs[id].steps.length ? ": blew up" : ""}
          </li>
        ))}
      </ul>
      <svg viewBox="-1 -1 764 344" role="img" aria-label={`${slope.name}. ${IDS.map((id) => `${NAMES[id]} ${FATES[runFate(slope, runs[id])]}`).join(". ")}.`}>
        <clipPath id={clip}>
          <rect width={MAP_W} height={MAP_H} />
        </clipPath>
        <rect className="opt-map" width={MAP_W} height={MAP_H} />
        {lines.map((d, i) => (
          <path key={i} className="opt-contour" d={d} style={{ opacity: 0.95 - i * 0.065 }} />
        ))}
        {goals.map((g) => {
          const [x, y] = place(g);
          return <path key={g[1]} className="opt-goal" d={`M${x - 6} ${y}h12M${x} ${y - 6}v12`} />;
        })}
        <g clipPath={`url(#${clip})`}>
          {order.map((id) => {
            const { points, blewUp } = runs[id];
            const n = Math.min(Math.floor(at), points.length - 1);
            const f = at - Math.floor(at);
            const [a, b] = [points[n]!, points[Math.min(n + 1, points.length - 1)]!];
            const here = [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f] as const;
            const seen = [...points.slice(0, n + 1), here].map(place);
            const gone = blewUp && n >= points.length - 1;
            const lastIn = gone ? place(points.findLast(inside) ?? points[0]!) : null;
            const [cx, cy] = place(here);
            return (
              <g key={id} className="opt-run" data-opt={id} data-on={id === view.optimizer ? "" : undefined} onPointerMove={tip.show(`${NAMES[id]}: ${FATES[runFate(slope, runs[id])]}`)} onPointerLeave={tip.hide}>
                <path d={seen.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)} ${y.toFixed(1)}`).join("")} />
                {id === view.optimizer ? seen.slice(0, -1).map(([x, y], i) => <circle key={i} className="opt-stop" cx={x} cy={y} r={2.2} />) : null}
                {lastIn ? <path className="opt-lost" d={`M${lastIn[0] - 6} ${lastIn[1] - 6}l12 12m0 -12l-12 12`} /> : <circle className="opt-ball" cx={cx} cy={cy} r={id === view.optimizer ? 8 : 6} />}
              </g>
            );
          })}
        </g>
        <text className="chart-ref-text opt-label" x={place(slope.start)[0]} y={place(slope.start)[1] - 14} textAnchor="middle">
          start
        </text>

        <text className="chart-ref-text" x={L.left} y={10}>
          height left
        </text>
        {[1, 0, -1, -2, -3, -4].map((e) => (
          <g key={e}>
            <path className="chart-grid" d={`M${L.left} ${sy(10 ** e)}H${L.right}`} />
            <text className="chart-tick" x={L.left - 6} y={sy(10 ** e) + 4} textAnchor="end">
              {e === 1 ? "10×" : `${100 * 10 ** e}%`}
            </text>
          </g>
        ))}
        <path className="chart-ref" d={`M${L.left} ${sy(0.01)}H${L.right}`} />
        {[0, 100, 200].map((s) => (
          <text key={s} className="chart-tick" x={sx(s)} y={L.bottom + 18} textAnchor={s === 200 ? "end" : s ? "middle" : "start"}>
            {s}
          </text>
        ))}
        <text className="chart-tick" x={(L.left + L.right) / 2} y={L.bottom + 34} textAnchor="middle">
          steps
        </text>
        {order.map((id) => {
          const n = Math.min(Math.floor(at), runs[id].heights.length - 1);
          return (
            <g key={id} className="opt-run" data-opt={id} data-on={id === view.optimizer ? "" : undefined} onPointerMove={tip.show(`${NAMES[id]}: ${pct(share(view.slope, runs[id], n))} left at step ${n}`)} onPointerLeave={tip.hide}>
              <path d={Array.from({ length: n + 1 }, (_, i) => `${i ? "L" : "M"}${sx(i).toFixed(1)} ${sy(share(view.slope, runs[id], i)).toFixed(1)}`).join("")} />
            </g>
          );
        })}
      </svg>
      <p className="viz-axis-text" data-steady="">
        All four start at the same spot and use the same learning rate. Each dot is one step of {NAMES[view.optimizer]}. Right: how much of the starting height is left; below the dashed line counts as arrived.
      </p>
      {tip.node}
    </div>
  );
}

/* ── The learning rate during the run ────────────────────────────────── */

function RateChart({ run, view, at }: { run: OptimizerRun; view: View; at: number }) {
  const [W, H] = [370, 190];
  const M = { left: 48, right: 12, top: 14, bottom: 30 };
  const x = (s: number) => M.left + (s / RACE.steps) * (W - M.left - M.right);
  const y = (v: number) => H - M.bottom - (v / view.rate) * (H - M.top - M.bottom);
  // A run that blew up is cut short, so the planned rates come from a calm one.
  const rates = React.useMemo(() => runOptimizer(SLOPES.bowl, { ...view, optimizer: "adam", noise: 0, scale: 1 }).rates, [view]);
  const now = Math.min(rates.length, Math.max(1, Math.ceil(at)));
  const over = run.blewUp && at >= run.steps.length;
  return (
    <div className="viz-figure">
      <h2 className="viz-figure-title">The learning rate over time</h2>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Schedule: ${SCHEDULES[view.schedule]}. The highest rate is ${view.rate}.`}>
        {[0, 0.5, 1].map((f) => (
          <g key={f}>
            <path className="chart-grid" d={`M${M.left} ${y(f * view.rate)}H${W - M.right}`} />
            <text className="chart-tick" x={M.left - 6} y={y(f * view.rate) + 4} textAnchor="end">
              {Number((f * view.rate).toPrecision(2))}
            </text>
          </g>
        ))}
        {[0, 50, 100, 150, 200].map((s) => (
          <text key={s} className="chart-tick" x={x(s)} y={H - 10} textAnchor={s === 200 ? "end" : "middle"}>
            {s}
          </text>
        ))}
        <path className="chart-line" data-series="1" d={rates.map((r, i) => `${i ? "L" : "M"}${x(i + 1).toFixed(1)} ${y(r).toFixed(1)}`).join("")} />
        <circle className="chart-dot" data-series="1" cx={x(now)} cy={y(rates[now - 1]!)} r={5} />
      </svg>
      <p className="viz-axis-text" data-steady="">
        {over ? "The run is over: the numbers grew without end." : <>Step {now}: rate {Number(rates[now - 1]!.toPrecision(3))}</>}
      </p>
    </div>
  );
}

/* ── One step, weight by weight ──────────────────────────────────────── */

function StepFigure({ run, view, at }: { run: OptimizerRun; view: View; at: number }) {
  // At the end hardly anything moves, so the finished picture shows the first step.
  const over = at >= Math.min(RACE.steps, run.steps.length);
  const step = over ? 1 : Math.max(1, Math.ceil(at));
  const [a, b] = run.steps[step - 1]!;
  const bars = (key: "gradient" | "move") => {
    const top = Math.max(Math.abs(a[key]), Math.abs(b[key]), 1e-12);
    return [a, b].map((w) => (
      <td key={w === a ? 0 : 1}>
        {num(w[key])}
        <span className="opt-bar">
          <i data-key={key} style={{ width: `${(Math.abs(w[key]) / top) * 100}%` }} />
        </span>
      </td>
    ));
  };
  const plain = (key: "mean" | "size") => [a, b].map((w, i) => <td key={i}>{w[key] === null ? "not kept" : num(w[key])}</td>);
  return (
    <div className="viz-figure">
      <h2 className="viz-figure-title">
        One step up close: {NAMES[view.optimizer]}, step {step}
      </h2>
      <table className="viz-table opt-step" data-plain="">
        <thead>
          <tr>
            <th scope="col">
              per weight
            </th>
            <th scope="col">weight 1 (↔)</th>
            <th scope="col">weight 2 (↕)</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <th scope="row">gradient</th>
            {bars("gradient")}
          </tr>
          <tr>
            <th scope="row">{view.optimizer === "momentum" ? "sum so far" : "mean so far"}</th>
            {plain("mean")}
          </tr>
          <tr>
            <th scope="row">typical size</th>
            {plain("size")}
          </tr>
          <tr>
            <th scope="row">it moves by</th>
            {bars("move")}
          </tr>
        </tbody>
      </table>
      <p className="viz-axis-text" data-steady="">
        {over ? "The first step, now that the run is over. " : ""}Bars compare the two weights with each other.
      </p>
    </div>
  );
}

/* ── Every learning rate at once ─────────────────────────────────────── */

function SweepFigure({ view, slope, seed, onPick }: { view: View; slope: SlopeId; seed: number; onPick: (optimizer: OptimizerId, rate: number) => void }) {
  const tip = useTooltip();
  const { schedule, noise, scale } = view;
  const rows = React.useMemo(
    () =>
      IDS.map((optimizer) => ({
        optimizer,
        cells: RATE_STOPS.map((rate) => {
          const run = runOptimizer(SLOPES[slope], { optimizer, rate, schedule, noise, scale }, seed);
          return { rate, fate: runFate(SLOPES[slope], run), steps: arrival(SLOPES[slope], run) };
        }),
      })),
    [slope, schedule, noise, scale, seed],
  );
  const LEFT = 92;
  const cell = (762 - LEFT) / RATE_STOPS.length;
  const ROW = 34;
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">Which learning rates work here?</h2>
      <ul className="viz-legend">
        <li data-fate="there">gets there, and after how many steps</li>
        <li data-fate="slow">too slow</li>
        <li data-fate="bounces">keeps bouncing</li>
        <li data-fate="blewUp">blows up</li>
      </ul>
      <svg viewBox="0 0 764 172" role="group" aria-label="Every optimizer with every learning rate">
        {rows.map(({ optimizer, cells }, j) => (
          <g key={optimizer}>
            <text className="opt-name" x={0} y={j * ROW + 21} data-on={optimizer === view.optimizer ? "" : undefined}>
              {NAMES[optimizer]}
            </text>
            {cells.map(({ rate, fate, steps }, i) => {
              const on = optimizer === view.optimizer && rate === view.rate;
              const text = `${NAMES[optimizer]} at ${rate}: ${FATES[fate]}${steps && fate === "there" ? `, ${steps} steps` : ""}`;
              return (
                <g
                  key={rate}
                  className="opt-cell"
                  data-fate={fate}
                  data-on={on ? "" : undefined}
                  role="button"
                  tabIndex={on ? 0 : -1}
                  aria-pressed={on}
                  aria-label={text}
                  onClick={() => onPick(optimizer, rate)}
                  onKeyDown={(e) => {
                    const move = { ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowUp: [-1, 0], ArrowDown: [1, 0] }[e.key];
                    if (!move) return;
                    e.preventDefault();
                    const [r, c] = [Math.min(IDS.length - 1, Math.max(0, j + move[0]!)), Math.min(RATE_STOPS.length - 1, Math.max(0, i + move[1]!))];
                    onPick(IDS[r]!, RATE_STOPS[c]!);
                    (e.currentTarget.ownerSVGElement!.querySelectorAll(".opt-cell")[r * RATE_STOPS.length + c] as SVGGElement).focus();
                  }}
                  onPointerMove={tip.show(text)}
                  onPointerLeave={tip.hide}
                >
                  <rect x={LEFT + i * cell + 1} y={j * ROW + 3} width={cell - 2} height={ROW - 6} />
                  <text x={LEFT + (i + 0.5) * cell} y={j * ROW + 21} textAnchor="middle">
                    {fate === "there" ? (steps ?? "✓") : fate === "blewUp" ? "✗" : ""}
                  </text>
                </g>
              );
            })}
          </g>
        ))}
        {RATE_STOPS.map((rate, i) => (
          <text key={rate} className="chart-tick" x={LEFT + (i + 0.5) * cell} y={4 * ROW + 16} textAnchor="middle">
            {String(rate).replace(/^0/, "")}
          </text>
        ))}
        <text className="chart-tick" x={0} y={4 * ROW + 16}>
          learning rate
        </text>
      </svg>
      <p className="viz-axis-text">Click a cell to try it, or use the arrow keys. Change the loss scale and see which rows stay put.</p>
      {tip.node}
    </div>
  );
}
