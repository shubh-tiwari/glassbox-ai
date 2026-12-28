import * as React from "react";
import { bestSize, CHALLENGE, CHALLENGE_WORLD, CHINCHILLA, judgePlan, lawLoss, lossOn, runScaling, TEST_LEVELS, tokensFor, tokensToReach, trainDollars, worthOf, writeDollars, type ScalingLaw, type ScalingPlan, type ScalingResult, type ScalingWorld } from "@glassbox/inference-core";
import { Segmented, Slider } from "../components/controls";
import { Lesson, type LessonStep } from "../components/Lesson";
import { useTooltip } from "../components/Tooltip";
import { PlayerBar, usePlayer } from "../components/motion";
import { VisualizerPage } from "../components/VisualizerPage";
import { EXERCISES } from "../practice-files";
import { SCALING_STAGE } from "../study/scaling";
import { go } from "../study/route";
import "./viz.css";
import "./scaling.css";

/* ── Choices ─────────────────────────────────────────────────────────── */

const BUDGETS = [1e22, 2e22, 3e22, 5e22, 1e23, 2e23, 3e23, 5e23, 1e24, 2e24, 3e24, 5e24, 1e25];
const SIZES = [1, 2, 3, 5, 7, 10, 15, 20, 25, 30, 40, 50, 70, 100, 150, 200, 280].map((b) => b * 1e9);
const LARGEST = [19, 19.5, 20, 20.5, 21, 21.5, 22];
const TEXTS = [1e12, 2e12, 1e13, Infinity];
const TRAFFIC = [0, 1e12, 1e13, 1e14];

interface View extends ScalingPlan, ScalingWorld {}
const OPEN: View = { budget: 1e23, size: 280e9, tests: 12, largest: 1e19, ...CHALLENGE_WORLD };
const same = (a: View, b: View) => (Object.keys(OPEN) as (keyof View)[]).every((k) => a[k] === b[k]);

/* ── Numbers as words ────────────────────────────────────────────────── */

const SUP: Record<string, string> = { "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹", "-": "⁻" };
function sci(x: number): string {
  const e = Math.floor(Math.log10(x) + 1e-9);
  const m = x / 10 ** e;
  const power = `10${String(e).replace(/./g, (c) => SUP[c] ?? c)}`;
  return Math.abs(m - 1) < 0.005 ? power : `${m.toFixed(m < 9.95 && Math.abs(m - Math.round(m)) > 0.05 ? 1 : 0)} × ${power}`;
}
const unit = (x: number, digits = 1) => {
  for (const [v, s] of [[1e12, "T"], [1e9, "B"], [1e6, "M"], [1e3, "k"]] as const)
    if (x >= v) {
      const n = x / v;
      return `${n >= 100 || Number.isInteger(n) ? n.toFixed(0) : n.toFixed(n >= 10 ? 0 : digits)}${s}`;
    }
  return x.toFixed(0);
};
const money = (x: number) => (!Number.isFinite(x) ? "never" : x >= 1e6 ? `$${(x / 1e6).toFixed(x >= 1e8 ? 0 : 2)}M` : x >= 1e3 ? `$${(x / 1e3).toFixed(x >= 1e4 ? 0 : 1)}k` : `$${x.toFixed(0)}`);
const loss = (x: number) => x.toFixed(3);
const textName = (t: number) => (Number.isFinite(t) ? `${unit(t)} tokens` : "no limit");

/* ── The page ────────────────────────────────────────────────────────── */

const SEED = 1;
const TEST_END = 0.38;
const FIT_END = 0.48;

export function ScalingPage({ tab }: { tab: string | null }) {
  const player = usePlayer(13);
  const [view, setView] = React.useState<View>(OPEN);
  const [seed, setSeed] = React.useState(SEED);
  const change = (patch: Partial<View>) => (player.finish(), setView((v) => ({ ...v, ...patch })));
  const preset = (label: string, patch: Partial<View>) => {
    const next = { ...OPEN, ...patch };
    return { label, run: () => (setView(next), setSeed(SEED), player.show(0, 1)), on: same(view, next) && seed === SEED };
  };

  const result = React.useMemo(() => runScaling(view, view, seed), [view, seed]);
  const verdict = React.useMemo(() => judgePlan(view), [view.budget, view.size, view.tests, view.largest]);
  const t = player.t;
  const shown = Math.min(view.tests, Math.floor((view.tests * t) / TEST_END));
  const fitIn = Math.max(0, Math.min(1, (t - TEST_END) / (FIT_END - TEST_END)));
  const sweep = Math.max(0, Math.min(1, (t - FIT_END) / (1 - FIT_END)));
  const probe = 10 ** (9 + (Math.log10(view.size) - 9) * (1 - (1 - sweep) ** 2));
  const done = t >= 1;
  const perParameter = result.tokens / view.size;

  const goals = [
    { text: `the big run reaches a loss of ${CHALLENGE.loss}`, now: loss(verdict.loss), ok: verdict.loss <= CHALLENGE.loss },
    { text: `at most ${money(CHALLENGE.dollars)} over its life, writing ${unit(CHALLENGE_WORLD.traffic)} tokens`, now: money(verdict.dollars), ok: verdict.dollars <= CHALLENGE.dollars },
    { text: `the fit misses the real loss by at most ${CHALLENGE.miss}, with any of 6 sets of test runs`, now: verdict.miss.toFixed(3), ok: verdict.miss <= CHALLENGE.miss },
    { text: "test runs use at most 1% of the big run's budget", now: `${(verdict.testShare * 100).toFixed(2)}%`, ok: verdict.testShare <= CHALLENGE.testShare },
  ];

  const steps: LessonStep[] = [
    {
      title: "Size or data?",
      body: (
        <>
          <p>
            Training costs about <b>6 operations per parameter for every token read</b>. So a budget fixes the product of model size and tokens: a bigger model reads less.
          </p>
          <p>Too big, and the model never sees enough text to use its size. Too small, and extra text no longer helps. Between them is a best split.</p>
        </>
      ),
      tries: [preset("280B, like Gopher", { budget: 5e23, size: 280e9, text: Infinity }), preset("70B, like Chinchilla", { budget: 5e23, size: 70e9, text: Infinity }), preset("7B", { budget: 5e23, size: 7e9, text: Infinity })],
      watch: "Same budget, three sizes. 280B ends at 2.000, 70B at 1.978, 7B at 2.033. The best split is near 20 tokens per parameter.",
    },
    {
      title: "More budget, grow both",
      body: (
        <>
          <p>Ten times the budget does not go to a ten times bigger model. The best size grows by about 3.3, and the tokens by about 3.1: both get half of each step.</p>
          <p>The dashed line on the map passes through the best split of every budget.</p>
        </>
      ),
      tries: [preset("10²² operations", { budget: 1e22, size: 10e9, text: Infinity }), preset("10²⁴ operations", { budget: 1e24, size: 100e9, text: Infinity })],
      watch: "A hundred times the budget: the best size goes from about 9B to 96B, and the loss from 2.141 to 1.960.",
    },
    {
      title: "Small runs first",
      body: (
        <>
          <p>Nobody knows the law before training. So you train a few dozen small models of several sizes, fit the five numbers of the law to their losses, and only then decide on the big run.</p>
          <p>Each small run lands a little off, and the big run is a thousand times larger. A small error in the fit grows on the way there.</p>
        </>
      ),
      tries: [preset("12 runs", { budget: 5e23, size: 70e9, tests: 12, largest: 1e19 }), preset("48 runs", { budget: 5e23, size: 70e9, tests: 48, largest: 10 ** 20.5 })],
      watch: "Compare the orange guess with the real loss once the run is done, and the miss in the goals: 0.030 at worst with 12 runs, 0.015 with 48.",
    },
    {
      title: "Someone pays to run it",
      body: (
        <>
          <p>The best split only counts the cost of training. Every token the model writes later costs 2 operations per parameter, for as long as it is in use.</p>
          <p>With a lot of traffic, a smaller model trained on far more text is cheaper over its life, even though it needs more operations to reach the same loss.</p>
        </>
      ),
      tries: [preset("No traffic", { budget: 5e23, size: 70e9, tests: 48, largest: 10 ** 20.5, traffic: 0 }), preset("10¹⁴ tokens written", { budget: 5e23, size: 70e9, tests: 48, largest: 10 ** 20.5, traffic: 1e14 })],
      watch: "Look at “Same loss, whole life”. Without traffic the cheapest size is 70B. With 10¹⁴ tokens written it is 20B, trained far past 20 tokens per parameter.",
    },
    {
      title: "There is only so much text",
      body: (
        <>
          <p>A small model trained long needs a lot of tokens. When the text runs out, it reads the same text again.</p>
          <p>A few passes are almost as good as new text. After about 16, more passes add almost nothing, and the budget is better spent on size.</p>
        </>
      ),
      tries: [preset("30B, no limit", { budget: 1e25, size: 30e9, text: Infinity }), preset("30B, 1T of text", { budget: 1e25, size: 30e9, text: 1e12 }), preset("100B, 1T of text", { budget: 1e25, size: 100e9, text: 1e12 })],
      watch: "With no limit, 30B reaches 1.946. With 1T tokens it reads the same text 56 times and stops at 1.957. 100B needs 17 passes and reaches 1.925.",
    },
  ];

  const phase = done
    ? `Big run done: loss ${loss(result.loss)}, the fit said ${loss(result.predicted)}`
    : shown < view.tests
      ? `Test run ${shown + 1} of ${view.tests}`
      : t < FIT_END
        ? "Fitting the law to the test runs"
        : `Trying sizes on the budget: ${unit(probe)} parameters, loss ${loss(lossOn(view.budget, probe, view.text))}`;

  return (
    <VisualizerPage
      route="scaling-laws"
      tab={tab}
      name="Scaling laws"
      title="Spend it before you have it."
      lede="A big training run costs millions and runs once. Fit a law to small runs, choose how big the model should be and how much it should read, and see who pays later."
      code={{
        title: "Fitting and using a scaling law, in NumPy",
        body: (
          <>
            <code>loss</code> is the law, <code>best_split</code> divides a budget, <code>fit</code> finds the law from small runs, <code>worth</code> prices repeated text, and <code>cheapest_size</code> adds the cost of running the model. This is the
            reference answer to the exercise in the Practice tab, so try that first if you want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.scalingLaws}
      questions={SCALING_STAGE.questions}
      compute={SCALING_STAGE.compute}
    >
      {(learning) => (
        <>
          <div className="lab" data-learning={learning ? "" : undefined}>
            <aside className="panel controls" aria-label="The plan">
              <Slider label="Budget for the big run" value={BUDGETS.indexOf(view.budget)} min={0} max={BUDGETS.length - 1} display={sci(view.budget)} onChange={(i) => change({ budget: BUDGETS[i]! })} hint={`Operations. About ${money(trainDollars(view.budget))} at the assumed price.`} />
              <Slider label="Model size" value={SIZES.indexOf(view.size)} min={0} max={SIZES.length - 1} display={`${unit(view.size)} parameters`} onChange={(i) => change({ size: SIZES[i]! })} hint={`It reads ${unit(result.tokens)} tokens.`} />
              <Segmented label="Test runs" value={view.tests} options={[12, 24, 48].map((n) => ({ value: n, label: String(n) }))} onChange={(tests) => change({ tests })} />
              <Slider label="Largest test run" value={LARGEST.indexOf(Math.log10(view.largest))} min={0} max={LARGEST.length - 1} display={sci(view.largest)} onChange={(i) => change({ largest: 10 ** LARGEST[i]! })} hint={`All of them together: ${money(result.dollars.tests)}.`} />
              <Segmented label="Different text there is" value={view.text} options={TEXTS.map((v) => ({ value: v, label: Number.isFinite(v) ? unit(v) : "No limit" }))} onChange={(text) => change({ text })} />
              <Segmented label="Tokens it writes in its life" value={view.traffic} options={TRAFFIC.map((v) => ({ value: v, label: v ? sci(v) : "None" }))} onChange={(traffic) => change({ traffic })} />
              <div className="tries">
                <button type="button" className="try" onClick={() => (setSeed((s) => s + 1), player.show(0, 1))}>
                  New test runs
                </button>
                <button type="button" className="try" onClick={() => (setView(OPEN), setSeed(SEED), player.show(0, 1))}>
                  Reset
                </button>
              </div>
            </aside>

            <section className="viz-main" aria-label="Planning a training run">
              <PlayerBar player={player} label="The plan">
                {phase}
              </PlayerBar>
              <MapFigure view={view} probe={probe} sweep={sweep} />
              <FitFigure view={view} result={result} shown={shown} fitIn={fitIn} done={done} />
              <dl className="viz-stats">
                <div>
                  <dt>Loss of the big run</dt>
                  <dd>
                    {loss(result.loss)}
                    <small>the fit said {loss(result.predicted)}</small>
                  </dd>
                </div>
                <div>
                  <dt>Tokens per parameter</dt>
                  <dd>
                    {perParameter >= 100 ? perParameter.toFixed(0) : perParameter.toFixed(1)}
                    <small>{Number.isFinite(view.text) ? `${result.passes < 0.95 ? "less than one pass" : `${result.passes.toFixed(1)} passes`} over the text` : "all of it new text"}</small>
                  </dd>
                </div>
                <div>
                  <dt>Cost of training</dt>
                  <dd>
                    {money(result.dollars.training + result.dollars.tests)}
                    <small>test runs: {result.testShare < 1e-4 ? "under 0.01%" : `${(result.testShare * 100).toFixed(2)}%`} of the budget</small>
                  </dd>
                </div>
                <div>
                  <dt>Cost over its life</dt>
                  <dd>
                    {money(result.dollars.total)}
                    <small>{view.traffic ? `writing ${sci(view.traffic)} tokens: ${money(result.dollars.writing)}` : "it is never used"}</small>
                  </dd>
                </div>
              </dl>
              <div className="viz-pair">
                <LifeFigure view={view} target={result.loss} />
                <GrowthFigure view={view} fitted={result.law} />
              </div>
            </section>

            {learning ? <Lesson label="Lesson: scaling laws" steps={steps} onClose={() => go("scaling-laws")} /> : null}
          </div>
          <div className="below">
            <section className="panel" aria-labelledby="sl-goals">
              <h2 id="sl-goals">
                A plan you can defend: {goals.filter((g) => g.ok).length} of {goals.length} goals met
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
              <p className="viz-axis-text">Always judged with {textName(CHALLENGE_WORLD.text)} of text and {sci(CHALLENGE_WORLD.traffic)} tokens written, whatever is on screen. Once it passes, set the traffic to none: which size is cheapest then?</p>
            </section>
            <section className="panel" aria-labelledby="sl-paper">
              <h2 id="sl-paper">
                On paper <span className="tag">calculated</span>
              </h2>
              <dl className="viz-facts">
                <dt>the law</dt>
                <dd>
                  loss = {CHINCHILLA.floor.toFixed(2)} + {CHINCHILLA.a.toFixed(0)} ÷ N<sup>{CHINCHILLA.alpha.toFixed(2)}</sup> + {CHINCHILLA.b.toFixed(0)} ÷ D<sup>{CHINCHILLA.beta.toFixed(2)}</sup>. A published fit to the Chinchilla runs (Besiroglu et al. 2024). Here it plays nature: nothing is
                  trained
                </dd>
                <dt>the floor</dt>
                <dd>{CHINCHILLA.floor.toFixed(2)} is the loss no size and no amount of text can beat: language itself is that unpredictable</dd>
                <dt>history</dt>
                <dd>
                  Gopher: 280B × 300B tokens × 6 = <b>{sci(6 * 280e9 * 300e9)}</b>. Chinchilla: 70B × 1.4T × 6 = <b>{sci(6 * 70e9 * 1.4e12)}</b>, about the same budget and a better model
                </dd>
                <dt>on purpose</dt>
                <dd>Llama 3 8B read 15T tokens, about 1,900 per parameter. Far past the best split, because a small model is cheap to run</dd>
                <dt>repeats</dt>
                <dd>Text read 4 times is worth {((worthOf(4e12, 1e12) / 4e12) * 100).toFixed(0)}% of new text (Muennighoff et al. 2023)</dd>
                <dt>assumed</dt>
                <dd>A GPU costs $2 an hour and does 4 × 10¹⁴ useful operations a second in training, 10¹⁴ when it writes. Each test run lands within about 0.005 of the law</dd>
              </dl>
            </section>
          </div>
        </>
      )}
    </VisualizerPage>
  );
}

/* ── Size against data ───────────────────────────────────────────────── */

const [MAP_W, MAP_H] = [468, 300];
const MAP = { n: [9, 12], d: [10, 14] } as const;
const COLS = 96;
const ROWS = 64;
const BANDS = [1.9, 1.95, 2, 2.05, 2.1, 2.2, 2.3, 2.45, 2.6, 2.8, 3.1];
const shade = (l: number) => 0.06 + 0.94 * (1 - BANDS.filter((b) => l > b).length / BANDS.length);

/** The loss map as one picture: bright where the loss is low. It tints a rectangle in the theme's blue. */
const MapCells = React.memo(function MapCells({ text }: { text: number }) {
  const id = React.useId();
  const picture = React.useMemo(() => {
    const canvas = document.createElement("canvas");
    [canvas.width, canvas.height] = [COLS, ROWS];
    const g = canvas.getContext("2d");
    if (!g) return "";
    for (let j = 0; j < ROWS; j++)
      for (let i = 0; i < COLS; i++) {
        const n = 10 ** (MAP.n[0] + ((i + 0.5) / COLS) * (MAP.n[1] - MAP.n[0]));
        const d = 10 ** (MAP.d[1] - ((j + 0.5) / ROWS) * (MAP.d[1] - MAP.d[0]));
        const v = Math.round(255 * shade(lawLoss(CHINCHILLA, n, worthOf(d, text))));
        g.fillStyle = `rgb(${v},${v},${v})`;
        g.fillRect(i, j, 1, 1);
      }
    return canvas.toDataURL();
  }, [text]);
  return (
    <>
      <mask id={id}>
        <image href={picture} width={MAP_W} height={MAP_H} preserveAspectRatio="none" />
      </mask>
      <rect className="sl-cell" width={MAP_W} height={MAP_H} mask={`url(#${id})`} />
    </>
  );
});

function MapFigure({ view, probe, sweep }: { view: View; probe: number; sweep: number }) {
  const tip = useTooltip();
  const clip = React.useId();
  const mx = (n: number) => ((Math.log10(n) - MAP.n[0]) / (MAP.n[1] - MAP.n[0])) * MAP_W;
  const my = (d: number) => ((MAP.d[1] - Math.log10(d)) / (MAP.d[1] - MAP.d[0])) * MAP_H;
  const line = (budget: number) => {
    const [n0, n1] = [10 ** MAP.n[0], 10 ** MAP.n[1]];
    return `M${mx(n0)} ${my(tokensFor(budget, n0))}L${mx(n1)} ${my(tokensFor(budget, n1))}`;
  };
  const best = Array.from({ length: 50 }, (_, i) => 10 ** (19 + i * 0.18)).map((b) => [bestSize(CHINCHILLA, b), tokensFor(b, bestSize(CHINCHILLA, b))] as const);
  const [px, py] = [mx(probe), my(tokensFor(view.budget, probe))];

  // Beside the map: the loss along the budget line.
  const L = { left: 532, right: 756, top: 24, bottom: 270 };
  const along = React.useMemo(() => Array.from({ length: 121 }, (_, i) => 10 ** (9 + i / 40)).map((n) => [n, lossOn(view.budget, n, view.text)] as const), [view.budget, view.text]);
  const lowest = along.reduce((a, b) => (b[1] < a[1] ? b : a));
  const top = Math.min(3.2, Math.max(...along.map((p) => p[1])) + 0.02);
  const bottom = lowest[1] - 0.03;
  const cx = (n: number) => L.left + ((Math.log10(n) - 9) / 3) * (L.right - L.left);
  const cy = (l: number) => L.top + ((top - Math.min(top, l)) / (top - bottom)) * (L.bottom - L.top);
  const curve = (points: readonly (readonly [number, number])[]) => points.map(([n, l], i) => `${i ? "L" : "M"}${cx(n).toFixed(1)} ${cy(l).toFixed(1)}`).join("");
  const seen = [...along.filter(([n]) => n <= probe), [probe, lossOn(view.budget, probe, view.text)] as const];

  const onMap = (e: React.PointerEvent<SVGRectElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    const n = 10 ** (MAP.n[0] + ((e.clientX - box.left) / box.width) * (MAP.n[1] - MAP.n[0]));
    const d = 10 ** (MAP.d[1] - ((e.clientY - box.top) / box.height) * (MAP.d[1] - MAP.d[0]));
    tip.show(`${unit(n)} parameters reading ${unit(d)} tokens: loss ${loss(lawLoss(CHINCHILLA, n, worthOf(d, view.text)))}, budget ${sci(6 * n * d)}`)(e);
  };
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">
        Model size against tokens read <span className="tag">published fit</span>
      </h2>
      <ul className="viz-legend">
        <li data-sl="map">stronger: lower loss</li>
        <li data-sl="budget">your budget</li>
        <li data-sl="other">10 times more or less</li>
        <li data-sl="best">best split of every budget</li>
        {Number.isFinite(view.text) ? <li data-sl="text">all the text there is</li> : null}
      </ul>
      <svg viewBox="-36 -2 800 338" role="img" aria-label={`With ${sci(view.budget)} operations, the lowest loss is ${loss(lowest[1])} at ${unit(lowest[0])} parameters. Your model has ${unit(view.size)}, and ends at ${loss(lossOn(view.budget, view.size, view.text))}.`}>
        <clipPath id={clip}>
          <rect width={MAP_W} height={MAP_H} />
        </clipPath>
        <g clipPath={`url(#${clip})`}>
          <rect className="sl-map-ground" width={MAP_W} height={MAP_H} />
          <MapCells text={view.text} />
          {Number.isFinite(view.text) ? <path className="sl-text" d={`M0 ${my(view.text)}H${MAP_W}`} /> : null}
          {[view.budget / 10, view.budget * 10].map((b) => (
            <path key={b} className="sl-budget" data-other="" d={line(b)} />
          ))}
          <path className="sl-best" d={best.map(([n, d], i) => `${i ? "L" : "M"}${mx(n).toFixed(1)} ${my(d).toFixed(1)}`).join("")} />
          <path className="sl-budget" d={line(view.budget)} />
          <circle className="sl-mine" cx={mx(view.size)} cy={my(tokensFor(view.budget, view.size))} r={9} />
          <circle className="sl-probe" cx={px} cy={py} r={6} data-moving={sweep > 0 && sweep < 1 ? "" : undefined} />
        </g>
        <rect className="chart-hit" width={MAP_W} height={MAP_H} onPointerMove={onMap} onPointerLeave={tip.hide} />
        {[1e9, 1e10, 1e11, 1e12].map((n) => (
          <text key={n} className="chart-tick" x={mx(n)} y={MAP_H + 16} textAnchor={n === 1e9 ? "start" : n === 1e12 ? "end" : "middle"}>
            {unit(n)}
          </text>
        ))}
        <text className="chart-tick" x={MAP_W / 2} y={MAP_H + 32} textAnchor="middle">
          parameters
        </text>
        {[1e10, 1e11, 1e12, 1e13, 1e14].map((d) => (
          <text key={d} className="chart-tick" x={-6} y={my(d) + (d === 1e14 ? 9 : d === 1e10 ? -2 : 4)} textAnchor="end">
            {unit(d)}
          </text>
        ))}
        <text className="chart-tick" x={-30} y={MAP_H / 2} transform={`rotate(-90 -30 ${MAP_H / 2})`} textAnchor="middle">
          tokens read
        </text>

        <text className="chart-ref-text" x={L.left} y={10}>
          loss on your budget
        </text>
        {[bottom + 0.03, (bottom + 0.03 + top) / 2, top].map((v) => (
          <g key={v}>
            <path className="chart-grid" d={`M${L.left} ${cy(v)}H${L.right}`} />
            <text className="chart-tick" x={L.left - 6} y={cy(v) + 4} textAnchor="end">
              {v.toFixed(2)}
            </text>
          </g>
        ))}
        <path className="sl-later" d={curve(along)} />
        <path className="chart-line" d={curve(seen)} />
        <path className="sl-low" d={`M${cx(lowest[0])} ${cy(lowest[1]) + 8}v14`} />
        <text className="chart-tick" x={cx(lowest[0])} y={cy(lowest[1]) + 34} textAnchor="middle">
          best: {unit(lowest[0])}
        </text>
        <circle className="chart-dot" cx={cx(probe)} cy={cy(lossOn(view.budget, probe, view.text))} r={5} />
        {[1e9, 1e10, 1e11, 1e12].map((n) => (
          <text key={n} className="chart-tick" x={cx(n)} y={MAP_H + 16} textAnchor={n === 1e9 ? "start" : n === 1e12 ? "end" : "middle"}>
            {unit(n)}
          </text>
        ))}
        <text className="chart-tick" x={(L.left + L.right) / 2} y={MAP_H + 32} textAnchor="middle">
          parameters, same budget
        </text>
      </svg>
      <p className="viz-axis-text">Every point on a budget line costs the same. The ring is your plan; the dot walks along the line and draws the loss beside it.</p>
      {tip.node}
    </div>
  );
}

/* ── Small runs, a fit, and a guess ──────────────────────────────────── */

function FitFigure({ view, result, shown, fitIn, done }: { view: View; result: ScalingResult; shown: number; fitIn: number; done: boolean }) {
  const tip = useTooltip();
  const [W, H] = [764, 290];
  const M = { left: 44, right: 120, top: 14, bottom: 40 };
  const n0 = Math.floor(Math.log10(Math.min(...result.runs.map((r) => r.size))) * 2) / 2 - 0.1;
  const n1 = 12;
  // Loss above 1.8 on a log scale: the curves near the floor get room, the small runs far above it are squeezed.
  const squeeze = (l: number) => Math.log10(Math.max(0.005, l - 1.8));
  const hi = squeeze(Math.max(...result.runs.map((r) => r.loss)) + 0.15);
  // The lowest point of the big run's curve must fit in as well, not only the size you chose.
  const lowest = Math.min(...Array.from({ length: 31 }, (_, i) => 10 ** (9 + i / 10)).map((n) => lawLoss(result.law, n, worthOf(tokensFor(view.budget, n), view.text))));
  const lo = squeeze(Math.min(result.loss, result.predicted, lowest) - 0.025);
  const x = (n: number) => M.left + ((Math.log10(n) - n0) / (n1 - n0)) * (W - M.left - M.right);
  const y = (l: number) => M.top + ((hi - Math.max(lo, Math.min(hi, squeeze(l)))) / (hi - lo)) * (H - M.top - M.bottom);
  const levels = Array.from({ length: TEST_LEVELS }, (_, k) => view.largest * 100 ** (k / (TEST_LEVELS - 1) - 1));
  const curve = (law: ScalingLaw, budget: number) =>
    Array.from({ length: 91 }, (_, i) => 10 ** (n0 + (i / 90) * (n1 - n0)))
      .map((n) => [n, lawLoss(law, n, worthOf(tokensFor(budget, n), view.text))] as const)
      .filter(([, l]) => squeeze(l) <= hi)
      .map(([n, l], i) => `${i ? "L" : "M"}${x(n).toFixed(1)} ${y(l).toFixed(1)}`)
      .join("");
  const guess = result.predicted;
  const apart = Math.abs(y(guess) - y(result.loss)) < 16;
  const [guessY, realY] = apart ? (guess < result.loss ? [y(guess) - 6, y(guess) + 12] : [y(result.loss) + 12, y(result.loss) - 6]) : [y(guess) + 4, y(result.loss) + 4];
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">
        Small runs first, then a guess <span className="tag">simulated</span>
      </h2>
      <ul className="viz-legend">
        <li data-sl="run">a test run, darker for more budget</li>
        <li data-sl="fit">the law fitted to them</li>
        <li data-sl="guess">what it predicts for the big run</li>
        <li data-sl="real">the big run, once done</li>
      </ul>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${view.tests} test runs. The fitted law predicts ${loss(guess)} for the big run; it reaches ${loss(result.loss)}.`}>
        {[1.9, 2, 2.2, 2.5, 3, 4, 5].filter((v) => squeeze(v) >= lo && squeeze(v) <= hi).map((v) => (
          <g key={v}>
            <path className="chart-grid" d={`M${M.left} ${y(v)}H${W - M.right}`} />
            <text className="chart-tick" x={M.left - 7} y={y(v) + 4} textAnchor="end">
              {v.toFixed(1)}
            </text>
          </g>
        ))}
        {[1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12].filter((n) => Math.log10(n) >= n0).map((n) => (
          <text key={n} className="chart-tick" x={x(n)} y={H - M.bottom + 18} textAnchor="middle">
            {unit(n)}
          </text>
        ))}
        <text className="chart-tick" x={(M.left + W - M.right) / 2} y={H - 6} textAnchor="middle">
          parameters
        </text>
        <text className="chart-ref-text" x={W - M.right + 10} y={M.top + 4}>
          loss
        </text>
        <g style={{ opacity: fitIn }}>
          {levels.map((b, k) => (
            <path key={b} className="sl-fit" d={curve(result.law, b)} style={{ opacity: 0.35 + (0.65 * k) / (TEST_LEVELS - 1) }} />
          ))}
          <path className="sl-guess" d={curve(result.law, view.budget)} />
          <circle className="sl-guess-dot" cx={x(view.size)} cy={y(guess)} r={5} />
          <text className="sl-label" x={W - M.right + 10} y={guessY}>
            guess {loss(guess)}
          </text>
        </g>
        {result.runs.slice(0, shown).map((r, i) => (
          <circle
            key={i}
            className="sl-run"
            cx={x(r.size)}
            cy={y(r.loss)}
            r={4.5}
            style={{ fillOpacity: 0.35 + (0.65 * Math.floor((i * TEST_LEVELS) / view.tests)) / (TEST_LEVELS - 1) }}
            onPointerMove={tip.show(`Test run: ${unit(r.size)} parameters, ${unit(r.tokens)} tokens, ${sci(r.budget)} operations: loss ${loss(r.loss)}`)}
            onPointerLeave={tip.hide}
          />
        ))}
        <g style={{ opacity: done ? 1 : 0 }}>
          <circle className="sl-real" cx={x(view.size)} cy={y(result.loss)} r={7} onPointerMove={tip.show(`The big run: ${unit(view.size)} parameters, ${unit(result.tokens)} tokens: loss ${loss(result.loss)}. The fit said ${loss(guess)}.`)} onPointerLeave={tip.hide} />
          <text className="sl-label" data-real="" x={W - M.right + 10} y={realY}>
            real {loss(result.loss)}
          </text>
        </g>
      </svg>
      <p className="viz-axis-text" data-steady="">
        Each group of test runs shares one budget, from {sci(levels[0]!)} to {sci(view.largest)}. The big run has {(view.budget / view.largest).toLocaleString("en-US", { maximumFractionDigits: 0 })} times the largest of them, so the guess reaches far past
        the data.
      </p>
      {tip.node}
    </div>
  );
}

/* ── The same loss, paid over a whole life ───────────────────────────── */

function LifeFigure({ view, target }: { view: View; target: number }) {
  const tip = useTooltip();
  const [W, H] = [372, 260];
  const M = { left: 48, right: 14, top: 14, bottom: 40 };
  const rows = SIZES.map((n) => {
    const d = tokensToReach(target, n, view.text);
    const training = Number.isFinite(d) ? trainDollars(6 * n * d) : Infinity;
    const writing = writeDollars(n, view.traffic);
    return { n, d, training, writing, total: training + writing };
  });
  const values = rows.flatMap((r) => [r.training, r.total]).filter(Number.isFinite);
  const lo = Math.floor(Math.log10(Math.min(...values)) - 0.15);
  const hi = Math.max(lo + 2, Math.min(lo + 5, Math.ceil(Math.log10(Math.max(...values)))));
  const cheapest = rows.reduce((a, b) => (b.total < a.total ? b : a));
  const x = (n: number) => M.left + ((Math.log10(n) - 9) / (Math.log10(280e9) - 9)) * (W - M.left - M.right);
  const y = (v: number) => M.top + ((hi - Math.max(lo, Math.min(hi, Math.log10(Math.max(v, 1))))) / (hi - lo)) * (H - M.top - M.bottom);
  const path = (key: "training" | "writing" | "total") =>
    rows
      .filter((r) => Number.isFinite(r[key]) && r[key] > 10 ** lo)
      .map((r, i) => `${i ? "L" : "M"}${x(r.n).toFixed(1)} ${y(r[key]).toFixed(1)}`)
      .join("");
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">Same loss, whole life</h2>
      <ul className="viz-legend">
        <li data-sl="training">training</li>
        <li data-sl="writing">writing</li>
        <li data-sl="total">both</li>
      </ul>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`To reach a loss of ${loss(target)}, the cheapest size is ${unit(cheapest.n)} at ${money(cheapest.total)}.`}>
        {Array.from({ length: hi - lo + 1 }, (_, i) => lo + i).map((e) => (
          <g key={e}>
            <path className="chart-grid" d={`M${M.left} ${y(10 ** e)}H${W - M.right}`} />
            <text className="chart-tick" x={M.left - 6} y={y(10 ** e) + 4} textAnchor="end">
              {money(10 ** e).replace(".00", "")}
            </text>
          </g>
        ))}
        {[1e9, 1e10, 1e11].map((n) => (
          <text key={n} className="chart-tick" x={x(n)} y={H - M.bottom + 18} textAnchor="middle">
            {unit(n)}
          </text>
        ))}
        <text className="chart-tick" x={(M.left + W - M.right) / 2} y={H - 6} textAnchor="middle">
          parameters
        </text>
        {view.traffic ? <path className="sl-cost" data-cost="writing" d={path("writing")} /> : null}
        <path className="sl-cost" data-cost="training" d={path("training")} />
        <path className="sl-cost" data-cost="total" d={path("total")} />
        {rows.map((r) => (
          <rect key={r.n} className="chart-hit" x={x(r.n) - 8} y={M.top} width={16} height={H - M.top - M.bottom} onPointerMove={tip.show(Number.isFinite(r.d) ? `${unit(r.n)}: reads ${unit(r.d)} tokens. Training ${money(r.training)}, writing ${money(r.writing)}, together ${money(r.total)}` : `${unit(r.n)}: never reaches ${loss(target)}, however long it trains`)} onPointerLeave={tip.hide} />
        ))}
        <path className="sl-low" d={`M${x(cheapest.n)} ${y(cheapest.total) + 7}v10`} />
        <text className="sl-note" x={M.left + 8} y={M.top + 12}>
          cheapest: {unit(cheapest.n)}, {money(cheapest.total)}
        </text>
        <circle className="sl-mine" cx={x(view.size)} cy={y(rows.find((r) => r.n === view.size)!.total)} r={7} />
      </svg>
      <p className="viz-axis-text" data-steady="">
        Every size trained until it reaches your loss of {loss(target)}. Too small never gets there. The ring is yours: {money(rows.find((r) => r.n === view.size)!.total)}.
      </p>
      {tip.node}
    </div>
  );
}

/* ── How the best size grows ─────────────────────────────────────────── */

function GrowthFigure({ view, fitted }: { view: View; fitted: ScalingLaw }) {
  const tip = useTooltip();
  const [W, H] = [372, 260];
  const M = { left: 48, right: 14, top: 14, bottom: 40 };
  const [c0, c1] = [18, 26];
  const [s0, s1] = [7, 12];
  const x = (c: number) => M.left + ((Math.log10(c) - c0) / (c1 - c0)) * (W - M.left - M.right);
  const y = (n: number) => M.top + ((s1 - Math.max(s0, Math.min(s1, Math.log10(n)))) / (s1 - s0)) * (H - M.top - M.bottom);
  const budgets = Array.from({ length: 41 }, (_, i) => 10 ** (c0 + (i / 40) * (c1 - c0)));
  const line = (law: ScalingLaw) => budgets.map((c, i) => `${i ? "L" : "M"}${x(c).toFixed(1)} ${y(bestSize(law, c)).toFixed(1)}`).join("");
  const low = view.largest / 100;
  const real = bestSize(CHINCHILLA, view.budget);
  const guess = bestSize(fitted, view.budget);
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">Best size, as the budget grows</h2>
      <ul className="viz-legend">
        <li data-sl="truth">the published law</li>
        <li data-sl="guess">your fit</li>
        <li data-sl="tests">where the test runs were</li>
      </ul>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`At ${sci(view.budget)} operations the best size is ${unit(real)}; your fit says ${unit(guess)}.`}>
        <rect className="sl-tests" x={x(low)} y={M.top} width={x(view.largest) - x(low)} height={H - M.top - M.bottom} />
        {[1e8, 1e9, 1e10, 1e11, 1e12].map((n) => (
          <g key={n}>
            <path className="chart-grid" d={`M${M.left} ${y(n)}H${W - M.right}`} />
            <text className="chart-tick" x={M.left - 6} y={y(n) + 4} textAnchor="end">
              {unit(n)}
            </text>
          </g>
        ))}
        {[1e18, 1e20, 1e22, 1e24, 1e26].map((c) => (
          <text key={c} className="chart-tick" x={x(c)} y={H - M.bottom + 18} textAnchor="middle">
            {sci(c)}
          </text>
        ))}
        <text className="chart-tick" x={(M.left + W - M.right) / 2} y={H - 6} textAnchor="middle">
          operations
        </text>
        <path className="sl-truth" d={line(CHINCHILLA)} />
        <path className="sl-guess" d={line(fitted)} />
        <path className="chart-ref" d={`M${x(view.budget)} ${M.top}V${H - M.bottom}`} />
        <circle className="sl-mine" cx={x(view.budget)} cy={y(view.size)} r={7} onPointerMove={tip.show(`Your plan: ${unit(view.size)} at ${sci(view.budget)}. Best: ${unit(real)}; your fit says ${unit(guess)}.`)} onPointerLeave={tip.hide} />
      </svg>
      <p className="viz-axis-text" data-steady="">
        At your budget the law says {unit(real)}, your fit {unit(guess)}. The ring is the size you chose.
      </p>
      {tip.node}
    </div>
  );
}
