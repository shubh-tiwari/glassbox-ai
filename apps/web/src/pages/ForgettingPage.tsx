import * as React from "react";
import {
  baseNet,
  CLOSE,
  draw,
  finetune,
  FORGET_SHOTS,
  FORGET_WEIGHTS,
  importance,
  judge,
  layerOf,
  mixed,
  NETWORKS,
  NEURONS,
  NEW_EXAMPLES,
  oldScore,
  partRange,
  PARTS,
  scores,
  trueLine,
  WEIGHTS_TRAINED,
  type ForgetDesign,
  type ForgetRun,
  type ForgetScore,
  type Pull,
  type Trained,
} from "@glassbox/inference-core";
import { Segmented, Slider } from "../components/controls";
import { Lesson, type LessonStep } from "../components/Lesson";
import { PlayerBar, usePlayer } from "../components/motion";
import { useTooltip } from "../components/Tooltip";
import { VisualizerPage } from "../components/VisualizerPage";
import { EXERCISES } from "../practice-files";
import { FORGETTING_STAGE } from "../study/forgetting";
import { go } from "../study/route";
import "./viz.css";
import "./forgetting.css";

/** What the lesson starts from: training on the new part, and nothing else. */
const PLAIN: ForgetDesign = { rate: 0.01, steps: 300, replay: 0, pull: "none", strength: 1, trained: "all", mix: 1 };
const OPEN: ForgetDesign = { ...PLAIN, steps: 1000 };
const SEED = 7;
const PULLS: Readonly<Record<Pull, readonly [string, string]>> = {
  none: ["Free", "Weights may go anywhere"],
  alike: ["All alike", "Every weight is pulled back to where it was, equally hard"],
  important: ["By use", "The more a weight matters for the old parts, the harder it is pulled back"],
};
const TRAINED: Readonly<Record<Trained, readonly [string, string]>> = {
  all: ["All", `All ${FORGET_WEIGHTS} weights`],
  last: ["Last layer", `Only the ${WEIGHTS_TRAINED.last} weights of the last layer`],
  addon: ["Add-on", `The old weights stay. A thin matrix of ${WEIGHTS_TRAINED.addon} numbers is added in the middle, as in LoRA`],
};
const pct = (x: number, digits = 0) => `${(x * 100).toFixed(digits)}%`;
const same = (a: ForgetDesign, b: ForgetDesign) => (Object.keys(a) as (keyof ForgetDesign)[]).every((k) => a[k] === b[k] || (k === "strength" && a.pull === "none"));
const mean = (v: readonly number[]) => v.reduce((s, x) => s + x, 0) / v.length;
/** If the change is not kept in full, the end of the animation shows how it is mixed. */
const TRAIN_UNTIL = 0.82;

/** Twelve networks, trained in small slices, so that the page stays quick. */
const judged = new Map<string, ForgetScore>();
function useNetworks(design: ForgetDesign): readonly ForgetScore[] {
  const [, redraw] = React.useReducer((n: number) => n + 1, 0);
  const key = JSON.stringify(design.pull === "none" ? { ...design, strength: 0 } : design);
  React.useEffect(() => {
    let timer = 0;
    let seed = 0;
    let job: ReturnType<typeof judge> | null = null;
    const next = () => {
      while (judged.has(`${key} ${seed}`)) seed++;
      if (seed >= NETWORKS) return;
      job ??= judge(JSON.parse(key) as ForgetDesign, seed);
      const until = performance.now() + 8;
      while (performance.now() < until) {
        const { done, value } = job.next();
        if (!done) continue;
        judged.set(`${key} ${seed}`, value);
        job = null;
        redraw();
        break;
      }
      timer = window.setTimeout(next, 8);
    };
    timer = window.setTimeout(next, 150);
    return () => window.clearTimeout(timer);
  }, [key]);
  const out: ForgetScore[] = [];
  for (let seed = 0; seed < NETWORKS; seed++) {
    const s = judged.get(`${key} ${seed}`);
    if (!s) break;
    out.push(s);
  }
  return out;
}

export function ForgettingPage({ tab }: { tab: string | null }) {
  const player = usePlayer(10);
  const [design, setDesign] = React.useState<ForgetDesign>(OPEN);
  const [seed, setSeed] = React.useState(SEED);
  const change = (patch: Partial<ForgetDesign>) => (player.finish(), setDesign((d) => ({ ...d, ...patch })));

  const later = React.useDeferredValue(design);
  const run = React.useMemo(() => finetune(later, seed), [later, seed]);
  const history = React.useMemo(() => run.nets.map(scores), [run]);
  const until = later.mix < 1 ? TRAIN_UNTIL : 1;
  const stage = Math.min(1, player.t / until) * FORGET_SHOTS;
  const kept = player.t > until ? 1 - (1 - later.mix) * ((player.t - until) / (1 - until)) : 1;
  const now = React.useMemo(() => {
    const i = Math.floor(stage);
    const w = i < FORGET_SHOTS ? mixed(run.nets[i]!, run.nets[i + 1]!, stage - i) : run.nets[i]!;
    return kept < 1 ? mixed(run.base, w, kept) : w;
  }, [run, stage, kept]);
  const score = React.useMemo(() => scores(now), [now]);
  const final = React.useMemo(() => scores(run.final), [run]);
  const moved = React.useMemo(() => run.final.reduce((n, v, i) => n + (Math.abs(v - run.base[i]!) > 0.1 ? 1 : 0), 0), [run]);

  const networks = useNetworks(design);
  const ready = networks.length === NETWORKS;
  const [old, fresh] = [mean(networks.map((n) => n.old)), mean(networks.map((n) => n.fresh))];

  const preset = (label: string, patch: Partial<ForgetDesign>) => {
    const goal = { ...PLAIN, ...patch };
    return { label, run: () => (setDesign(goal), setSeed(SEED), player.show(0, 1)), on: same(design, goal) && seed === SEED };
  };

  const goals = [
    { text: "94% right on the old parts, on average", now: ready ? pct(old, 1) : "…", ok: ready && old >= 0.94 },
    { text: "95% right on the new part", now: ready ? pct(fresh, 1) : "…", ok: ready && fresh >= 0.95 },
    { text: "at most 6 old examples: hardly anything was kept", now: String(design.replay), ok: design.replay <= 6 },
    { text: "at most 300 training steps", now: design.steps.toLocaleString("en-US"), ok: design.steps <= 300 },
  ];

  const steps: LessonStep[] = [
    {
      title: "Nobody defends the old",
      body: (
        <>
          <p>This network could draw A, B and C. Now it sees examples of D only, and the first three fall apart.</p>
          <p>
            Every weight helps to draw all parts. Training moves the weights to wherever D gets better, and nothing in the examples of D says what this does to A. This is called <b>catastrophic forgetting</b>.
          </p>
        </>
      ),
      tries: [preset("Teach it D", {}), preset("Stop after 100 steps", { steps: 100 })],
      watch: "Mean of 12 networks: D is right 100% of the time, but the old parts only 20%. Stopping early does not help. The old parts go first: after 100 steps they are at 11%.",
    },
    {
      title: "Small steps arrive too",
      body: (
        <>
          <p>So train more carefully, with a tenth of the learning rate? The network changes more slowly, and learns D more slowly as well.</p>
          <p>Give it the time to learn D, and it has forgotten just as much. A small step does not say which way is harmless.</p>
        </>
      ),
      tries: [preset("Small steps", { rate: 0.001 }), preset("Small steps, 1,000 of them", { rate: 0.001, steps: 1000 })],
      watch: "After 300 small steps, D is at only 49%, and the old parts are at 13% already. After 1,000 it is 100% and 20%: the same as with large steps.",
    },
    {
      title: "A few old examples",
      body: (
        <>
          <p>
            Mix some old examples into the training. They are the rings on the line. Now the loss rises when A gets worse, so the network looks for weights that suit everything. This is called <b>replay</b>.
          </p>
          <p>It works very well, if you still have old examples. Often you do not: the data was private, or it is somebody else&apos;s model.</p>
        </>
      ),
      tries: [preset("3 examples", { replay: 3 }), preset("12 examples", { replay: 12 })],
      watch: "With 3 old examples, the old parts are 59% right, with 12 they are 100%. The first training had 60,000.",
    },
    {
      title: "Hold on to what matters",
      body: (
        <>
          <p>Without old examples, you can still pull the weights back to where they were. If all are pulled alike, the network cannot learn D either.</p>
          <p>
            But the weights are not equally important. Before you start, measure how much the old answers change with each one, and hold only those that matter. This is called <b>EWC</b>. Compare the two pictures of the weights.
          </p>
        </>
      ),
      tries: [preset("All alike", { pull: "alike" }), preset("By use", { pull: "important" })],
      watch: "Pulling all alike: 14% on the old parts and 45% on D. The same pull, shared out by importance: 38% and 99%. Better, but not enough alone.",
    },
    {
      title: "Shortcuts, and when they work",
      body: (
        <>
          <p>Training only the last layer, or going only half of the way from the old weights to the new ones: both are cheap, and both are common with large models.</p>
          <p>Here they fail. This small network does not know anything like D yet, so it has to change a lot. A large model has mostly seen something similar, and moves only a little. Then the way in between is good as well.</p>
        </>
      ),
      tries: [preset("Last layer only", { trained: "last" }), preset("Half of the way", { mix: 0.5 })],
      watch: "Only the last layer: 11% on the old parts and 26% on D. Half of the way: 33% and 34%. Follow the dotted line in “Old against new”.",
    },
  ];

  return (
    <VisualizerPage
      route="forgetting"
      tab={tab}
      name="Forgetting"
      title="Learn the new, keep the old."
      lede="A network can draw three parts of a line. Teach it a fourth, watch the others fall apart, and find out how to protect them."
      code={{
        title: "Protecting old skills, in NumPy",
        body: (
          <>
            <code>importance</code> finds the weights that matter, <code>pull</code> holds them, <code>finetune</code> uses both with replay, and <code>keep_sample</code> picks old examples from a stream. This is the reference answer to the
            exercise in the Practice tab, so try that first if you want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.forgetting}
      questions={FORGETTING_STAGE.questions}
      compute={FORGETTING_STAGE.compute}
    >
      {(learning) => (
        <>
          <div className="lab" data-learning={learning ? "" : undefined}>
            <aside className="panel controls" aria-label="How it learns the new part">
              <Segmented label="Learning rate" value={design.rate} options={[0.001, 0.003, 0.01, 0.03].map((value) => ({ value, label: String(value) }))} onChange={(rate) => change({ rate })} />
              <Segmented label="Training steps" value={design.steps} options={[100, 300, 1000].map((value) => ({ value, label: value.toLocaleString("en-US") }))} onChange={(steps_) => change({ steps: steps_ })} />
              <Segmented label="Old examples mixed in" value={design.replay} options={[0, 3, 6, 12, 24].map((value) => ({ value, label: String(value) }))} onChange={(replay) => change({ replay })} />
              <Segmented label="Pull back to the old weights" value={design.pull} options={(Object.keys(PULLS) as Pull[]).map((value) => ({ value, label: PULLS[value][0], title: PULLS[value][1] }))} onChange={(pull) => change({ pull })} />
              <Segmented label="Strength of the pull" value={design.strength} options={[0.1, 0.3, 1, 3, 10].map((value) => ({ value, label: String(value), disabled: design.pull === "none" }))} onChange={(strength) => change({ strength })} />
              <Segmented label="Weights that may change" value={design.trained} options={(Object.keys(TRAINED) as Trained[]).map((value) => ({ value, label: TRAINED[value][0], title: TRAINED[value][1] }))} onChange={(trained) => change({ trained })} />
              <Slider label="Afterwards, go this far" value={design.mix} min={0} max={1} step={0.1} display={pct(design.mix)} onChange={(mix) => change({ mix })} hint="From the old weights to the new ones." />
              <div className="tries">
                <button type="button" className="try" onClick={() => (setSeed((s) => (s + 1) % NETWORKS), player.show(0, 1))}>
                  Next network
                </button>
                <button type="button" className="try" onClick={() => (setDesign(OPEN), setSeed(SEED), player.show(0, 1))}>
                  Reset
                </button>
              </div>
            </aside>

            <section className="viz-main" aria-label="Fine-tuning on the new part">
              <PlayerBar player={player} label="Fine-tuning">
                {kept < 1 ? (
                  <>Going back: {pct(kept)} of the change kept</>
                ) : (
                  <>
                    Training step {Math.round((stage / FORGET_SHOTS) * later.steps).toLocaleString("en-US")} of {later.steps.toLocaleString("en-US")}
                  </>
                )}
                : old parts <b>{pct(oldScore(score))}</b> right, new part <b>{pct(score[3]!)}</b>
              </PlayerBar>
              <LineFigure run={run} net={now} score={score} />
              <dl className="viz-stats">
                <div data-status={final[3]! < 0.95 || oldScore(final) < 0.95 ? "bad" : undefined}>
                  <dt>This network, old and new</dt>
                  <dd>
                    {pct(oldScore(final))} · {pct(final[3]!)}
                    <small>it was 100% · {pct(history[0]![3]!)}</small>
                  </dd>
                </div>
                <div>
                  <dt>Mean of {NETWORKS} networks</dt>
                  <dd>
                    {ready ? `${pct(old)} · ${pct(fresh)}` : "…"}
                    <small>{ready ? "old and new parts" : `training number ${networks.length + 1}`}</small>
                  </dd>
                </div>
                <div>
                  <dt>Old examples kept</dt>
                  <dd>
                    {design.replay}
                    <small>it had learned from 60,000</small>
                  </dd>
                </div>
                <div>
                  <dt>Weights that moved</dt>
                  <dd>
                    {moved}
                    <small>of {FORGET_WEIGHTS}, by more than 0.1</small>
                  </dd>
                </div>
              </dl>
              <WeightsFigure net={now} seed={seed} />
              <div className="viz-pair">
                <TradeFigure run={run} history={history} stage={stage} score={score} />
                <NetworksFigure networks={networks} seed={seed} />
              </div>
            </section>

            {learning ? <Lesson label="Lesson: forgetting" steps={steps} onClose={() => go("forgetting")} /> : null}
          </div>
          <div className="below">
            <section className="panel" aria-labelledby="fg-goals">
              <h2 id="fg-goals">
                Learn D, lose nothing: {goals.filter((g) => g.ok).length} of {goals.length} goals met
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
              <p className="viz-axis-text">Always tested with {NETWORKS} networks, each with another start and other examples.</p>
            </section>
            <section className="panel" aria-labelledby="fg-paper">
              <h2 id="fg-paper">
                On paper <span className="tag">calculated</span>
              </h2>
              <dl className="viz-facts">
                <dt>importance</dt>
                <dd>How much the answer changes with a weight, squared, and averaged over old examples. The examples can be deleted afterwards</dd>
                <dt>the pull</dt>
                <dd>
                  Added to the loss: strength × importance × (distance moved)², for each weight. A weight that does not matter moves for free
                </dd>
                <dt>at scale</dt>
                <dd>
                  8 billion weights need a second number each for the importance and a third for the old value: <b>32 GB</b> more with 2 bytes. So large models mostly use replay, small add-ons and mixing
                </dd>
                <dt>an add-on</dt>
                <dd>LoRA leaves the old weights alone, but its change still reaches every answer. Forgetting is undone only when you take it off</dd>
                <dt>simplified</dt>
                <dd>
                  A line in place of skills, and a network with {FORGET_WEIGHTS} weights, really trained here. A point counts as right within {CLOSE}. Large models forget more slowly, but for the same reason
                </dd>
              </dl>
            </section>
          </div>
        </>
      )}
    </VisualizerPage>
  );
}

/* ── The line ────────────────────────────────────────────────────────── */

const [LW, LH] = [760, 300];
const lx = (x: number) => 10 + ((x + 1) / 2) * (LW - 20);
const ly = (y: number) => 172 - Math.max(-1.05, Math.min(1.2, y)) * 104;
const POINTS = Array.from({ length: 241 }, (_, i) => -1 + i / 120);
const TRUE_PATH = POINTS.map((x, i) => `${i ? "L" : "M"}${lx(x).toFixed(1)} ${ly(trueLine(x)).toFixed(1)}`).join("");

function LineFigure({ run, net, score }: { run: ForgetRun; net: Float64Array; score: readonly number[] }) {
  const drawn = React.useMemo(() => {
    const ys = POINTS.map((x) => draw(net, x));
    const ok = ys.map((y, i) => Math.abs(y - trueLine(POINTS[i]!)) < CLOSE);
    const paths = { on: "", off: "" };
    for (let i = 1; i < ys.length; i++) {
      const kind = ok[i] && ok[i - 1] ? "on" : "off";
      const starts = i === 1 || (ok[i - 1] && ok[i - 2]!) !== (kind === "on");
      paths[kind] += `${starts ? `M${lx(POINTS[i - 1]!).toFixed(1)} ${ly(ys[i - 1]!).toFixed(1)}` : ""}L${lx(POINTS[i]!).toFixed(1)} ${ly(ys[i]!).toFixed(1)}`;
    }
    return paths;
  }, [net]);
  return (
    <div className="viz-figure">
      <h2 className="viz-figure-title">
        One network draws the whole line <span className="tag">trained in your browser</span>
      </h2>
      <ul className="viz-legend">
        <li data-fg="true">what is right</li>
        <li data-fg="right">drawn, right</li>
        <li data-fg="off">drawn, wrong</li>
        <li data-fg="example">new example</li>
        <li data-fg="kept">old example, kept</li>
      </ul>
      <svg viewBox={`0 0 ${LW} ${LH}`} role="img" aria-label={PARTS.map((p, i) => `Part ${p}: ${pct(score[i]!)} right`).join(", ")}>
        {PARTS.map((p, i) => {
          const [from, to] = partRange(i);
          return (
            <g key={p}>
              <rect className="fg-band" data-new={i === 3 ? "" : undefined} x={lx(from) + 2} y={0} width={lx(to) - lx(from) - 4} height={LH - 2} />
              <text className="fg-part" x={lx(from) + 12} y={20}>
                {p}
                {i === 3 ? ", new" : ""}
              </text>
              <text className="fg-score" data-bad={score[i]! < 0.95 ? "" : undefined} x={lx(to) - 12} y={20} textAnchor="end">
                {pct(score[i]!)}
              </text>
            </g>
          );
        })}
        <path className="fg-true" d={TRUE_PATH} />
        {run.newExamples.map((x, i) => (
          <circle key={i} className="fg-example" cx={lx(x)} cy={ly(trueLine(x))} r={2} />
        ))}
        <path className="fg-drawn" d={drawn.on} />
        <path className="fg-drawn" data-off="" d={drawn.off} />
        {run.oldExamples.map((x, i) => (
          <circle key={i} className="fg-kept" cx={lx(x)} cy={ly(trueLine(x))} r={5} />
        ))}
      </svg>
      <p className="viz-axis-text">
        It sees {NEW_EXAMPLES} examples of D in every step. The percentages say how much of each part is right.
      </p>
    </div>
  );
}

/* ── The weights ─────────────────────────────────────────────────────── */

const CELL = 13.4;
const SPACE = 7;
const LAYER = ["first layer", "middle layer", "last layer"] as const;
/** The first layer on top, the matrix below it, and the last layer beside it on the right. */
const PLACES: readonly (readonly [number, number])[] = Array.from({ length: FORGET_WEIGHTS }, (_, i) => {
  const [n, big] = [NEURONS, 2 * CELL + SPACE];
  if (i < 2 * n) return [(i % n) * CELL, Math.floor(i / n) * CELL];
  const k = i - 2 * n;
  if (k < n * n) return [(k % n) * CELL, big + Math.floor(k / n) * CELL];
  const j = k - n * n;
  if (j < n) return [n * CELL, big + j * CELL];
  if (j < 2 * n) return [(n + 1) * CELL + SPACE, big + (j - n) * CELL];
  return [(n + 1) * CELL + SPACE, CELL];
});
const GRID = 18 * CELL + SPACE;
const FULL = 0.6;

const Ground = React.memo(function Ground() {
  return PLACES.map(([x, y], i) => <rect key={i} className="fg-cell" x={x} y={y} width={CELL - 1.4} height={CELL - 1.4} />);
});
const Matters = React.memo(function Matters({ seed }: { seed: number }) {
  return PLACES.map(([x, y], i) => <rect key={i} className="fg-matters" x={x} y={y} width={CELL - 1.4} height={CELL - 1.4} opacity={Math.sqrt(importance(seed)[i]!).toFixed(2)} />);
});

function WeightsFigure({ net, seed }: { net: Float64Array; seed: number }) {
  const tip = useTooltip();
  const [from, matters] = [baseNet(seed), importance(seed)];
  const right = LW - GRID - 50;
  const hit = (offset: number) => (e: React.PointerEvent<SVGRectElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    const [x, y] = [((e.clientX - box.x) / box.width) * GRID, ((e.clientY - box.y) / box.height) * GRID];
    const i = PLACES.findIndex(([a, b]) => x >= a && x < a + CELL && y >= b && y < b + CELL);
    if (i < 0) return tip.hide();
    tip.show(offset ? `${LAYER[layerOf(i)]}: moved by ${(net[i]! - from[i]!).toFixed(2)}` : `${LAYER[layerOf(i)]}: importance ${pct(matters[i]!, 1)} of the largest`)(e);
  };
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">All {FORGET_WEIGHTS} weights, twice</h2>
      <svg viewBox={`0 0 ${LW} ${GRID + 30}`} role="img" aria-label="Left: how much each weight matters for the old parts. Right: how far each weight has moved.">
        {[50, right].map((x, k) => (
          <g key={k} transform={`translate(${x} 28)`}>
            <text className="fg-part" y={-12}>
              {k ? "How far it has moved" : "How much it matters for A, B and C"}
            </text>
            <Ground />
            {k ? PLACES.map(([a, b], i) => <rect key={i} className="fg-moved" x={a} y={b} width={CELL - 1.4} height={CELL - 1.4} opacity={Math.min(1, Math.abs(net[i]! - from[i]!) / FULL).toFixed(2)} />) : <Matters seed={seed} />}
            <rect width={GRID} height={GRID} fill="transparent" onPointerMove={hit(k)} onPointerLeave={tip.hide} />
          </g>
        ))}
        {[
          ["‹ first layer ›", 48],
          ["‹ middle layer ›", 160],
          ["last layer: the", 196],
          ["column on the right", 212],
        ].map(([text, y]) => (
          <text key={text} className="chart-tick" x={(50 + GRID + right) / 2} y={y} textAnchor="middle">
            {text}
          </text>
        ))}
      </svg>
      <p className="viz-axis-text">The same place is the same weight. Trouble starts where both pictures are bright. Full colour on the right: moved by {FULL} or more.</p>
      {tip.node}
    </div>
  );
}

/* ── Old against new ─────────────────────────────────────────────────── */

function TradeFigure({ run, history, stage, score }: { run: ForgetRun; history: readonly (readonly number[])[]; stage: number; score: readonly number[] }) {
  const [W, H] = [372, 250];
  const M = { left: 46, right: 14, top: 30, bottom: 40 };
  const x = (v: number) => M.left + v * (W - M.left - M.right);
  const y = (v: number) => H - M.bottom - v * (H - M.top - M.bottom);
  const path = (points: readonly (readonly [number, number])[]) => points.map(([a, b], i) => `${i ? "L" : "M"}${x(a).toFixed(1)} ${y(b).toFixed(1)}`).join("");
  const way = history.map((s) => [oldScore(s), s[3]!] as const);
  const mixes = React.useMemo(
    () =>
      Array.from({ length: 21 }, (_, i) => {
        const s = scores(mixed(run.base, run.nets.at(-1)!, i / 20));
        return [oldScore(s), s[3]!] as const;
      }),
    [run],
  );
  return (
    <div className="viz-figure">
      <h2 className="viz-figure-title">Old against new</h2>
      <ul className="viz-legend">
        <li data-fg="path">while it learns</li>
        <li data-fg="mix">mixes of old and new weights</li>
      </ul>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Now ${pct(oldScore(score))} right on the old parts and ${pct(score[3]!)} on the new one`}>
        {[0, 0.5, 1].map((v) => (
          <g key={v}>
            <path className="chart-grid" d={`M${M.left} ${y(v)}H${W - M.right}M${x(v)} ${M.top}V${H - M.bottom}`} />
            <text className="chart-tick" x={M.left - 6} y={y(v) + 4} textAnchor="end">
              {pct(v)}
            </text>
            <text className="chart-tick" x={x(v)} y={H - M.bottom + 16} textAnchor={v === 1 ? "end" : "middle"}>
              {pct(v)}
            </text>
          </g>
        ))}
        <text className="chart-tick" x={(M.left + W - M.right) / 2} y={H - 5} textAnchor="middle">
          old parts right
        </text>
        <text className="chart-tick" x={4} y={12}>
          new part right
        </text>
        <rect className="fg-goal" x={x(0.94)} y={y(1) - 5} width={x(1) - x(0.94) + 5} height={y(0.95) - y(1) + 5} />
        <path className="fg-mix" d={path(mixes)} />
        <path className="fg-line" data-later="" d={path(way)} />
        <path className="fg-line" d={path(way.slice(0, Math.floor(stage) + 1))} />
        <circle className="fg-now" cx={x(oldScore(score))} cy={y(score[3]!)} r={5.5} />
      </svg>
      <p className="viz-axis-text">It starts at the right. The best place is the corner at the top right.</p>
    </div>
  );
}

function NetworksFigure({ networks, seed }: { networks: readonly ForgetScore[]; seed: number }) {
  const tip = useTooltip();
  const [W, H] = [372, 250];
  const x = (v: number) => 16 + v * (W - 32);
  const ready = networks.length === NETWORKS;
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">Luck, or a good method?</h2>
      <ul className="viz-legend">
        <li data-fg="old">old parts</li>
        <li data-fg="new">new part</li>
      </ul>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={networks.map((n, i) => `Network ${i + 1}: ${pct(n.old)} and ${pct(n.fresh)}`).join(". ")}>
        {[0, 0.5, 1].map((v) => (
          <g key={v}>
            <path className="chart-grid" d={`M${x(v)} 14V${H - 40}`} />
            <text className="chart-tick" x={x(v)} y={H - 24} textAnchor={v === 0 ? "start" : v === 1 ? "end" : "middle"}>
              {pct(v)}
            </text>
          </g>
        ))}
        <text className="chart-tick" x={W / 2} y={H - 5} textAnchor="middle">
          right
        </text>
        {(["old", "fresh"] as const).map((kind, row) => {
          const y = 72 + row * 92;
          const all = networks.map((n) => n[kind]);
          return (
            <g key={kind}>
              <text className="fg-note" x={x(0)} y={y - 32}>
                {row ? "new part" : "old parts"}, {ready ? `mean ${pct(mean(all), 1)}` : `training ${networks.length + 1} of ${NETWORKS}`}
              </text>
              {ready ? <path className="fg-mean" d={`M${x(mean(all))} ${y - 20}V${y + 20}`} /> : null}
              {all.map((v, i) => (
                <circle key={i} className="fg-net" data-kind={row ? "new" : "old"} data-on={i === seed ? "" : undefined} cx={x(v)} cy={y + (((i * 5) % 12) - 5.5) * 2.6} r={4.6} onPointerMove={tip.show(`Network ${i + 1}: ${pct(v)} of the ${row ? "new part" : "old parts"} right`)} onPointerLeave={tip.hide} />
              ))}
            </g>
          );
        })}
      </svg>
      <p className="viz-axis-text">One dot per network. The ringed one is shown above.</p>
      {tip.node}
    </div>
  );
}
