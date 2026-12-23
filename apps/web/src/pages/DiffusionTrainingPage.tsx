import * as React from "react";
import { FLOW_GRID, drawFlowExample, exactFlow, flowCell, flowFloor, flowLoss, sampleFlow, seededRandom, trainFlow, type Data1d } from "@glassbox/inference-core";
import { Segmented, Slider } from "../components/controls";
import { Lesson, type LessonStep } from "../components/Lesson";
import { useTooltip } from "../components/Tooltip";
import { VisualizerPage } from "../components/VisualizerPage";
import { EXERCISES } from "../practice-files";
import { resolveCompute } from "../study/StageView";
import { IMAGE_TRACK, defaultImageCtx } from "../study/image";
import { go } from "../study/route";
import "./viz.css";

const STAGES = IMAGE_TRACK.stages.filter((stage) => stage.id === "train" || stage.id === "schedule");
const QUESTIONS = STAGES.flatMap((stage) => stage.questions);
const COMPUTE = STAGES.flatMap((stage) => (stage.compute ?? []).map((q) => resolveCompute(q, defaultImageCtx())));

const SIGMA = 0.25;
const EVERY = 500;
const SNAPSHOTS = 80;
const RATES = [0.02, 0.05, 0.1, 0.3, 0.8];
const EVAL = { count: 3000, seed: 99 };
const SAMPLES = 500;
const STEPS = 20;
const n = (x: number) => x.toLocaleString("en-US");
const pct = (x: number) => `${(x * 100).toFixed(0)}%`;
const signed = (x: number) => `${x < 0 ? "−" : "+"}${Math.abs(x).toFixed(2)}`;

interface State {
  /** Percent of the data in the lower group. */
  low: number;
  rate: number;
  /** Which snapshot of training is shown. */
  at: number;
  view: "learned" | "perfect";
  example: number;
}

export function DiffusionTrainingPage({ tab }: { tab: string | null }) {
  const [s, setS] = React.useState<State>({ low: 70, rate: 0.1, at: 0, view: "learned", example: 1 });
  const [playing, setPlaying] = React.useState(false);
  const set = (patch: Partial<State>) => setS((prev) => ({ ...prev, ...patch }));
  const to = (patch: Partial<State>) => {
    setPlaying(false);
    set(patch);
  };

  const data = React.useMemo<Data1d>(() => ({ blobs: [{ centre: -1.5, weight: s.low / 100 }, { centre: 1.5, weight: 1 - s.low / 100 }], sigma: SIGMA }), [s.low]);
  const run = React.useMemo(() => {
    const { examples, tables } = trainFlow(data, EVERY * SNAPSHOTS, s.rate, 1, EVERY);
    return { examples, tables, losses: tables.map((table) => flowLoss(table, data, EVAL.count, EVAL.seed)) };
  }, [data, s.rate]);
  const floor = React.useMemo(() => flowFloor(data, EVAL.count, EVAL.seed), [data]);
  const perfect = React.useMemo(() => {
    const { xMin, xMax, columns, rows } = FLOW_GRID;
    return Float64Array.from({ length: rows * columns }, (_, i) => exactFlow(xMin + (((i % columns) + 0.5) / columns) * (xMax - xMin), (Math.floor(i / columns) + 0.5) / rows, data));
  }, [data]);
  const table = s.view === "perfect" ? perfect : run.tables[s.at]!;
  const paths = React.useMemo(() => sampleFlow(table, SAMPLES, STEPS, 7), [table]);
  const ends = paths.map((path) => path[STEPS]!);
  const near = ends.filter((x) => data.blobs.some((b) => Math.abs(x - b.centre) < 3 * SIGMA)).length / SAMPLES;
  const lower = ends.filter((x) => x < 0).length / SAMPLES;
  const loss = s.view === "perfect" ? floor : run.losses[s.at]!;

  React.useEffect(() => {
    if (!playing) return;
    if (s.at >= SNAPSHOTS) {
      setPlaying(false);
      return;
    }
    const timer = window.setTimeout(() => setS((prev) => ({ ...prev, at: prev.at + 1 })), 90);
    return () => window.clearTimeout(timer);
  }, [playing, s.at]);

  const example = drawFlowExample(seededRandom(1000 + s.example), data);
  const guess = table[flowCell(example.x, example.t)]!;

  const steps: LessonStep[] = [
    {
      title: "Hide the answer, ask for it back",
      body: (
        <>
          <p>
            Training a diffusion model takes one trick. Take a real data point, mix in some noise, and show the model only the mixture. Ask it which way the noise is.
          </p>
          <p>The panel “One training example” shows a single exercise of this kind. The model sees the mixture and the time, never the data or the noise.</p>
        </>
      ),
      tries: [
        { label: "Another example", run: () => set({ example: s.example + 1 }) },
        { label: "Untrained", run: () => to({ low: 70, rate: 0.1, at: 0, view: "learned" }), on: s.at === 0 },
      ],
      watch: "The time t. Near 0 the mixture is almost pure data; near 1 it is almost pure noise.",
    },
    {
      title: "Watch the map fill in",
      body: (
        <>
          <p>
            The coloured map is the whole model. Each cell holds one number: which way to move from that position at that time. Blue is up, orange is down. Every example nudges one cell toward its
            answer.
          </p>
          <p>The lines are new points being generated, from noise on the left to data on the right.</p>
        </>
      ),
      tries: [
        { label: "Train", run: () => (set({ low: 70, rate: 0.1, at: 0, view: "learned" }), setPlaying(true)) },
        { label: "Fully trained", run: () => to({ low: 70, rate: 0.1, at: SNAPSHOTS, view: "learned" }), on: s.at === SNAPSHOTS && s.view === "learned" },
      ],
      watch: "The lines start out flat, then bend into two bundles. Nobody told the model there were two groups.",
    },
    {
      title: "The loss does not go to zero",
      body: (
        <>
          <p>
            Many different pairs of data and noise make the same mixture, so no model can know which one it was. The best it can do is predict the <b>average</b> answer, and that still leaves an error.
          </p>
          <p>The dashed line is the loss of a perfect model. So a flat loss curve does not mean training has failed. For diffusion models, look at the samples.</p>
        </>
      ),
      tries: [
        { label: "Trained", run: () => to({ low: 70, rate: 0.1, at: SNAPSHOTS, view: "learned" }), on: s.view === "learned" && s.at === SNAPSHOTS },
        { label: "Perfect model", run: () => to({ low: 70, view: "perfect" }), on: s.view === "perfect" },
      ],
      watch: "The two maps look alike. The learned one is grainier, most of all in cells that few examples reach.",
    },
    {
      title: "It learns the proportions too",
      body: (
        <>
          <p>
            The model learns the whole distribution, not just the typical cases. If 70% of the data is in one group, about 70% of what it generates should be too.
          </p>
          <p>This also means it copies the imbalances in its training data. If one kind of picture is rare in training, it will be rare in what the model makes.</p>
        </>
      ),
      tries: [50, 70, 90].map((low) => ({ label: `${low}% in the lower group`, run: () => to({ low, rate: 0.1, at: SNAPSHOTS, view: "learned" }), on: s.low === low })),
      watch: "“In the lower group” compared with the share you set. It is close, not exact, because the model is trained on a limited number of examples.",
    },
    {
      title: "The learning rate limits precision",
      body: (
        <>
          <p>
            Every answer the model is shown is noisy. With a high <b>learning rate</b> each cell jumps to the latest answer. With a low one it averages many, but takes longer.
          </p>
          <p>That is why training runs start with a higher rate and lower it toward the end.</p>
        </>
      ),
      tries: [0.02, 0.1, 0.8].map((rate) => ({ label: `Rate ${rate}`, run: () => to({ low: 70, rate, at: SNAPSHOTS, view: "learned" }), on: s.rate === rate })),
      watch: "At 0.8 the map is speckled and the loss stays far above the dashed line. Most points still land near the data, but in lumps instead of a smooth spread.",
    },
  ];

  return (
    <VisualizerPage
      route="diffusion-training"
      tab={tab}
      name="Diffusion training"
      eyebrow="Training · Visualizer"
      title="A diffusion model learns by guessing the noise it was given."
      lede="This one learns numbers instead of images, so you can see all of it at once. Train it in your browser and watch it discover that its data comes in two groups."
      code={{
        title: "Training and sampling, in plain Python",
        body: (
          <>
            <code>make_example</code> hides a data point in noise, <code>train</code> learns to predict the direction, and <code>sample</code> generates. This is the reference answer to the exercise in the
            Practice tab, so try that first if you want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.diffusionTraining}
      questions={QUESTIONS}
      compute={COMPUTE}
    >
      {(learning) => (
        <>
          <div className="lab" data-learning={learning ? "" : undefined}>
            <aside className="panel controls" aria-label="Training settings">
              <Slider label="Data in the lower group" value={s.low} min={10} max={90} step={10} display={`${s.low}%`} hint="The data: numbers near −1.5 and near +1.5." onChange={(low) => set({ low })} />
              <Slider label="Learning rate" value={RATES.indexOf(s.rate)} min={0} max={RATES.length - 1} display={`${s.rate}`} onChange={(i) => set({ rate: RATES[i]! })} />
              <Slider label="Examples seen" value={s.at} min={0} max={SNAPSHOTS} display={n(run.examples[s.at]!)} onChange={(at) => to({ at, view: "learned" })} />
              <div className="tries">
                <button type="button" className="try" onClick={() => (playing ? setPlaying(false) : (set({ view: "learned", at: s.at >= SNAPSHOTS ? 0 : s.at }), setPlaying(true)))}>
                  {playing ? "Pause" : s.at >= SNAPSHOTS ? "Train again" : "Train"}
                </button>
                <button type="button" className="try" onClick={() => to({ at: 0, view: "learned" })} disabled={s.at === 0 && s.view === "learned"}>
                  Reset
                </button>
              </div>
              <Segmented label="Show" value={s.view} options={[{ value: "learned", label: "Learned" }, { value: "perfect", label: "Perfect" }]} onChange={(view) => to({ view })} />
              <p className="ctl-hint">“Perfect” is the exact best answer, from a formula.</p>
            </aside>

            <section className="viz-main" aria-label="Diffusion training">
              <FlowMap table={table} paths={paths} ends={ends} data={data} />
              <dl className="viz-stats">
                <div>
                  <dt>Loss</dt>
                  <dd>
                    {loss.toFixed(2)}
                    <small>a perfect model gets {floor.toFixed(2)}</small>
                  </dd>
                </div>
                <div>
                  <dt>Look like the data</dt>
                  <dd>
                    {pct(near)}
                    <small>of {SAMPLES} generated points</small>
                  </dd>
                </div>
                <div>
                  <dt>In the lower group</dt>
                  <dd>
                    {pct(lower)}
                    <small>{s.low}% of the data is</small>
                  </dd>
                </div>
                <div>
                  <dt>Model size</dt>
                  <dd>
                    {FLOW_GRID.rows * FLOW_GRID.columns}
                    <small>numbers, one per cell</small>
                  </dd>
                </div>
              </dl>
              <FlowLossChart examples={run.examples} losses={run.losses} floor={floor} at={s.at} onPick={(at) => to({ at, view: "learned" })} />
            </section>

            {learning ? <Lesson label="Lesson: training a diffusion model" steps={steps} onClose={() => go("diffusion-training")} /> : null}
          </div>

          <div className="below">
            <section className="panel" aria-labelledby="dt-example">
              <h2 id="dt-example">
                One training example <span className="tag">calculated</span>
              </h2>
              <dl className="viz-facts">
                <dt>data</dt>
                <dd>{signed(example.data)}, a real data point (hidden from the model)</dd>
                <dt>noise</dt>
                <dd>{signed(example.noise)}, a random number (hidden from the model)</dd>
                <dt>time t</dt>
                <dd>{example.t.toFixed(2)}, picked at random</dd>
                <dt>mixture</dt>
                <dd>
                  {(1 - example.t).toFixed(2)} × {signed(example.data)} + {example.t.toFixed(2)} × {signed(example.noise)} = <b>{signed(example.x)}</b>
                </dd>
                <dt>right answer</dt>
                <dd>
                  noise − data = <b>{signed(example.target)}</b>
                </dd>
                <dt>model says</dt>
                <dd>
                  <b>{signed(guess)}</b>, so the squared error is {((guess - example.target) ** 2).toFixed(2)}
                </dd>
              </dl>
              <div className="tries" style={{ marginTop: 14 }}>
                <button type="button" className="try" onClick={() => set({ example: s.example + 1 })}>
                  Another example
                </button>
              </div>
            </section>
            <section className="panel" aria-labelledby="dt-real">
              <h2 id="dt-real">How this differs from a real model</h2>
              <dl className="viz-facts">
                <dt>the model</dt>
                <dd>A table here. A real one is a network, because a table over all possible images could never be filled.</dd>
                <dt>the data</dt>
                <dd>One number here. Usually a compressed image (a latent), with a caption as an extra input.</dd>
                <dt>the target</dt>
                <dd>“Noise minus data” is the flow-matching form used by SD3 and Flux. Older models predict the noise itself.</dd>
                <dt>the same</dt>
                <dd>Mixing data with noise at a random time, predicting, and averaging the squared error.</dd>
              </dl>
            </section>
          </div>
        </>
      )}
    </VisualizerPage>
  );
}

/* ── The model as a map, with generated points running through it ────── */

function FlowMap({ table, paths, ends, data }: { table: Float64Array; paths: readonly (readonly number[])[]; ends: readonly number[]; data: Data1d }) {
  const tip = useTooltip();
  const W = 720;
  const H = 372;
  const M = { left: 40, top: 20, bottom: 40 };
  const MAP = 500;
  const HIST = 150;
  const { xMin, xMax, columns, rows } = FLOW_GRID;
  const plotH = H - M.top - M.bottom;
  const y = (x: number) => M.top + ((xMax - x) / (xMax - xMin)) * plotH;
  const cw = MAP / rows;
  const ch = plotH / columns;
  const histX = M.left + MAP + 18;
  const bins = Array.from({ length: columns }, (_, i) => ends.filter((x) => Math.min(columns - 1, Math.max(0, Math.floor(((x - xMin) / (xMax - xMin)) * columns))) === i).length / ends.length);
  const binWidth = (xMax - xMin) / columns;
  const density = (x: number) => data.blobs.reduce((sum, b) => sum + (b.weight * Math.exp(-((x - b.centre) ** 2) / (2 * data.sigma ** 2))) / (data.sigma * Math.sqrt(2 * Math.PI)), 0) * binWidth;
  const curve = Array.from({ length: 141 }, (_, i) => xMin + (i / 140) * (xMax - xMin));
  const peak = Math.max(...bins, ...curve.map(density));
  const over = (event: React.PointerEvent<SVGRectElement>) => {
    const box = event.currentTarget.getBoundingClientRect();
    const t = Math.min(0.999, Math.max(0, 1 - (event.clientX - box.left) / box.width));
    const x = xMax - ((event.clientY - box.top) / box.height) * (xMax - xMin);
    const v = -table[flowCell(x, t)]!;
    tip.show(`t = ${t.toFixed(2)}, position ${signed(x)}: move ${Math.abs(v) < 0.005 ? "nowhere" : `${v > 0 ? "up" : "down"} at speed ${Math.abs(v).toFixed(2)}`}`)(event);
  };
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">
        The whole model, and what it generates <span className="tag">trained in your browser</span>
      </h2>
      <ul className="viz-legend">
        <li data-key="weights">move up</li>
        <li data-key="kv">move down</li>
        <li data-key="path">generated points</li>
        <li data-key="curve">true data</li>
      </ul>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="A map of the learned direction for each time and position, with generated points moving from noise on the left to data on the right.">
        {Array.from(table, (v, i) => {
          const share = Math.min(1, Math.abs(v) / 3.5);
          return share < 0.01 ? null : (
            <rect
              key={i}
              x={M.left + MAP - (Math.floor(i / columns) + 1) * cw}
              y={M.top + plotH - ((i % columns) + 1) * ch}
              width={cw + 0.4}
              height={ch + 0.4}
              style={{ fill: `color-mix(in srgb, var(--data-${v < 0 ? 1 : 2}) ${(share * 85).toFixed(0)}%, var(--anatomy-face))` }}
            />
          );
        })}
        <rect className="flow-frame" x={M.left} y={M.top} width={MAP} height={plotH} />
        <svg x={M.left} y={M.top} width={MAP} height={plotH} viewBox={`${M.left} ${M.top} ${MAP} ${plotH}`}>
          {paths.slice(0, 45).map((path, i) => (
            <path key={i} className="flow-path" d={path.map((x, k) => `${k ? "L" : "M"}${(M.left + (k / (path.length - 1)) * MAP).toFixed(1)} ${y(x).toFixed(1)}`).join(" ")} />
          ))}
        </svg>
        <rect className="chart-hit" x={M.left} y={M.top} width={MAP} height={plotH} onPointerMove={over} onPointerLeave={tip.hide} />
        {[-3, -1.5, 0, 1.5, 3].map((v) => (
          <text key={v} className="chart-tick" x={M.left - 7} y={y(v) + 4} textAnchor="end">
            {v < 0 ? `−${-v}` : v}
          </text>
        ))}
        {bins.map((share, i) => (
          <rect key={i} className="flow-bin" x={histX} y={M.top + plotH - (i + 1) * ch + 0.5} width={(share / peak) * HIST} height={ch - 1} />
        ))}
        <path className="flow-density" d={curve.map((x, i) => `${i ? "L" : "M"}${(histX + (density(x) / peak) * HIST).toFixed(1)} ${y(x).toFixed(1)}`).join(" ")} />
        <text className="chart-tick" x={M.left} y={H - M.bottom + 17}>
          noise, t = 1
        </text>
        <text className="chart-tick" x={M.left + MAP} y={H - M.bottom + 17} textAnchor="end">
          data, t = 0
        </text>
        <text className="chart-tick" x={histX} y={H - M.bottom + 17}>
          {ends.length} results
        </text>
        <text className="viz-axis-label" x={M.left + MAP / 2} y={H - 6} textAnchor="middle">
          TIME, READ LEFT TO RIGHT
        </text>
      </svg>
      {tip.node}
    </div>
  );
}

/* ── Loss against examples seen ──────────────────────────────────────── */

function FlowLossChart({ examples, losses, floor, at, onPick }: { examples: readonly number[]; losses: readonly number[]; floor: number; at: number; onPick: (at: number) => void }) {
  const tip = useTooltip();
  const W = 720;
  const H = 190;
  const M = { left: 40, right: 96, top: 10, bottom: 38 };
  const last = examples.length - 1;
  const yMax = Math.max(4, Math.ceil(Math.max(...losses)));
  const x = (i: number) => M.left + (i / last) * (W - M.left - M.right);
  const y = (v: number) => H - M.bottom - (v / yMax) * (H - M.top - M.bottom);
  const index = (event: React.PointerEvent<SVGRectElement> | React.MouseEvent<SVGRectElement>) => {
    const box = event.currentTarget.getBoundingClientRect();
    return Math.round(Math.min(1, Math.max(0, (event.clientX - box.left) / box.width)) * last);
  };
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">Loss on fresh examples</h2>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Loss ${losses[at]!.toFixed(2)} after ${n(examples[at]!)} examples. A perfect model gets ${floor.toFixed(2)}.`}>
        {Array.from({ length: yMax + 1 }, (_, i) => i).map((v) => (
          <g key={v}>
            <path className="chart-grid" d={`M${M.left} ${y(v)} H${W - M.right}`} />
            <text className="chart-tick" x={M.left - 8} y={y(v) + 4} textAnchor="end">
              {v}
            </text>
          </g>
        ))}
        {[0, 20, 40, 60, 80].map((i) => (
          <text key={i} className="chart-tick" x={x(i)} y={H - M.bottom + 17} textAnchor="middle">
            {n(examples[i]!)}
          </text>
        ))}
        <text className="viz-axis-label" x={M.left} y={H - 4}>
          EXAMPLES SEEN
        </text>
        <path className="chart-ref" d={`M${M.left} ${y(floor)} H${W - M.right}`} />
        <text className="chart-ref-text" x={W - M.right + 8} y={y(floor) + 4}>
          perfect {floor.toFixed(2)}
        </text>
        <path className="chart-line" data-series="1" d={losses.slice(0, at + 1).map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)} ${y(v).toFixed(1)}`).join(" ")} />
        <circle className="chart-dot" data-series="1" cx={x(at)} cy={y(losses[at]!)} r={5} />
        <rect className="chart-hit" style={{ cursor: "pointer" }} x={M.left} y={M.top} width={W - M.left - M.right} height={H - M.top - M.bottom} onClick={(e) => onPick(index(e))} onPointerMove={(e) => tip.show(`${n(examples[index(e)]!)} examples · loss ${losses[index(e)]!.toFixed(2)}`)(e)} onPointerLeave={tip.hide} />
      </svg>
      {tip.node}
    </div>
  );
}
