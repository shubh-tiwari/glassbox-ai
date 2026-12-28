import * as React from "react";
import { bestSaveInterval, CLUSTER, CLUSTER_GOALS, CLUSTER_MODELS, clusterLinks, hoursToFailure, judgeCluster, lostShare, ringSum, runCluster, type ClusterDesign, type ClusterMemory, type ClusterModel, type ClusterRun, type Neighbours, type Sharding, type Work } from "@glassbox/inference-core";
import { Segmented } from "../components/controls";
import { Lesson, type LessonStep } from "../components/Lesson";
import { PlayerBar, usePlayer } from "../components/motion";
import { useTooltip } from "../components/Tooltip";
import { VisualizerPage } from "../components/VisualizerPage";
import { EXERCISES } from "../practice-files";
import { MANY_GPUS_STAGE } from "../study/many-gpus";
import { go } from "../study/route";
import "./viz.css";
import "./many-gpus.css";

const OPEN: ClusterDesign = { model: "70B", copies: 4, matrix: 1, stages: 8, pieces: 4, sharding: "none", recompute: false, neighbours: "matrix" };
const SINGLE: ClusterDesign = { ...OPEN, model: "3B", copies: 1, matrix: 1, stages: 1, pieces: 64 };
const EIGHT: ClusterDesign = { ...SINGLE, model: "8B", copies: 8, pieces: 8 };
const MIXED: ClusterDesign = { ...OPEN, matrix: 8, stages: 1, pieces: 16, sharding: "optimizer" };
const same = (a: ClusterDesign, b: ClusterDesign) => (Object.keys(OPEN) as (keyof ClusterDesign)[]).every((k) => a[k] === b[k]);
const SHARDING: Readonly<Record<Sharding, string>> = { none: "Every copy", optimizer: "Share optimizer", all: "Share all" };
const PARTS: readonly (readonly [Exclude<keyof ClusterMemory, "total">, string])[] = [
  ["weights", "weights"],
  ["gradients", "gradients"],
  ["optimizer", "optimizer"],
  ["kept", "kept for the way back"],
];
const KINDS: Readonly<Record<Work["kind"], string>> = { forward: "forward", backward: "backward", matrix: "sums over shared matrices", copies: "exchange between copies", stages: "sends to the next layers" };
const gb = (bytes: number) => `${(bytes / 1e9).toFixed(1)} GB`;
const percent = (v: number) => `${Math.round(v * 100)}%`;
const secs = (v: number) => `${v.toFixed(v < 1 ? 2 : 1)} s`;
const powers = (to: number) => Array.from({ length: Math.log2(to) + 1 }, (_, i) => 2 ** i).map((value) => ({ value, label: String(value) }));

export function ManyGpusPage({ tab }: { tab: string | null }) {
  const player = usePlayer(12);
  const [design, setDesign] = React.useState<ClusterDesign>(OPEN);
  const change = (patch: Partial<ClusterDesign>) => (player.finish(), setDesign((d) => ({ ...d, ...patch })));
  const run = React.useMemo(() => runCluster(design), [design]);
  const { run: judged, met } = React.useMemo(() => judgeCluster(design), [design]);
  const now = player.t * run.seconds;

  const preset = (label: string, d: ClusterDesign) => ({ label, run: () => (setDesign(d), player.show(0, 1)), on: same(design, d) });

  const goals = [
    { text: `a step takes at most ${CLUSTER_GOALS.seconds} seconds`, now: `${judged.seconds.toFixed(1)} s` },
    { text: `at most ${CLUSTER_GOALS.gpus} GPUs`, now: String(judged.gpus) },
    { text: `at most ${CLUSTER_GOALS.memory / 1e9} GB on each GPU, to leave room for longer texts`, now: gb(judged.memory.total) },
    { text: `GPUs wait at most ${percent(CLUSTER_GOALS.waiting)} of the time`, now: `${(judged.share.waiting * 100).toFixed(1)}%` },
  ];

  const steps: LessonStep[] = [
    {
      title: "Same model, other data",
      body: (
        <>
          <p>The simplest split: every GPU gets a copy of the model and its own part of the texts. In the end they add up their gradients, so all copies change in the same way.</p>
          <p>
            The sum goes round a <b>ring</b>. Each GPU only talks to the next one, and all links are busy at once.
          </p>
        </>
      ),
      tries: [preset("1 GPU", SINGLE), preset("8 copies", { ...SINGLE, copies: 8, pieces: 8 }), preset("64 copies", { ...SINGLE, copies: 64 })],
      watch: "8 copies are 7.9 times as fast. 64 copies are only 27.9 times as fast: each has less to compute, but the sum stays as long, and now crosses between machines.",
    },
    {
      title: "Cut the matrices",
      body: (
        <>
          <p>An 8B model does not fit on one of these GPUs, and copying it eight times does not help. So cut every matrix into columns or rows, and give each GPU a part.</p>
          <p>No GPU has a full result now. They must add up their parts twice in every layer, on the way there and on the way back. That needs very fast links.</p>
        </>
      ),
      tries: [preset("8 copies", EIGHT), preset("Cut by 8", { ...EIGHT, copies: 1, matrix: 8 }), preset("Cut by 16", { ...EIGHT, copies: 1, matrix: 16 })],
      watch: "Memory falls from 146.3 to 34.3 GB, with a speed-up of 6.0. Cut by 16, the group no longer fits into one machine, and the speed-up drops to 2.4.",
    },
    {
      title: "Cut between the layers",
      body: (
        <>
          <p>Or give each GPU some of the layers. Little has to be sent, but the last one waits for the first, and on the way back the first waits for the last.</p>
          <p>Cutting the data into small pieces helps: while the last GPU works on piece 1, the first is busy with piece 8.</p>
        </>
      ),
      tries: [preset("1 piece", { ...EIGHT, copies: 1, stages: 8, pieces: 1 }), preset("4 pieces", { ...EIGHT, copies: 1, stages: 8, pieces: 4 }), preset("64 pieces", { ...EIGHT, copies: 1, stages: 8, pieces: 64 })],
      watch: "Look at the empty parts of the timeline. GPUs wait 88% of the time with 1 piece, 64% with 4 and 10% with 64.",
    },
    {
      title: "Store it only once",
      body: (
        <>
          <p>With copies, the optimizer’s numbers are stored on every GPU, and they take most of the memory. Each GPU can look after one part instead. This is called ZeRO.</p>
          <p>Sharing out the weights as well (FSDP) saves more, but they must be collected before each use. And what is kept for the way back can be calculated again instead.</p>
        </>
      ),
      tries: [preset("Every copy", EIGHT), preset("Share optimizer", { ...EIGHT, sharding: "optimizer" }), preset("Share all", { ...EIGHT, sharding: "all" }), preset("… and recompute", { ...EIGHT, sharding: "all", recompute: true })],
      watch: "146.3 GB, then 62.3 at the same speed. Sharing all takes 35.3 GB, but the speed-up falls from 7.9 to 6.6. With recomputing it is 18.6 GB and 5.2.",
    },
    {
      title: "Neighbours who talk a lot",
      body: (
        <>
          <p>A 70B model needs several splits at once. Now it matters who sits next to whom, since links inside a machine are 8 times as fast here as those between machines.</p>
          <p>GPUs that share matrices talk in every layer. Copies talk once per step. So who should share a machine?</p>
        </>
      ),
      tries: [preset("Matrices together", MIXED), preset("Copies together", { ...MIXED, neighbours: "data" })],
      watch: "The same 32 GPUs with the same work: 11.0 seconds for a step, or 22.1 when the copies sit together. Sending takes 22% or 61% of the time.",
    },
  ];

  return (
    <VisualizerPage
      route="many-gpus"
      tab={tab}
      name="Training on many GPUs"
      title="Split the work, not the result."
      lede="One GPU is too small and too slow. Split the data, the matrices or the layers over many, and see who computes, who sends and who waits."
      code={{
        title: "Three ways to split, in NumPy",
        body: (
          <>
            A small network is trained in pieces, and the gradients must come out exactly as on one GPU: <code>data_parallel_gradient</code>, <code>ring_sum</code>, <code>tensor_parallel_gradient</code> and <code>pipeline_schedule</code>. This is the
            reference answer to the exercise in the Practice tab, so try that first if you want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.manyGpus}
      questions={MANY_GPUS_STAGE.questions}
      compute={MANY_GPUS_STAGE.compute}
    >
      {(learning) => (
        <>
          <div className="lab" data-learning={learning ? "" : undefined}>
            <aside className="panel controls" aria-label="The split">
              <Segmented label="Model, parameters" value={design.model} options={(Object.keys(CLUSTER_MODELS) as ClusterModel[]).map((value) => ({ value, label: value }))} onChange={(model) => change({ model })} />
              <Segmented label="Copies, each with other data" value={design.copies} options={powers(64)} onChange={(copies) => change({ copies })} />
              <Segmented label="Cut every matrix by" value={design.matrix} options={powers(16)} onChange={(matrix) => change({ matrix })} />
              <Segmented label="Cut the layers by" value={design.stages} options={powers(16)} onChange={(stages) => change({ stages })} />
              <Segmented label="Pieces of data per copy" value={run.pieces} options={powers(64).map((o) => ({ ...o, disabled: o.value * design.copies > CLUSTER.sequences, ...(o.value * design.copies > CLUSTER.sequences ? { title: "A piece needs at least one of the 64 texts" } : {}) }))} onChange={(pieces) => change({ pieces })} />
              <Segmented label="Stored in" value={design.sharding} options={(Object.keys(SHARDING) as Sharding[]).map((value) => ({ value, label: { none: "Each copy", optimizer: "Opt. once", all: "All once" }[value], title: SHARDING[value], disabled: design.copies === 1 }))} onChange={(sharding) => change({ sharding })} />
              <Segmented label="For the way back" value={design.recompute ? "again" : "keep"} options={[{ value: "keep", label: "Keep it" }, { value: "again", label: "Recompute" }]} onChange={(v) => change({ recompute: v === "again" })} />
              <Segmented label="Together in a machine" value={design.neighbours} options={(["matrix", "data"] as Neighbours[]).map((value) => ({ value, label: value === "matrix" ? "Matrix parts" : "Copies" }))} onChange={(neighbours) => change({ neighbours })} />
              <div className="tries">
                <button type="button" className="try" onClick={() => (setDesign(OPEN), player.show(0, 1))}>
                  Reset
                </button>
              </div>
            </aside>

            <section className="viz-main" aria-label="One training step">
              <PlayerBar player={player} label="One step">
                {player.t >= 1 ? (
                  <>
                    Step done after <b>{run.seconds.toFixed(2)} s</b> on {run.gpus} GPU{run.gpus > 1 ? "s" : ""}, {run.speedup.toFixed(1)} times as fast as one
                  </>
                ) : (
                  <>
                    <b>{now.toFixed(2)} s</b> of one training step on {run.gpus} GPU{run.gpus > 1 ? "s" : ""}
                  </>
                )}
              </PlayerBar>
              <TimelineFigure design={design} run={run} now={now} />
              <dl className="viz-stats">
                <div>
                  <dt>Speed-up</dt>
                  <dd>
                    {run.speedup.toFixed(1)}×<small>with {run.gpus} GPU{run.gpus > 1 ? "s" : ""}</small>
                  </dd>
                </div>
                <div data-status={run.share.useful < 0.5 ? "bad" : undefined}>
                  <dt>Useful work</dt>
                  <dd>
                    {percent(run.share.useful)}
                    <small>{run.share.again > 0 ? `and ${percent(run.share.again)} computed again` : "of the GPUs’ time"}</small>
                  </dd>
                </div>
                <div>
                  <dt>Sending and waiting</dt>
                  <dd>
                    {percent(run.share.sending)} and {percent(run.share.waiting)}
                    <small>of the GPUs’ time</small>
                  </dd>
                </div>
                <div data-status={run.fits ? undefined : "bad"}>
                  <dt>Memory of each GPU</dt>
                  <dd>
                    {gb(run.memory.total)}
                    <small>{run.fits ? "fits" : "does not fit"} into 80 GB</small>
                  </dd>
                </div>
              </dl>
              <div className="viz-pair">
                <RingFigure copies={design.copies} t={player.t} />
                <MemoryFigure design={design} />
              </div>
              <div className="viz-pair">
                <MachineFigure design={design} />
                <SpeedFigure design={design} run={run} />
              </div>
            </section>

            {learning ? <Lesson label="Lesson: training on many GPUs" steps={steps} onClose={() => go("many-gpus")} /> : null}
          </div>
          <div className="below">
            <section className="panel" aria-labelledby="mg-goals">
              <h2 id="mg-goals">
                Train the 70B model: {met.filter(Boolean).length} of {goals.length} goals met
              </h2>
              <ul className="goals">
                {goals.map((g, i) => (
                  <li key={g.text} data-ok={met[i] ? "" : undefined}>
                    <span aria-label={met[i] ? "met" : "not met"}>{met[i] ? "✓" : "✗"}</span>
                    {g.text}
                    <b>{g.now}</b>
                  </li>
                ))}
              </ul>
              <p className="viz-axis-text">Your split is always tested with the 70B model, whatever is on screen. Several splits pass. What do they all have in common?</p>
            </section>
            <section className="panel" aria-labelledby="mg-paper">
              <h2 id="mg-paper">
                On paper <span className="tag">calculated</span>
              </h2>
              <PaperFacts />
            </section>
          </div>
        </>
      )}
    </VisualizerPage>
  );
}

function PaperFacts() {
  const save = 5 / 60;
  const failure = hoursToFailure(16_384);
  const every = bestSaveInterval(save, failure);
  return (
    <dl className="viz-facts">
      <dt>a ring</dt>
      <dd>n GPUs send 2(n − 1) chunks of 1/n each: at most twice the data, however many there are</dd>
      <dt>memory</dt>
      <dd>
        2 bytes for a weight, 2 for its gradient and 12 for the optimizer: 70B × 16 = <b>1,120 GB</b> before any text is read
      </dd>
      <dt>failures</dt>
      <dd>
        If a GPU lasts 50,000 hours, one of 16,384 breaks every <b>{failure.toFixed(1)} hours</b>. With 5 minutes for a save, save every {(every * 60).toFixed(0)} minutes. Even then {percent(lostShare(every, save, failure))} of the time is lost, so saves must be faster
      </dd>
      <dt>assumed</dt>
      <dd>A GPU does 4 × 10¹⁴ useful operations a second and has 80 GB. It sends 400 GB a second inside its machine of 8, and 50 to others. A step reads 64 texts of 4,096 tokens</dd>
      <dt>simplified</dt>
      <dd>GPUs here compute or send, never both. Real software overlaps them and hides part of the sending</dd>
    </dl>
  );
}

/* ── Who computes, sends and waits ───────────────────────────────────── */

const TW = 764;
const TH = 292;
const TM = { left: 150, right: 12, top: 22, bottom: 30 };
const SEND: ReadonlySet<Work["kind"]> = new Set(["matrix", "copies", "stages"]);

/** Only redrawn when the design changes: the clock moves a window over it. */
const Bars = React.memo(function Bars({ run, rows, height }: { run: ClusterRun; rows: readonly { readonly stage: number; readonly y: number }[]; height: number }) {
  const x = (t: number) => TM.left + (t / run.seconds) * (TW - TM.left - TM.right);
  const path = (test: (kind: Work["kind"]) => boolean) =>
    rows
      .flatMap((r) =>
        run.work
          .filter((w) => w.stage === r.stage && test(w.kind))
          .map((w) => {
            const width = x(w.to) - x(w.from);
            const gap = width > 4 ? 0.8 : 0; // a thin line between pieces, if there is room
            return `M${x(w.from).toFixed(2)} ${r.y}h${(width - gap).toFixed(2)}v${height}h${(gap - width).toFixed(2)}z`;
          }),
      )
      .join("");
  return (
    <>
      <path className="mg-work" data-kind="forward" d={path((k) => k === "forward")} />
      <path className="mg-work" data-kind="backward" d={path((k) => k === "backward")} />
      <path className="mg-work" data-kind="send" d={path((k) => SEND.has(k))} />
    </>
  );
});

function TimelineFigure({ design, run, now }: { design: ClusterDesign; run: ClusterRun; now: number }) {
  const tip = useTooltip();
  const clip = React.useId();
  const { stages, copies } = design;
  const layers = CLUSTER_MODELS[design.model].layers / stages;
  const count = Math.min(copies * stages, Math.max(8, stages));
  const pitch = Math.min(34, (TH - TM.top - TM.bottom) / count);
  const height = pitch - Math.min(5, pitch * 0.2);
  const rows = React.useMemo(() => Array.from({ length: count }, (_, i) => ({ copy: Math.floor(i / stages), stage: i % stages, y: TM.top + i * pitch })), [count, stages, pitch]);
  const width = TW - TM.left - TM.right;
  const x = (t: number) => TM.left + (t / run.seconds) * width;
  const ideal = run.alone / run.gpus;
  const each = (copies * stages * design.matrix) / count;
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">
        One training step <span className="tag">simulated</span>
      </h2>
      <ul className="viz-legend">
        <li data-mg="forward">forward</li>
        <li data-mg="backward">backward</li>
        <li data-mg="send">sending</li>
        <li data-mg="wait">waiting</li>
      </ul>
      <svg viewBox={`0 0 ${TW} ${TH}`} role="img" aria-label={`A step takes ${run.seconds.toFixed(2)} seconds: ${percent(run.share.useful)} useful work, ${percent(run.share.sending)} sending, ${percent(run.share.waiting)} waiting`}>
        <clipPath id={clip}>
          <rect x={TM.left} y={0} width={Math.max(0, x(now) - TM.left)} height={TH} />
        </clipPath>
        {rows.map((r) => (
          <g key={`${r.copy}-${r.stage}`}>
            <rect className="mg-track" x={TM.left} y={r.y} width={width} height={height} />
            <text className="mg-label" x={TM.left - 8} y={r.y + height / 2 + 4} textAnchor="end">
              {copies > 1 && stages < 9 ? `copy ${r.copy + 1}` : ""}
              {copies > 1 && stages > 1 && stages < 9 ? " · " : ""}
              {stages > 1 ? `${copies === 1 || stages > 8 ? "layers " : ""}${r.stage * layers + 1}–${(r.stage + 1) * layers}` : copies === 1 ? "all layers" : ""}
            </text>
          </g>
        ))}
        <g clipPath={`url(#${clip})`}>
          <Bars run={run} rows={rows} height={height} />
        </g>
        {run.gpus > 1 ? (
          <>
            <path className="mg-best" d={`M${x(ideal)} ${TM.top - 6}V${TH - TM.bottom}`} />
            <text className="mg-note" x={x(ideal) + (ideal > run.seconds * 0.7 ? -6 : 6)} y={TM.top - 9} textAnchor={ideal > run.seconds * 0.7 ? "end" : "start"}>
              if nobody sent or waited: {secs(ideal)}
            </text>
          </>
        ) : null}
        {now < run.seconds ? <path className="mg-head" d={`M${x(now)} ${TM.top - 3}V${TH - TM.bottom}`} /> : null}
        {[0, 0.25, 0.5, 0.75, 1].map((f) => (
          <text key={f} className="chart-tick" x={TM.left + f * width} y={TH - 10} textAnchor={f === 0 ? "start" : f === 1 ? "end" : "middle"}>
            {(f * run.seconds).toFixed(run.seconds < 10 ? 2 : 1)} s
          </text>
        ))}
        {rows.map((r) => (
          <rect
            key={`${r.copy}-${r.stage}`}
            className="chart-hit"
            x={TM.left}
            y={r.y}
            width={width}
            height={pitch}
            onPointerMove={(e) => {
              const box = e.currentTarget.getBoundingClientRect();
              const at = ((e.clientX - box.left) / box.width) * run.seconds;
              const w = at <= now ? run.work.find((v) => v.stage === r.stage && v.from <= at && at < v.to) : undefined;
              tip.show(at > now ? `${at.toFixed(2)} s: still to come` : w ? `${at.toFixed(2)} s: ${KINDS[w.kind]}, piece ${w.piece + 1} of ${run.pieces}` : `${at.toFixed(2)} s: waiting`)(e);
            }}
            onPointerLeave={tip.hide}
          />
        ))}
      </svg>
      <p className="viz-axis-text">
        {copies * stages > count ? `The first ${count} of ${copies * stages} rows. ` : ""}
        {design.matrix > 1 ? `Each row stands for the ${design.matrix} GPUs that share their matrices and work in step. ` : each > 1 ? "All copies do the same at the same time. " : ""}
        Sums inside a layer are drawn after its piece.
      </p>
      {tip.node}
    </div>
  );
}

/* ── The sum goes round ──────────────────────────────────────────────── */

function RingFigure({ copies, t }: { copies: number; t: number }) {
  const n = copies >= 2 && copies <= 8 ? copies : copies === 1 ? 4 : 8;
  const steps = React.useMemo(() => ringSum(Array.from({ length: n }, (_, g) => Array.from({ length: n }, (_, c) => ((g * 3 + c * 5 + g * c) % 7) + 1))), [n]);
  const last = steps.length - 1;
  const at = Math.min(last, t * last);
  const step = Math.floor(at);
  const f = at - step;
  const { values, parts } = steps[step]!;
  const sending = step < last ? steps[step + 1]!.sent : [];
  const [W, H] = [372, 262];
  const cell = Math.min(48, (H - 34) / n);
  const [left, top] = [64, 20];
  return (
    <div className="viz-figure">
      <h2 className="viz-figure-title">
        A sum goes round <span className="tag">calculated</span>
      </h2>
      <ul className="viz-legend">
        <li data-mg="part">part of the sum</li>
        <li data-mg="whole">whole sum</li>
        <li data-mg="send">on its way</li>
      </ul>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Ring sum over ${n} GPUs, round ${step} of ${last}`}>
        {values.map((row, g) => (
          <g key={g}>
            <text className="mg-label" x={left - 8} y={top + g * cell + cell / 2 + 4} textAnchor="end">
              GPU {g + 1}
            </text>
            {row.map((v, c) => (
              <g key={c}>
                <rect className="mg-cell" x={left + c * cell + 1.5} y={top + g * cell + 1.5} width={cell - 3} height={cell - 3} opacity={parts[g]![c] === n ? 1 : 0.08 + (0.45 * parts[g]![c]!) / n} />
                <rect className="mg-frame" data-sent={sending[g] === c ? "" : undefined} x={left + c * cell + 1.5} y={top + g * cell + 1.5} width={cell - 3} height={cell - 3} />
                <text className="mg-value" data-full={parts[g]![c] === n ? "" : undefined} x={left + c * cell + cell / 2} y={top + g * cell + cell / 2 + 4} textAnchor="middle">
                  {v}
                </text>
              </g>
            ))}
          </g>
        ))}
        {sending.map((c, g) => {
          // The last GPU sends to the first: out at the bottom, in at the top.
          const y = g + 0.5 + f;
          const row = g === n - 1 && f > 0.5 ? y - n : y;
          return <circle key={g} className="mg-dot" cx={left + c * cell + cell - 9} cy={top + row * cell} r={5} />;
        })}
        <text className="mg-note" x={left + n * cell + 14} y={top + 14}>
          round
          <tspan x={left + n * cell + 14} dy={16}>
            {step} of {last}
          </tspan>
        </text>
      </svg>
      <p className="viz-axis-text mg-limit">
        {copies === 1 ? "With one copy there is nothing to sum. This is how 4 would do it. " : copies > 8 ? `The same with 8 instead of ${copies}. ` : ""}
        Each gradient is cut into {n} chunks, one per column. First the chunks collect all parts, then the finished ones go round.
      </p>
    </div>
  );
}

/* ── What fills the memory ───────────────────────────────────────────── */

function MemoryFigure({ design }: { design: ClusterDesign }) {
  const options = React.useMemo(() => (Object.keys(SHARDING) as Sharding[]).map((sharding) => ({ sharding, memory: runCluster({ ...design, sharding }).memory })), [design]);
  const most = Math.max(CLUSTER.memory * 1.15, ...options.map((o) => o.memory.total));
  return (
    <div className="viz-figure">
      <h2 className="viz-figure-title">Memory of each GPU</h2>
      <ul className="viz-legend">
        {PARTS.map(([part, label]) => (
          <li key={part} data-mg={part}>
            {label}
          </li>
        ))}
      </ul>
      <ul className="mg-memory">
        {options.map(({ sharding, memory }) => (
          <li key={sharding} data-on={sharding === design.sharding ? "" : undefined}>
            <p>
              {{ none: "Every copy stores all", optimizer: "Optimizer shared out", all: "All shared out" }[sharding]}
              <b data-bad={memory.total > CLUSTER.memory ? "" : undefined}>{gb(memory.total)}</b>
            </p>
            <div className="mg-bar" role="img" aria-label={PARTS.map(([part, label]) => `${label} ${gb(memory[part])}`).join(", ")}>
              {PARTS.map(([part, label]) => (
                <span key={part} data-part={part} title={`${label}: ${gb(memory[part])}`} style={{ width: `${(memory[part] / most) * 100}%` }} />
              ))}
              <i style={{ left: `${(CLUSTER.memory / most) * 100}%` }} />
            </div>
          </li>
        ))}
      </ul>
      <p className="viz-axis-text mg-limit">The line marks 80 GB, all a GPU has. The bright bar is your choice. {design.copies === 1 ? "With one copy, there is nobody to share with." : `Shared out over ${design.copies} copies.`}</p>
    </div>
  );
}

/* ── Who sits where ──────────────────────────────────────────────────── */

function MachineFigure({ design }: { design: ClusterDesign }) {
  const { copies, matrix, stages } = design;
  const machines = Math.ceil((copies * matrix * stages) / CLUSTER.perMachine);
  const shown = Math.min(8, machines);
  // Follow one GPU: the first part of the first layers of the first copy.
  const roles = new Map<number, string>();
  const place = (c: number, s: number, p: number) => (design.neighbours === "matrix" ? (c * stages + s) * matrix + p : (p * stages + s) * copies + c);
  for (let c = 1; c < copies; c++) roles.set(place(c, 0, 0), "copy");
  for (let p = 1; p < matrix; p++) roles.set(place(0, 0, p), "matrix");
  if (stages > 1) roles.set(place(0, 1, 0), "next");
  roles.set(0, "self");
  const links = clusterLinks(design);
  const far = (l: { readonly rate: number }) => l.rate === CLUSTER.far.rate;
  const hidden = [...roles.keys()].some((rank) => rank >= shown * CLUSTER.perMachine);
  const rows = [
    { text: "shared matrices, in every layer", there: matrix > 1, far: far(links.matrix) },
    { text: "next layers, for every piece", there: stages > 1, far: links.hops.some(far), some: links.hops.some((l) => !far(l)) },
    { text: design.sharding === "all" ? "copies, for every piece" : "copies, once per step", there: copies > 1, far: far(links.copies) },
  ];
  const [CW, CH] = [84, 62];
  return (
    <div className="viz-figure">
      <h2 className="viz-figure-title">Whom one GPU talks to</h2>
      <ul className="viz-legend">
        <li data-mg="self">this GPU</li>
        <li data-mg="matrix">shares its matrices</li>
        <li data-mg="next">has the next layers</li>
        <li data-mg="copy">its copies</li>
      </ul>
      <svg viewBox="0 0 372 152" role="img" aria-label={`${copies * matrix * stages} GPUs in ${machines} machines of 8`}>
        {Array.from({ length: shown }, (_, m) => (
          <g key={m} transform={`translate(${4 + (m % 4) * (CW + 8)} ${4 + Math.floor(m / 4) * (CH + 14)})`}>
            <rect className="mg-machine" width={CW} height={CH} rx={3} />
            {Array.from({ length: CLUSTER.perMachine }, (_, g) =>
              m * CLUSTER.perMachine + g < copies * matrix * stages ? <rect key={g} className="mg-gpu" data-role={roles.get(m * CLUSTER.perMachine + g)} x={8 + (g % 4) * 18} y={11 + Math.floor(g / 4) * 22} width={14} height={18} /> : null,
            )}
          </g>
        ))}
      </svg>
      <ul className="mg-links">
        {rows.map((r) => (
          <li key={r.text}>
            {r.text}
            <b data-far={r.there && r.far ? "" : undefined}>{!r.there ? "–" : r.far ? ("some" in r && r.some ? "50 or 400 GB/s" : "50 GB/s") : "400 GB/s"}</b>
          </li>
        ))}
      </ul>
      <p className="viz-axis-text mg-limit">
        Each frame is a machine with 8 GPUs. {machines > shown ? `${machines - shown} more machines are not shown${hidden ? ", some with its partners" : ""}. ` : ""}Between machines, sending is 8 times slower. One slow link slows down a whole ring.
      </p>
    </div>
  );
}

/* ── More GPUs, how much faster? ─────────────────────────────────────── */

const WAYS = [
  ["copies", "copies"],
  ["matrix", "matrices"],
  ["stages", "layers"],
] as const;

function SpeedFigure({ design, run }: { design: ClusterDesign; run: ClusterRun }) {
  const tip = useTooltip();
  const { model, sharding, recompute } = design;
  const lines = React.useMemo(
    () =>
      WAYS.map(([way, label]) => ({
        way,
        label,
        // Layers cannot be cut finer than 16 here, and each way uses its best number of pieces.
        points: [1, 2, 4, 8, 16, 32, 64]
          .filter((n) => way !== "stages" || n <= 16)
          .map((n) => {
            const runs = [1, 4, 16, 64].map((pieces) => runCluster({ model, copies: 1, matrix: 1, stages: 1, [way]: n, pieces, sharding, recompute, neighbours: "matrix" }));
            return { n, run: runs.reduce((a, b) => (b.fits && !a.fits ? b : a.fits && !b.fits ? a : b.speedup > a.speedup ? b : a)) };
          }),
      })),
    [model, sharding, recompute],
  );
  const [W, H] = [372, 262];
  const M = { left: 44, right: 62, top: 12, bottom: 38 };
  const top = Math.max(6, Math.log2(run.gpus));
  const x = (n: number) => M.left + (Math.log2(n) / top) * (W - M.left - M.right);
  // Some ways end up slower than one GPU, so the axis must reach below 1.
  const low = Math.min(-0.4, Math.log2(run.speedup), ...lines.flatMap((l) => l.points.map((p) => Math.log2(p.run.speedup)))) - 0.2;
  const y = (s: number) => H - M.bottom - (Math.log2(s) - low) * ((H - M.top - M.bottom) / (top - low));
  const names = lines.map((l) => ({ way: l.way, label: l.label, x: x(l.points.at(-1)!.n) + (l.way !== "stages" ? 9 : top > 8 ? -44 : -18), y: y(l.points.at(-1)!.run.speedup) + (l.way !== "stages" ? 4 : top > 8 ? -8 : 24) }));
  // Two names that end at nearly the same place move apart.
  names.sort((a, b) => a.y - b.y).forEach((n, i) => i && Math.abs(n.x - names[i - 1]!.x) < 50 && (n.y = Math.max(n.y, names[i - 1]!.y + 14)));
  const ticks = [1, 4, 16, 64, 256, 1024, 4096, 16384].filter((n) => Math.log2(n) <= top && (top <= 8 || Math.log2(n) % 4 === 0));
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">More GPUs, how much faster?</h2>
      <ul className="viz-legend">
        <li data-mg="copy">only copies</li>
        <li data-mg="matrix">only matrices</li>
        <li data-mg="next">only layers</li>
      </ul>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={lines.map((l) => `Only ${l.label}: ${l.points.map((p) => `${p.n} GPUs ${p.run.speedup.toFixed(1)} times`).join(", ")}`).join(". ")}>
        {ticks.map((n) => (
          <g key={n}>
            <path className="chart-grid" d={`M${M.left} ${y(n)}H${W - M.right}`} />
            <text className="chart-tick" x={M.left - 6} y={y(n) + 4} textAnchor="end">
              {n}×
            </text>
            <text className="chart-tick" x={x(n)} y={H - M.bottom + 18} textAnchor="middle">
              {n}
            </text>
          </g>
        ))}
        <text className="chart-tick" x={(M.left + W - M.right) / 2} y={H - 4} textAnchor="middle">
          GPUs
        </text>
        <path className="chart-ref" d={`M${x(1)} ${y(1)}L${x(2 ** top)} ${y(2 ** top)}`} />
        {lines.map((l) => (
          <g key={l.way} className="mg-way" data-way={l.way}>
            <path className="mg-line" d={l.points.map((p, i) => `${i ? "L" : "M"}${x(p.n).toFixed(1)} ${y(p.run.speedup).toFixed(1)}`).join("")} />
            {l.points.map((p) => (
              <g key={p.n} onPointerMove={tip.show(`Only ${l.label}, ${p.n} GPU${p.n > 1 ? "s" : ""}: ${p.run.speedup.toFixed(1)}×, ${gb(p.run.memory.total)}${p.run.fits ? "" : ", does not fit"}`)} onPointerLeave={tip.hide}>
                <circle className="mg-hit" cx={x(p.n)} cy={y(p.run.speedup)} r={10} />
                <circle className="mg-point" data-full={p.run.fits ? undefined : ""} cx={x(p.n)} cy={y(p.run.speedup)} r={3.6} />
              </g>
            ))}
          </g>
        ))}
        {names.map((n) => (
          <text key={n.way} className="mg-note" x={n.x} y={n.y}>
            {n.label}
          </text>
        ))}
        <circle className="mg-you" cx={x(run.gpus)} cy={y(run.speedup)} r={8} />
      </svg>
      <p className="viz-axis-text mg-limit">The ring is your split. Dashed: twice the GPUs, twice as fast. A hollow point does not fit into memory. This uses your model and storage, and the best number of pieces.</p>
      {tip.node}
    </div>
  );
}
