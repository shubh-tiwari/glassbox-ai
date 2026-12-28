import * as React from "react";
import { ADAM_FP32_BYTES, BASE_LEVELS, blockScales, GiB, MODEL_PRESETS, nearestLevel, relativeGap, SCALE_GROUP, storedBits, transformerParams, TUNE, tuneAdapter, tuneMemory, tuneProblem, type BaseFormat, type BaseStorage, type LoraTarget, type TuneMemory, type TuneRun } from "@glassbox/inference-core";
import { Segmented, Slider } from "../components/controls";
import { Lesson, type LessonStep } from "../components/Lesson";
import { useTooltip } from "../components/Tooltip";
import { PlayerBar, useEased, usePlayer } from "../components/motion";
import { VisualizerPage } from "../components/VisualizerPage";
import { EXERCISES } from "../practice-files";
import { QLORA_STAGE } from "../study/qlora";
import { along } from "../study/journey";
import { go } from "../study/route";
import "./viz.css";
import "./qlora.css";

interface Design extends BaseStorage {
  readonly rank: number;
}
interface Setting {
  readonly huge: boolean;
  readonly model: "llama3-8b" | "llama2-70b";
}
const OPEN: Design = { format: "even4", block: 256, double: false, rank: 2 };
const PLAIN: Setting = { huge: false, model: "llama3-8b" };
const EXAM = tuneProblem(1, true);
const BLOCKS = [16, 32, 64, 128, 256];
const FORMAT: Readonly<Record<BaseFormat, string>> = { float16: "16-bit", int8: "8-bit", even4: "4-bit, even", nf4: "4-bit, NF4" };
const MODEL = { "llama3-8b": { name: "8B model", gpu: 24 }, "llama2-70b": { name: "70B model", gpu: 48 } } as const;
const TARGETS: readonly LoraTarget[] = ["q", "k", "v", "o"];
/** A real adapter is wider than one for a 16 × 16 matrix. */
const REAL_RANK = 8;
/** The clock: weights are stored first, then the adapter trains. */
const STORE = 0.38;
/** Trips of the dots through the model while it trains. */
const TRIPS = 6;

const N = TUNE.size;
const n = (x: number) => x.toLocaleString("en-US");
const pct = (x: number) => `${(x * 100).toFixed(1)}%`;
const gib = (bytes: number) => bytes / GiB;
const bitText = (x: number) => (Number.isInteger(x) ? String(x) : x.toFixed(x * 10 === Math.round(x * 10) ? 1 : 2));
const same = (a: object, b: object) => JSON.stringify(a) === JSON.stringify(b);
const signed = (x: number) => `${x < 0 ? "−" : ""}${Math.abs(x).toFixed(3)}`;
const memoryOf = (model: Setting["model"], d: Design) => tuneMemory(MODEL_PRESETS[model], d, d.rank * REAL_RANK, TARGETS);

export function QloraPage({ tab }: { tab: string | null }) {
  const player = usePlayer(12);
  const [design, setDesign] = React.useState<Design>(OPEN);
  const [setting, setSetting] = React.useState<Setting>(PLAIN);
  const [picked, setPicked] = React.useState<number>(TUNE.hugeAt);
  const change = (patch: Partial<Design>) => (player.finish(), setDesign((d) => ({ ...d, ...patch })));
  const live = React.useDeferredValue(design);
  const huge = React.useDeferredValue(setting.huge);
  const problem = React.useMemo(() => tuneProblem(1, huge), [huge]);
  const run = React.useMemo(() => tuneAdapter(problem, live, live.rank), [problem, live]);
  const exact = React.useMemo(() => tuneAdapter(problem, { format: "float16", block: 256, double: false }, live.rank).errors, [problem, live.rank]);
  const exam = React.useMemo(() => (huge ? run : tuneAdapter(EXAM, live, live.rank)), [huge, run, live]);

  const stored = Math.min(1, player.t / STORE);
  const training = Math.max(0, (player.t - STORE) / (1 - STORE));
  const step = Math.round(training * TUNE.steps);
  const bits = storedBits(live);
  const gap = relativeGap(run.stored[0], problem.base[0]);
  const memory = memoryOf(setting.model, design);
  const { gpu, name } = MODEL[setting.model];
  const block = Math.floor(picked / live.block);
  const onBlock = React.useCallback((b: number) => setPicked(b * live.block), [live.block]);

  const preset = (label: string, d: Partial<Design>, s: Partial<Setting> = {}) => {
    const goal = { ...OPEN, ...d };
    const where = { ...PLAIN, ...s };
    return { label, run: () => (setDesign(goal), setSetting(where), setPicked(TUNE.hugeAt), player.show(0, 1)), on: same(design, goal) && same(setting, where) };
  };

  const big = memoryOf("llama2-70b", live);
  const goals = [
    { text: "70B on one 48 GiB GPU, with 12 GiB left for activations", now: `${(48 - gib(big.total)).toFixed(1)} GiB`, ok: gib(big.total) <= 36 },
    { text: "stored in 4 bits, still within 16% on its old job", now: pct(exam.damage), ok: exam.damage <= 0.16 },
    { text: "within 5.5% on the new job after training", now: pct(exam.errors.at(-1)!), ok: exam.errors.at(-1)! <= 0.055 },
  ];

  const params = transformerParams(MODEL_PRESETS[setting.model]);
  const matrices = MODEL_PRESETS[setting.model].numLayers * (params.attention.total + params.mlp);
  const billions = (x: number) => `${(x / 1e9).toFixed(1)} billion`;

  const steps: LessonStep[] = [
    {
      title: "LoRA still carries the whole model",
      body: (
        <>
          <p>LoRA trains only a small adapter, so gradients and optimizer cost little. But the frozen model still has to be on the GPU, at 2 bytes per weight.</p>
          <p>
            <b>QLoRA</b> keeps that frozen part in about 4 bits, and trains the adapter in full precision on top. Nobody updates the frozen weights, so they do not need fine steps.
          </p>
        </>
      ),
      tries: [
        preset("70B, 16-bit", { format: "float16" }, { model: "llama2-70b" }),
        preset("70B, 4-bit", { format: "nf4", block: 64, double: true }, { model: "llama2-70b" }),
        preset("8B, 4-bit", { format: "nf4", block: 64, double: true }),
      ],
      watch: "The 70B model needs 129.5 GiB with 16-bit weights and 34.8 GiB in 4 bits, so it fits on one 48 GiB GPU. The 8B model goes from 15.2 to 5.5 GiB.",
    },
    {
      title: "Sixteen levels for every weight",
      body: (
        <>
          <p>
            Four bits can name 16 levels. Weights are stored in blocks: each block keeps its largest value as a <b>scale</b>, and every weight moves to the nearest level.
          </p>
          <p>
            Trained weights are bell-shaped, with most of them near zero. <b>NF4</b> puts its levels close together there. Even spacing gives every range the same number.
          </p>
        </>
      ),
      tries: [preset("Even levels", { block: 64 }), preset("NF4 levels", { format: "nf4", block: 64 }), preset("8-bit", { format: "int8", block: 64 })],
      watch: "With even levels, weights move by 10.9% of their size, and with NF4 by 9.7%, for the same 4.5 bits. Eight bits get that down to 0.6%, for nearly twice the memory.",
    },
    {
      title: "One huge weight spoils its block",
      body: (
        <>
          <p>Large models have a few weights far bigger than the rest. Such a weight sets the scale for its whole block, so the levels spread out and its neighbours all land on the same few.</p>
          <p>
            Smaller blocks contain the damage: only the weights next to it suffer.
          </p>
        </>
      ),
      tries: [256, 64, 16].map((size) => preset(`Blocks of ${size}`, { format: "nf4", block: size }, { huge: true })),
      watch: "With one block of 256, weights move by 21.3% of their size. Blocks of 64 bring it down to 12.0%, and blocks of 16 to 8.0%, but the scales then cost 2 bits per weight.",
    },
    {
      title: "The scales take room too",
      body: (
        <>
          <p>A 32-bit scale for 64 weights adds half a bit to each. That sounds like nothing, but on 70 billion weights it is 4 GiB.</p>
          <p>
            <b>Double quantization</b> stores the scales in 8 bits as well, with one 32-bit number for every {SCALE_GROUP} of them.
          </p>
        </>
      ),
      tries: [preset("32-bit scales", { format: "nf4", block: 64 }, { model: "llama2-70b" }), preset("8-bit scales", { format: "nf4", block: 64, double: true }, { model: "llama2-70b" }), preset("Blocks of 16", { format: "nf4", block: 16, double: true }, { model: "llama2-70b" })],
      watch: "The 70B model goes from 37.8 to 34.8 GiB, and the error hardly moves: 13.1% and 13.0%. Blocks of 16 now cost 4.51 bits instead of 6.",
    },
    {
      title: "The adapter learns on top",
      body: (
        <>
          <p>
            Training goes through the 4-bit layers but never changes them. The error passes back through a frozen layer to reach the adapter before it. Only the adapters move.
          </p>
          <p>They also repair some of the rounding, because training only looks at the answers. The rest stays: rounding errors have no pattern, and a thin adapter can only learn patterns.</p>
        </>
      ),
      tries: [
        preset("16-bit, rank 2", { format: "float16" }),
        preset("4-bit, rank 2", { format: "nf4", block: 64 }),
        preset("4-bit, rank 4", { format: "nf4", block: 64, rank: 4 }),
      ],
      watch: "On 16-bit weights the error on the new job falls to 0.9%. On 4-bit weights it stops at 8.4%, and at 4.8% with rank 4: a wider adapter has room for more repairs.",
    },
  ];

  return (
    <VisualizerPage
      route="qlora"
      tab={tab}
      name="QLoRA"
      title="Freeze a model in 4 bits, and still teach it."
      lede="Every weight drops onto one of 16 levels. Then a small adapter trains on top of the rounded model. See what gets lost, what comes back, and which GPU it fits on."
      code={{
        title: "4-bit storage and a trainable adapter, in NumPy",
        body: (
          <>
            <code>nf4_levels</code> derives the 16 levels, <code>quantize</code> and <code>pack</code> store a block of weights, <code>squeeze_scales</code> does the second round, and <code>QLoRALinear</code> trains an adapter over
            frozen 4-bit weights. This is the reference answer to the exercise in the Practice tab, so try that first if you want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.qlora}
      questions={QLORA_STAGE.questions}
      compute={QLORA_STAGE.compute}
    >
      {(learning) => (
        <>
          <div className="lab" data-learning={learning ? "" : undefined}>
            <aside className="panel controls" aria-label="Storage and training">
              <div className="ctl" role="group" aria-label="Store the frozen weights in">
                <div className="ctl-head">
                  <span>Store frozen weights in</span>
                </div>
                <div className="tries">
                  {(Object.keys(FORMAT) as BaseFormat[]).map((format) => (
                    <button key={format} type="button" className="try" aria-pressed={design.format === format} onClick={() => change({ format })}>
                      {FORMAT[format]}
                    </button>
                  ))}
                </div>
              </div>
              <Slider label="Weights per block" value={BLOCKS.indexOf(design.block)} min={0} max={BLOCKS.length - 1} display={String(design.block)} onChange={(i) => change({ block: BLOCKS[i]! })} />
              <Segmented label="Store the scales in" value={design.double ? 1 : 0} options={[{ value: 0, label: "32 bits" }, { value: 1, label: "8 bits" }].map((o) => ({ ...o, disabled: design.format === "float16", title: "Each block has one scale" }))} onChange={(v) => change({ double: v === 1 })} />
              <Slider label="Adapter rank" value={design.rank} min={1} max={4} hint={`On the real model: ${design.rank * REAL_RANK}.`} onChange={(rank) => change({ rank })} />
              <div className="tries">
                <button type="button" className="try" aria-pressed={setting.huge} onClick={() => (setSetting((s) => ({ ...s, huge: !s.huge })), setPicked(TUNE.hugeAt), player.finish())}>
                  One huge weight
                </button>
              </div>
              <Segmented label="Real model" value={setting.model} options={(["llama3-8b", "llama2-70b"] as const).map((id) => ({ value: id, label: MODEL[id].name, title: MODEL_PRESETS[id].name }))} onChange={(model) => setSetting((s) => ({ ...s, model }))} />
              <div className="tries">
                <button type="button" className="try" onClick={() => (setDesign(OPEN), setSetting(PLAIN), setPicked(TUNE.hugeAt), player.show(0, 1))}>
                  Reset
                </button>
              </div>
            </aside>

            <section className="viz-main" aria-label="Storing and training">
              <PlayerBar player={player} label="Store the model, then train the adapter">
                {player.t < STORE ? (
                  <>
                    <b>Storing</b>: {Math.round(stored * N * N)} of {N * N} weights of each layer moved to their level
                  </>
                ) : (
                  <>
                    <b>Training</b> the adapters: step {step} of {TUNE.steps}, off by <b>{pct(run.errors[step]!)}</b> on the new job
                  </>
                )}
              </PlayerBar>
              <StoreFigure weights={problem.base[0]} kept={run.stored[0]} design={live} stored={stored} block={block} huge={huge} onBlock={onBlock} />
              <dl className="viz-stats">
                <div>
                  <dt>Bits per weight</dt>
                  <dd>
                    {bitText(bits)}
                    <small>{live.format === "float16" ? "no scales needed" : `${(bits - (live.format === "int8" ? 8 : 4)).toFixed(3)} of it for scales`}</small>
                  </dd>
                </div>
                <div data-status={gap > 0.15 ? "bad" : undefined}>
                  <dt>Weights moved by</dt>
                  <dd>
                    {pct(gap)}
                    <small>of their size, in layer 1</small>
                  </dd>
                </div>
                <div data-status={run.damage > 0.16 ? "bad" : undefined}>
                  <dt>Old job, once stored</dt>
                  <dd>
                    off by {pct(run.damage)}
                    <small>before any training</small>
                  </dd>
                </div>
                <div>
                  <dt>New job, trained</dt>
                  <dd>
                    off by {pct(run.errors.at(-1)!)}
                    <small>{pct(run.errors[0]!)} before training</small>
                  </dd>
                </div>
              </dl>
              <TrainFigure run={run} design={live} training={training} active={player.t > STORE && player.t < 1} />
              <ErrorChart errors={run.errors} exact={exact} step={player.t <= STORE ? 0 : step} rank={live.rank} own={live.format === "float16"} />
              <MemoryFigure name={name} gpu={gpu} memory={memory} full={params.total * ADAM_FP32_BYTES} lora={memoryOf(setting.model, { ...design, format: "float16" })} bits={bits} />
            </section>

            {learning ? <Lesson label="Lesson: QLoRA" steps={steps} onClose={() => go("qlora")} /> : null}
          </div>
          <div className="below">
            <section className="panel" aria-labelledby="ql-goals">
              <h2 id="ql-goals">
                70B on one GPU: {goals.filter((g) => g.ok).length} of {goals.length} goals met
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
              <p className="viz-axis-text">Your design is always tested on the 70B model and with one huge weight, whatever is on screen. Exactly one design passes, and its storage is what the QLoRA paper chose.</p>
            </section>
            <section className="panel" aria-labelledby="ql-paper">
              <h2 id="ql-paper">
                Size it on paper <span className="tag">calculated</span>
              </h2>
              <dl className="viz-facts">
                <dt>one weight</dt>
                <dd>
                  {live.format === "float16" ? (
                    <b>16 bits</b>
                  ) : live.double ? (
                    <>
                      {live.format === "int8" ? 8 : 4} + 8 ÷ {live.block} + 32 ÷ ({live.block} × {SCALE_GROUP}) = <b>{bits.toFixed(3)} bits</b>
                    </>
                  ) : (
                    <>
                      {live.format === "int8" ? 8 : 4} + 32 ÷ {live.block} = <b>{bits.toFixed(3)} bits</b>
                    </>
                  )}
                </dd>
                <dt>stored so</dt>
                <dd>
                  {billions(matrices)} weights, in the attention and MLP matrices: <b>{gib((matrices * bits) / 8).toFixed(1)} GiB</b>
                </dd>
                <dt>kept in 16</dt>
                <dd>
                  {billions(params.total - matrices)} in the embeddings, output layer and norms: <b>{gib((params.total - matrices) * 2).toFixed(1)} GiB</b>
                </dd>
                <dt>adapter</dt>
                <dd>
                  {n(memory.trainable)} numbers × {ADAM_FP32_BYTES} bytes, with gradient and optimizer: <b>{gib(memory.trained).toFixed(1)} GiB</b>
                </dd>
                <dt>the price</dt>
                <dd>Time. Every pass first turns the 4-bit weights back into 16 bits, block by block, so a step is slower than with plain LoRA</dd>
                <dt>simplified</dt>
                <dd>The small model has two layers of 16 × 16 bell-shaped weights and no activation, so its error can be calculated exactly. Real models have more slack, and lose far less to rounding</dd>
              </dl>
            </section>
          </div>
        </>
      )}
    </VisualizerPage>
  );
}

/* ── Weights drop onto their levels ──────────────────────────────────── */

const MAP = { x: 4, y: 28, cell: 13 };
const FAN = { left: 262, right: 752, top: 48, bottom: 178 };

/** Drawn once while the adapters train: nothing in it moves then. */
const StoreFigure = React.memo(function StoreFigure({ weights, kept, design, stored, block, huge, onBlock }: { weights: readonly number[]; kept: readonly number[]; design: Design; stored: number; block: number; huge: boolean; onBlock: (block: number) => void }) {
  const tip = useTooltip();
  const { format, block: size } = design;
  const levels = BASE_LEVELS[format];
  const blocks = weights.length / size;
  const scales = React.useMemo(() => blockScales(weights, design), [weights, design]);
  const scale = scales[block]!;
  const widest = Math.max(...weights.map(Math.abs)) * 1.04;
  const x = (v: number) => (FAN.left + FAN.right) / 2 + (v / widest) * ((FAN.right - FAN.left) / 2);
  const own = Array.from({ length: size }, (_, i) => block * size + i);
  const counts = new Map<number, number>();
  if (levels.length)
    own.forEach((i, k) => {
      if (k / size < stored) {
        const level = scale === 0 ? 0 : nearestLevel(levels, weights[i]! / scale);
        counts.set(level, (counts.get(level) ?? 0) + 1);
      }
    });
  const most = size / 3;
  const worst = 0.12;
  const rows = size / N;
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">
        Storing layer 1 <span className="tag">calculated</span>
      </h2>
      <svg viewBox="0 0 760 262" role="group" aria-label={`256 weights in blocks of ${size}, stored in ${FORMAT[format]}. Block ${block + 1} has the scale ${scale.toFixed(2)}.`}>
        <text className="chart-here" x={MAP.x} y={16}>
          {blocks === 1 ? "One block" : `${blocks} blocks, click one`}
        </text>
        {weights.map((w, i) => {
          const off = i / weights.length < stored ? Math.abs(kept[i]! - w) : 0;
          return (
            <rect
              key={i}
              className="ql-cell"
              x={MAP.x + (i % N) * MAP.cell}
              y={MAP.y + Math.floor(i / N) * MAP.cell}
              width={MAP.cell - 1.5}
              height={MAP.cell - 1.5}
              style={{ fill: `color-mix(in srgb, var(--data-2) ${Math.min(100, (off / worst) * 100).toFixed(0)}%, var(--anatomy-face))` }}
            />
          );
        })}
        {huge ? <rect className="ql-huge" x={MAP.x + (TUNE.hugeAt % N) * MAP.cell - 1} y={MAP.y + Math.floor(TUNE.hugeAt / N) * MAP.cell - 1} width={MAP.cell + 0.5} height={MAP.cell + 0.5} /> : null}
        {Array.from({ length: blocks }, (_, b) => (
          <rect
            key={b}
            className="ql-block"
            data-on={b === block ? "" : undefined}
            role="button"
            tabIndex={0}
            aria-pressed={b === block}
            aria-label={`Block ${b + 1} of ${blocks}, scale ${scales[b]!.toFixed(2)}`}
            x={MAP.x - 2}
            y={MAP.y + b * rows * MAP.cell - 1.5}
            width={N * MAP.cell + 2.5}
            height={rows * MAP.cell + 1}
            onClick={() => onBlock(b)}
            onKeyDown={(e) => {
              if (e.key !== "Enter" && e.key !== " ") return;
              e.preventDefault();
              onBlock(b);
            }}
            onPointerMove={(e) => {
              const box = e.currentTarget.getBoundingClientRect();
              const column = Math.min(N - 1, Math.max(0, Math.floor(((e.clientX - box.left) / box.width) * N)));
              const row = Math.min(rows - 1, Math.max(0, Math.floor(((e.clientY - box.top) / box.height) * rows)));
              const i = (b * rows + row) * N + column;
              tip.show(`${signed(weights[i]!)} is stored as ${signed(kept[i]!)}`)(e);
            }}
            onPointerLeave={tip.hide}
          />
        ))}
        <text className="chart-tick" x={MAP.x} y={252}>
          orange: how far it moved
        </text>

        <text className="chart-here" x={FAN.left} y={16}>
          {blocks === 1 ? "Its" : `Block ${block + 1}: its`} {size} weights
        </text>
        <text className="chart-tick" x={FAN.right} y={16} textAnchor="end">
          {levels.length ? `scale ${scale.toFixed(3)}` : "no levels: stored as they are"}
        </text>
        <path className="chart-ref" d={`M${x(0)} ${FAN.top - 14} V${FAN.bottom + 58}`} />
        {levels.map((level, k) => (
          <g key={k}>
            <path className="ql-level" data-dense={levels.length > 40 ? "" : undefined} d={`M${x(level * scale)} ${FAN.bottom} v10`} />
            {counts.get(k) ? <rect className="ql-count" x={x(level * scale) - (levels.length > 40 ? 0.7 : 4)} y={FAN.bottom + 12} width={levels.length > 40 ? 1.4 : 8} height={Math.min(1, counts.get(k)! / most) * 46} /> : null}
          </g>
        ))}
        {own.map((i, k) => {
          // Each weight of the block falls in turn, over a tenth of the storing time.
          const f = Math.min(1, Math.max(0, (stored * 1.1 - k / size) / 0.1));
          const [from, to] = [x(weights[i]!), x(kept[i]!)];
          const at = from + (to - from) * f;
          return (
            <g key={i}>
              <path className="ql-tick" d={`M${from} ${FAN.top - 12} V${FAN.top}`} />
              {f > 0 ? <path className="ql-fall" d={`M${from} ${FAN.top} L${at} ${FAN.top + (FAN.bottom - FAN.top) * f}`} /> : null}
              {f > 0 && f < 1 ? <circle className="lane-dot" cx={at} cy={FAN.top + (FAN.bottom - FAN.top) * f} r={3} /> : null}
            </g>
          );
        })}
        <text className="chart-tick" x={FAN.left} y={252}>
          {levels.length ? `${levels.length === 16 ? "16" : levels.length} levels, and how many weights sit on each` : ""}
        </text>
      </svg>
      <p className="viz-axis-text" data-steady="">
        Top: where the weights really are. Below: the levels this block can use. The largest weight sets the scale, so an outermost level sits on it.
      </p>
      {tip.node}
    </div>
  );
});

/* ── Error goes back through frozen layers, only adapters move ───────── */

const LAYERS = [100, 400] as const;
const GRID = 6;

function TrainFigure({ run, design, training, active }: { run: TuneRun; design: Design; training: number; active: boolean }) {
  const tip = useTooltip();
  const at = training * (run.adapters.length - 1);
  const [low, f] = [Math.floor(at), at % 1];
  const [a, b] = [run.adapters[low]!, run.adapters[Math.min(run.adapters.length - 1, low + 1)]!];
  const change = [0, 1].map((l) => a[l]!.map((v, i) => v + f * (b[l]![i]! - v)));
  const peak = 0.3;
  const trip = (training * TRIPS) % 1;
  const [FORTH, BACK] = [100, 206];
  const forth = trip < 0.45 ? along([[62, FORTH], [690, FORTH]], trip / 0.45) : null;
  const back = trip >= 0.5 && trip < 0.95 ? (trip - 0.5) / 0.45 : null;
  const error = back === null ? null : along([[690, BACK], [LAYERS[0] + 200, BACK]], back);
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">
        Training on top of it <span className="tag">trained in your browser</span>
      </h2>
      <ul className="viz-legend">
        <li data-key="weights">inputs go forward; the adapter raises a weight</li>
        <li data-key="kv">the error comes back; the adapter lowers it</li>
      </ul>
      <svg viewBox="0 0 760 232" role="img" aria-label={`Two frozen layers, each with an adapter of rank ${design.rank}. Error on the new job: ${pct(run.errors[0]!)} before training, ${pct(run.errors.at(-1)!)} after.`}>
        <path className="ah-wire" d={`M62 ${FORTH} H690`} />
        <path className="ah-wire" d={`M690 ${BACK} H${LAYERS[0] + 200}`} />
        <path className="ah-wire" d={`M690 ${FORTH + 44} V${BACK}`} />
        {LAYERS.map((x0) => (
          <path key={x0} className="ah-wire" d={`M${x0 + 200} ${BACK} V150`} />
        ))}
        <text className="ah-note" x={8} y={FORTH + 4}>
          inputs
        </text>
        {LAYERS.map((x0, l) => (
          <g key={l} className="ah-part">
            <rect x={x0} y={18} width={258} height={140} />
            <text className="ah-name" x={x0 + 12} y={36}>
              Layer {l + 1}: frozen
            </text>
            <text className="ah-name" x={x0 + 148} y={36}>
              + adapter
            </text>
            <g>
              {run.stored[l]!.map((v, i) => (
                <rect key={i} x={x0 + 12 + (i % N) * GRID} y={46 + Math.floor(i / N) * GRID} width={GRID - 1} height={GRID - 1} style={{ fill: `color-mix(in srgb, var(--anatomy-strong) ${Math.min(80, Math.abs(v) * 130).toFixed(0)}%, var(--anatomy-face))` }} />
              ))}
              {change[l]!.map((v, i) => (
                <rect key={i} x={x0 + 148 + (i % N) * GRID} y={46 + Math.floor(i / N) * GRID} width={GRID - 1} height={GRID - 1} style={{ fill: `color-mix(in srgb, var(--data-${v > 0 ? 1 : 2}) ${Math.min(100, (Math.abs(v) / peak) * 100).toFixed(0)}%, var(--anatomy-face))` }} />
              ))}
              <rect className="chart-hit" x={x0 + 10} y={44} width={100} height={100} onPointerMove={tip.show(`Layer ${l + 1}, stored in ${FORMAT[design.format]}. Training never changes it`)} onPointerLeave={tip.hide} />
              <rect className="chart-hit" x={x0 + 146} y={44} width={100} height={100} onPointerMove={tip.show(`B · A of rank ${design.rank}: ${2 * N * design.rank} trained numbers instead of ${N * N}`)} onPointerLeave={tip.hide} />
            </g>
          </g>
        ))}
        <g className="ah-part">
          <rect x={672} y={FORTH - 34} width={84} height={78} />
          <text className="ah-name" x={681} y={FORTH - 14}>
            off by
          </text>
          <text className="ah-value" x={681} y={FORTH + 9}>
            {pct(run.errors[Math.round(training * TUNE.steps)]!)}
          </text>
          <text className="ah-note" x={681} y={FORTH + 31}>
            new job
          </text>
        </g>
        <text className="ah-note" x={LAYERS[1] + 10} y={BACK - 9}>
          the error passes a frozen layer
        </text>
        {active && forth ? <circle className="ql-forth" cx={forth[0]} cy={forth[1]} r={5} /> : null}
        {active && error ? <circle className="ql-back" cx={error[0]} cy={error[1]} r={5} /> : null}
        {active && back !== null
          ? LAYERS.map((x0) => {
              const reached = (690 - (x0 + 200)) / (690 - (LAYERS[0] + 200));
              const up = (back - reached * 0.99) / 0.14;
              return up >= 0 && up <= 1 ? <circle key={x0} className="ql-back" cx={x0 + 200} cy={BACK - up * 56} r={5} /> : null;
            })
          : null}
      </svg>
      <p className="viz-axis-text" data-steady="">
        {TUNE.steps} steps; the dots show {TRIPS} of them. The new job needs a change of rank {TUNE.taskRank} in each layer. The adapters keep full precision.
      </p>
      {tip.node}
    </div>
  );
}

function ErrorChart({ errors, exact, step, rank, own }: { errors: readonly number[]; exact: readonly number[]; step: number; rank: number; own: boolean }) {
  const tip = useTooltip();
  const [W, H] = [760, 190];
  const M = { left: 46, right: 20, top: 10, bottom: 34 };
  const x = (s: number) => M.left + (s / TUNE.steps) * (W - M.left - M.right);
  const y = (v: number) => H - M.bottom - (Math.min(0.6, v) / 0.6) * (H - M.top - M.bottom);
  const line = (list: readonly number[]) => list.slice(0, step + 1).map((v, s) => `${s ? "L" : "M"}${x(s).toFixed(1)} ${y(v).toFixed(1)}`).join(" ");
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">Error on the new job</h2>
      <ul className="viz-legend">
        <li data-key="weights">your stored model, adapter of rank {rank}</li>
        <li className="ql-key" data-key="before">
          the same on 16-bit weights
        </li>
      </ul>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Error over ${TUNE.steps} steps: ${pct(errors.at(-1)!)} at the end, against ${pct(exact.at(-1)!)} on 16-bit weights`}>
        {[0, 0.2, 0.4, 0.6].map((v) => (
          <g key={v}>
            <path className="chart-grid" d={`M${M.left} ${y(v)} H${W - M.right}`} />
            <text className="chart-tick" x={M.left - 8} y={y(v) + 4} textAnchor="end">
              {Math.round(v * 100)}%
            </text>
          </g>
        ))}
        {[0, 100, 200, 300].map((s) => (
          <text key={s} className="chart-tick" x={x(s)} y={H - M.bottom + 17} textAnchor={s === 300 ? "end" : "middle"}>
            {s === 300 ? "300 steps" : s}
          </text>
        ))}
        {own ? null : <path className="recall-line" d={line(exact)} fill="none" />}
        <path className="chart-line" data-series="1" d={line(errors)} />
        <rect
          className="chart-hit"
          x={M.left}
          y={M.top}
          width={W - M.left - M.right}
          height={H - M.top - M.bottom}
          onPointerMove={(e) => {
            const box = e.currentTarget.getBoundingClientRect();
            const s = Math.min(step, Math.max(0, Math.round(((e.clientX - box.left) / box.width) * TUNE.steps)));
            tip.show(`step ${s}: off by ${pct(errors[s]!)}, on 16-bit weights ${pct(exact[s]!)}`)(e);
          }}
          onPointerLeave={tip.hide}
        />
      </svg>
      {tip.node}
    </div>
  );
}

/* ── What fits on one GPU ────────────────────────────────────────────── */

function MemoryFigure({ name, gpu, memory, full, lora, bits }: { name: string; gpu: number; memory: TuneMemory; full: number; lora: TuneMemory; bits: number }) {
  const tip = useTooltip();
  const [frozen, trained, loraFrozen, loraTrained] = useEased([gib(memory.frozen), gib(memory.trained), gib(lora.frozen), gib(lora.trained)]) as [number, number, number, number];
  const top = gpu === 24 ? 32 : 160;
  const [X, WIDTH] = [150, 510];
  const w = (v: number) => (v / top) * WIDTH;
  const rows = [
    { label: "Full tuning", y: 26, a: 0, b: top, text: `${n(Math.round(gib(full)))} GiB →`, note: `Full fine-tuning in 32 bits: ${n(Math.round(gib(full)))} GiB, far beyond this scale` },
    { label: "LoRA, 16-bit", y: 66, a: loraFrozen, b: loraTrained, text: `${(loraFrozen + loraTrained).toFixed(1)} GiB`, note: `${gib(lora.frozen).toFixed(1)} GiB frozen, ${gib(lora.trained).toFixed(1)} GiB for the adapter` },
    { label: `Yours, ${bitText(bits)} bits`, y: 106, a: frozen, b: trained, text: `${(frozen + trained).toFixed(1)} GiB`, note: `${gib(memory.frozen).toFixed(1)} GiB frozen, ${gib(memory.trained).toFixed(1)} GiB for the adapter` },
  ];
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">
        Memory to fine-tune the {name} <span className="tag">calculated</span>
      </h2>
      <ul className="viz-legend">
        <li data-key="weights">frozen weights</li>
        <li data-key="kv">trained, with gradient and optimizer</li>
      </ul>
      <svg viewBox="0 0 760 158" role="img" aria-label={`${name}: full fine-tuning ${Math.round(gib(full))} GiB, LoRA ${gib(lora.total).toFixed(1)} GiB, yours ${gib(memory.total).toFixed(1)} GiB, on a ${gpu} GiB GPU`}>
        {rows.map((r) => (
          <g key={r.label} onPointerMove={tip.show(r.note)} onPointerLeave={tip.hide}>
            <text className="viz-row-label" x={0} y={r.y + 16}>
              {r.label}
            </text>
            <rect className="mem-weights" x={X} y={r.y} width={w(r.a)} height={24} />
            <rect className="mem-kv" x={X + w(r.a)} y={r.y} width={w(r.b)} height={24} />
          </g>
        ))}
        <path className="mem-limit" d={`M${X + w(gpu)} 18 V138`} />
        <text className="mem-limit-text" x={X + w(gpu)} y={12} textAnchor="middle">
          one {gpu} GiB GPU
        </text>
        {rows.map((r) => (
          <text key={r.label} className="chart-here ql-size" x={X + w(r.a + r.b) + 8} y={r.y + 16}>
            {r.text}
          </text>
        ))}
      </svg>
      <p className="viz-axis-text">Activations come on top, and grow with the batch and the text length.</p>
      {tip.node}
    </div>
  );
}
