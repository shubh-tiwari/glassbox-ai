import * as React from "react";
import { ADAM_FP32_BYTES, GiB, MODEL_PRESETS, formatBytes, loraForModel, lowRank, lowRankError, spectrum, weightBytes, type LoraTarget } from "@glassbox/inference-core";
import { Segmented, Slider } from "../components/controls";
import { Lesson, type LessonStep } from "../components/Lesson";
import { useTooltip } from "../components/Tooltip";
import { PlayerBar, useEased, usePlayer } from "../components/motion";
import { VisualizerPage } from "../components/VisualizerPage";
import { EXERCISES } from "../practice-files";
import { trainingStage } from "../study/training";
import { go } from "../study/route";
import { TEXT_PRESETS, type TextPresetId } from "../study/text";
import "./viz.css";

const STAGE = trainingStage("lora");
const N = 8;
const CHANGES = { simple: { label: "Structured", decay: 0.3 }, medium: { label: "Mixed", decay: 0.7 }, none: { label: "No structure", decay: 1 } } as const;
type ChangeId = keyof typeof CHANGES;
const TARGETS = { qv: ["q", "v"], all: ["q", "k", "v", "o"] } as const satisfies Record<string, readonly LoraTarget[]>;
const MODEL_RANKS = [4, 8, 16, 32, 64, 128];
const SHORT: Record<TextPresetId, string> = { "llama3-8b": "8B", "llama2-7b": "7B", "llama2-70b": "70B" };
const n = (x: number) => x.toLocaleString("en-US");
const pct = (x: number, digits = 0) => `${(x * 100).toFixed(digits)}%`;

interface State {
  change: ChangeId;
  rank: number;
  preset: TextPresetId;
  modelRank: number;
  targets: keyof typeof TARGETS;
}

export function LoraPage({ tab }: { tab: string | null }) {
  const [s, setS] = React.useState<State>({ change: "simple", rank: 2, preset: "llama3-8b", modelRank: 8, targets: "qv" });
  const player = usePlayer(2 + s.rank);
  const set = (patch: Partial<State>) => setS((prev) => ({ ...prev, ...patch }));
  /** A changed setting shows its result at once; an example is built up piece by piece. */
  const to = (patch: Partial<State>) => {
    set(patch);
    player.finish();
  };
  const build = (patch: Partial<State>) => {
    set(patch);
    player.show(0, 1);
  };
  const sigmas = spectrum(CHANGES[s.change].decay);
  const full = lowRank(sigmas);
  // B · A is a sum of `rank` simple patterns, the strongest first. The clock adds them one at a time.
  const pieces = player.t * s.rank;
  const whole = Math.floor(pieces + 1e-6);
  const part = Math.max(0, pieces - whole);
  const [done, next] = [lowRank(sigmas, whole), lowRank(sigmas, Math.min(s.rank, whole + 1))];
  const approx = done.map((row, i) => row.map((x, j) => x + part * (next[i]![j]! - x)));
  const missed = full.map((row, i) => row.map((x, j) => x - approx[i]![j]!));
  const error = lowRankError(sigmas, s.rank);
  const energy = (rows: number[][]) => rows.flat().reduce((sum, x) => sum + x * x, 0);
  const captured = 1 - energy(missed) / energy(full);
  const model = MODEL_PRESETS[s.preset];
  const lora = loraForModel(model, s.modelRank, TARGETS[s.targets]);
  const frozen = weightBytes(lora.total, "FP16");
  const adapter = lora.trainable * ADAM_FP32_BYTES;
  const fullTune = lora.total * ADAM_FP32_BYTES;

  const steps: LessonStep[] = [
    {
      title: "Fine-tuning is a change to the weights",
      body: (
        <>
          <p>
            Take a trained weight matrix W and adapt it to a new task. The result is W plus some change, ΔW. Full fine-tuning learns every number in ΔW, and it is as big as W itself.
          </p>
          <p>The first grid is a small ΔW, 8 by 8. Blue raises a weight, orange lowers it.</p>
        </>
      ),
      tries: [{ label: "Start here", run: () => build({ change: "simple", rank: 1 }) }],
      watch: "The regular pattern in the first grid. That regularity is what LoRA relies on.",
    },
    {
      title: "Write the change as two thin matrices",
      body: (
        <>
          <p>
            <b>LoRA</b> freezes W and learns ΔW as B · A. B has 8 rows and r columns, A has r rows and 8 columns. The number r is the <b>rank</b>.
          </p>
          <p className="sum">W_new = W + (α ÷ r) × B · A</p>
        </>
      ),
      tries: [1, 2, 3].map((rank) => ({ label: `Rank ${rank}`, run: () => build({ change: "simple", rank }), on: s.rank === rank })),
      watch: "The middle grid becoming the first one, and the third, what is missed, fading out.",
    },
    {
      title: "It works if the change has structure",
      body: (
        <>
          <p>A low-rank product can only make regular patterns. If the change you need is regular, a small rank captures nearly all of it. If every number is independent, it cannot.</p>
          <p>In practice, adapting a model to a narrow task often needs only a low-rank change. That was the finding that made LoRA popular.</p>
        </>
      ),
      tries: (Object.keys(CHANGES) as ChangeId[]).map((change) => ({ label: CHANGES[change].label, run: () => build({ change, rank: 2 }), on: s.change === change })),
      watch: "At rank 2, what is missed: 9%, then 49%, then 87%.",
    },
    {
      title: "On a real model it is tiny",
      body: (
        <>
          <p>
            In the 8 × 8 example there is little to save. On a 4,096 × 4,096 matrix, rank 8 needs {n(8 * 8192)} numbers instead of {n(4096 * 4096)}.
          </p>
          <p>The adapter's size grows in step with the rank and with how many matrices you attach it to.</p>
        </>
      ),
      tries: [8, 64].map((modelRank) => ({ label: `Rank ${modelRank}`, run: () => set({ preset: "llama3-8b", modelRank, targets: "qv" }), on: s.modelRank === modelRank })),
      watch: "The share of the model being trained: 0.04% at rank 8, 0.34% at rank 64.",
    },
    {
      title: "The real saving is training memory",
      body: (
        <>
          <p>
            Every number you train also needs a gradient and two running averages for the Adam optimizer: 16 bytes in all. Full fine-tuning pays that for the whole model. LoRA pays it only for the
            adapter.
          </p>
          <p>The frozen weights are still loaded, so LoRA never needs less memory than running the model.</p>
        </>
      ),
      tries: TEXT_PRESETS.map((preset) => ({ label: `${SHORT[preset]} model`, run: () => set({ preset, modelRank: 8 }), on: s.preset === preset })),
      watch: "The two bars. For the 8B model it is about 120 GiB against 15 GiB.",
    },
  ];

  return (
    <VisualizerPage
      route="lora"
      tab={tab}
      name="LoRA"
      title="Change a huge matrix by training two thin ones."
      lede="LoRA freezes a model and learns only a small, low-rank change to it. See how much of a change a given rank can capture, then what that means for a real model's training memory."
      code={{
        title: "LoRA in about 50 lines of NumPy",
        body: (
          <>
            <code>factor</code> finds the best low-rank version of a change, and <code>LoRALinear</code> is a frozen layer with an adapter that can be merged. This is the reference answer to the exercise in
            the Practice tab, so try that first if you want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.lora}
      questions={STAGE.questions}
      compute={STAGE.compute}
    >
      {(learning) => (
        <>
          <div className="lab" data-learning={learning ? "" : undefined}>
            <aside className="panel controls" aria-label="LoRA settings">
              <Segmented label="The change to learn" value={s.change} options={(Object.keys(CHANGES) as ChangeId[]).map((id) => ({ value: id, label: CHANGES[id].label }))} onChange={(change) => to({ change })} />
              <Slider label="Rank in the 8 × 8 example" value={s.rank} min={1} max={N} onChange={(rank) => to({ rank })} />
              <p className="ctl-hint">The changes are constructed for this example, not taken from a trained model.</p>
              <Segmented label="Real model shape" value={s.preset} options={TEXT_PRESETS.map((id) => ({ value: id, label: SHORT[id], title: MODEL_PRESETS[id].name }))} onChange={(preset) => set({ preset })} />
              <Slider label="Rank on the real model" value={MODEL_RANKS.indexOf(s.modelRank)} min={0} max={MODEL_RANKS.length - 1} display={`${s.modelRank}`} onChange={(i) => set({ modelRank: MODEL_RANKS[i]! })} />
              <Segmented label="Attach to" value={s.targets} options={[{ value: "qv", label: "Q, V" }, { value: "all", label: "Q, K, V, O" }]} onChange={(targets) => set({ targets })} />
              <p className="ctl-hint">The attention projections in every layer.</p>
            </aside>

            <section className="viz-main" aria-label="Low-rank approximation">
              <PlayerBar player={player} label="Build the change">
                {pieces < s.rank ? "Adding pattern" : "All patterns added:"} <b>{Math.min(s.rank, whole + 1)}</b> of {s.rank} · <b>{pct(captured)}</b> of the change captured
              </PlayerBar>
              <Matrices full={full} approx={approx} missed={missed} rank={s.rank} built={pieces} />
              <dl className="viz-stats">
                <div>
                  <dt>Captured</dt>
                  <dd>
                    {pct(1 - error ** 2, 1)}
                    <small>of the change's energy</small>
                  </dd>
                </div>
                <div>
                  <dt>Missed</dt>
                  <dd>
                    {pct(error)}
                    <small>relative error</small>
                  </dd>
                </div>
                <div>
                  <dt>Trained, {SHORT[s.preset]}</dt>
                  <dd>{n(lora.trainable)}</dd>
                </div>
                <div>
                  <dt>Share of the model</dt>
                  <dd>{pct(lora.share, lora.share < 0.001 ? 3 : 2)}</dd>
                </div>
              </dl>
              <MemoryBars label={SHORT[s.preset]} frozen={frozen} adapter={adapter} fullTune={fullTune} />
            </section>

            {learning ? <Lesson label="Lesson: LoRA" steps={steps} onClose={() => go("lora")} /> : null}
          </div>

          <div className="below">
            <section className="panel" aria-labelledby="lora-size">
              <h2 id="lora-size">
                adapter = rank × (d_in + d_out) <span className="tag">calculated</span>
              </h2>
              <table className="viz-table" data-plain="">
                <thead>
                  <tr>
                    <th scope="col">Matrix</th>
                    <th scope="col">Shape</th>
                    <th scope="col">Full</th>
                    <th scope="col">Rank {s.modelRank}</th>
                  </tr>
                </thead>
                <tbody>
                  {TARGETS[s.targets].map((t) => {
                    const heads = t === "q" || t === "o" ? model.numHeads : model.numKvHeads;
                    const other = heads * model.headDim;
                    return (
                      <tr key={t}>
                        <th scope="row">W_{t.toUpperCase()}</th>
                        <td>
                          {n(model.hiddenSize)} × {n(other)}
                        </td>
                        <td>{n(model.hiddenSize * other)}</td>
                        <td>{n(s.modelRank * (model.hiddenSize + other))}</td>
                      </tr>
                    );
                  })}
                  <tr>
                    <th scope="row">× {model.numLayers} layers</th>
                    <td />
                    <td />
                    <td>
                      <b>{n(lora.trainable)}</b>
                    </td>
                  </tr>
                </tbody>
              </table>
            </section>
            <section className="panel" aria-labelledby="lora-notes">
              <h2 id="lora-notes">Good to know</h2>
              <dl className="viz-facts">
                <dt>starting point</dt>
                <dd>B starts at zero, so a new adapter leaves the model exactly as it was.</dd>
                <dt>serving</dt>
                <dd>Add B · A into W once and there is no extra cost. Or keep it separate and swap adapters per customer.</dd>
                <dt>file size</dt>
                <dd>This adapter is {formatBytes(weightBytes(lora.trainable, "FP16"))} at FP16. The model is {formatBytes(frozen)}.</dd>
                <dt>not counted</dt>
                <dd>Activations also need memory during training, for both methods, and grow with batch size and sequence length.</dd>
              </dl>
            </section>
          </div>
        </>
      )}
    </VisualizerPage>
  );
}

/* ── ΔW, its rank-r copy, and what is left over ──────────────────────── */

function Matrices({ full, approx, missed, rank, built }: { full: number[][]; approx: number[][]; missed: number[][]; rank: number; built: number }) {
  const tip = useTooltip();
  const CELL = 24;
  const SIZE = N * CELL;
  const GAP = 62;
  const peak = Math.max(...full.flat().map(Math.abs));
  const grids = [
    { title: "ΔW: the change you need", cells: full },
    { title: `B · A at rank ${Math.ceil(built - 1e-6)}`, cells: approx },
    { title: "What is missed", cells: missed },
  ];
  const W = 3 * SIZE + 2 * GAP + 20;
  const thin = 7; // drawn width of one rank in the small B and A shapes
  const x1 = 10 + SIZE + GAP;
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">
        A small example, 8 × 8 <span className="tag">calculated</span>
      </h2>
      <ul className="viz-legend">
        <li data-key="weights">raises a weight</li>
        <li data-key="kv">lowers it</li>
      </ul>
      <svg viewBox={`0 0 ${W} ${SIZE + 118}`} role="img" aria-label={`A weight change, its rank ${rank} approximation, and the difference.`}>
        {grids.map((grid, g) => {
          const x0 = 10 + g * (SIZE + GAP);
          return (
            <g key={g}>
              <text className="chart-here" x={x0} y={16}>
                {grid.title}
              </text>
              {grid.cells.map((row, i) =>
                row.map((value, j) => {
                  const share = Math.min(1, Math.abs(value) / peak);
                  return <rect key={`${i}-${j}`} className="lora-cell" x={x0 + j * CELL} y={28 + i * CELL} width={CELL - 2} height={CELL - 2} style={{ fill: share < 0.005 ? "transparent" : `color-mix(in srgb, var(--data-${value > 0 ? 1 : 2}) ${(share * 100).toFixed(0)}%, var(--anatomy-face))` }} onPointerMove={tip.show(`row ${i + 1}, column ${j + 1}: ${value >= 0 ? "+" : "−"}${Math.abs(value).toFixed(3)}`)} onPointerLeave={tip.hide} />;
                }),
              )}
              {g < 2 ? (
                <text className="lora-op" x={x0 + SIZE + GAP / 2 - 1} y={28 + SIZE / 2 + 7} textAnchor="middle">
                  {g === 0 ? "=" : "+"}
                </text>
              ) : null}
            </g>
          );
        })}
        <g>
          <rect className="lora-thin" x={x1} y={SIZE + 44} width={rank * thin} height={56} data-empty="" />
          <rect className="lora-thin" x={x1} y={SIZE + 44} width={built * thin} height={56} />
          <text className="viz-axis-note" x={x1 + rank * thin + 6} y={SIZE + 76}>
            B
          </text>
          <text className="lora-op" x={x1 + rank * thin + 26} y={SIZE + 78}>
            ·
          </text>
          <rect className="lora-thin" x={x1 + rank * thin + 42} y={SIZE + 44} width={56} height={rank * thin} data-empty="" />
          <rect className="lora-thin" x={x1 + rank * thin + 42} y={SIZE + 44} width={56} height={built * thin} />
          <text className="viz-axis-note" x={x1 + rank * thin + 104} y={SIZE + 44 + Math.max(10, (rank * thin) / 2 + 4)}>
            A
          </text>
          <text className="viz-axis-note" x={x1 + SIZE + GAP} y={SIZE + 66}>
            B is 8 × {rank}, A is {rank} × 8:
          </text>
          <text className="viz-axis-note" x={x1 + SIZE + GAP} y={SIZE + 84}>
            {rank * 16} numbers to train, not 64.
          </text>
          {rank >= 4 ? (
            <text className="viz-axis-note" x={x1 + SIZE + GAP} y={SIZE + 102}>
              No saving at this tiny size.
            </text>
          ) : null}
        </g>
      </svg>
      {tip.node}
    </div>
  );
}

/* ── Training memory: full fine-tuning against LoRA ──────────────────── */

function MemoryBars({ label, ...goal }: { label: string; frozen: number; adapter: number; fullTune: number }) {
  const tip = useTooltip();
  const [frozen, adapter, fullTune] = useEased([goal.frozen, goal.adapter, goal.fullTune]) as [number, number, number];
  const W = 720;
  const X = 128;
  const span = W - X - 100;
  const px = (bytes: number) => (bytes / fullTune) * span;
  const g = (bytes: number) => (bytes >= GiB / 10 ? `${(bytes / GiB).toFixed(1)} GiB` : formatBytes(bytes));
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">Memory to train the {label} model, before activations</h2>
      <ul className="viz-legend">
        <li data-key="weights">Frozen weights, FP16</li>
        <li data-key="kv">Being trained: weight, gradient and Adam, 16 B per number</li>
      </ul>
      <svg viewBox={`0 0 ${W} 92`} role="img" aria-label={`Full fine-tuning needs ${g(fullTune)}. LoRA needs ${g(frozen + adapter)}.`}>
        <text className="chart-here" x={0} y={26}>
          Full fine-tuning
        </text>
        <rect className="mem-kv" x={X} y={6} width={px(fullTune)} height={30} onPointerMove={tip.show(`Every parameter is trained · ${g(fullTune)}`)} onPointerLeave={tip.hide} />
        <text className="chart-here" x={X + px(fullTune) + 10} y={26}>
          {g(fullTune)}
        </text>
        <text className="chart-here" x={0} y={72}>
          LoRA
        </text>
        <rect className="mem-weights" x={X} y={52} width={px(frozen)} height={30} onPointerMove={tip.show(`Frozen weights · ${g(frozen)}`)} onPointerLeave={tip.hide} />
        <rect className="mem-kv" x={X + px(frozen) + 2} y={52} width={Math.max(2, px(adapter))} height={30} onPointerMove={tip.show(`Adapter, gradient and Adam · ${g(adapter)}`)} onPointerLeave={tip.hide} />
        <text className="chart-here" x={X + px(frozen) + Math.max(2, px(adapter)) + 14} y={72}>
          {g(frozen)} + {g(adapter)}
        </text>
      </svg>
      {tip.node}
    </div>
  );
}
