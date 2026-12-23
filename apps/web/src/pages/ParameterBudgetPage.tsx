import * as React from "react";
import { PARAM_MODELS, paramBudget, widen, type ParamBudget, type ParamDesign, type ParamModelId } from "@glassbox/inference-core";
import { Segmented, Slider } from "../components/controls";
import { Lesson, type LessonStep } from "../components/Lesson";
import { useTooltip } from "../components/Tooltip";
import { PlayerBar, usePlayer } from "../components/motion";
import { VisualizerPage } from "../components/VisualizerPage";
import { EXERCISES } from "../practice-files";
import { PARAMETER_STAGE } from "../study/architecture";
import { go } from "../study/route";
import "./viz.css";

const IDS = Object.keys(PARAM_MODELS) as ParamModelId[];
const shape = (id: ParamModelId): ParamDesign => PARAM_MODELS[id].design;
const START = shape("llama3.1-8b");
const HIDDEN = [512, 1024, 2048, 3072, 4096, 5120, 6144, 8192];
const RATIO = [2, 2.5, 3, 3.5, 4, 5];
const VOCAB = [32_000, 64_000, 128_256, 151_936, 256_000];
const KV = [1, 2, 4, 8, 16, 32, 64];
const n = (x: number) => Math.round(x).toLocaleString("en-US");
const pct = (x: number, digits = 0) => `${(x * 100).toFixed(digits)}%`;
const big = (x: number) => (x >= 1e9 ? `${(x / 1e9).toFixed(x >= 99.95e9 ? 0 : x >= 9.995e9 ? 1 : 2)} B` : x >= 1e6 ? `${(x / 1e6).toFixed(x >= 1e8 ? 0 : 1)} M` : n(x));
const same = (a: object, b: object) => JSON.stringify(a) === JSON.stringify(b);
const nearest = (options: readonly number[], value: number) => options.reduce((best, o, i) => (Math.abs(o - value) < Math.abs(options[best]! - value) ? i : best), 0);

const PARTS = [
  { key: "embedding", label: "Embedding" },
  { key: "attention", label: "Attention" },
  { key: "mlp", label: "Feed-forward" },
  { key: "output", label: "Output" },
  { key: "small", label: "Norms and router" },
] as const;

/** The weights placed so far; `total` stays that of the whole model, so shares can be read against it. */
function countSoFar(budget: ParamBudget, placed: number, share: number, finished: boolean): ParamBudget & { counted: number } {
  if (finished) return { ...budget, counted: budget.total };
  const embedding = placed > 0 ? budget.embedding : 0;
  const [attention, mlp, small] = [budget.attention * share, budget.mlp * share, budget.small * share];
  return { ...budget, embedding, attention, mlp, small, output: 0, counted: embedding + attention + mlp + small };
}

export function ParameterBudgetPage({ tab }: { tab: string | null }) {
  const [m, setM] = React.useState<ParamDesign>(START);
  const player = usePlayer(8);
  const budget = React.useMemo(() => paramBudget(m), [m]);
  // The tables take one turn each and so does every layer, from top to bottom.
  const turns = m.layers + (m.tied ? 1 : 2);
  const placed = player.t >= 1 ? turns : Math.floor(player.t * (turns + 1));
  const layers = Math.max(0, Math.min(m.layers, placed - 1));
  const sofar = countSoFar(budget, placed, layers / m.layers, placed >= turns);
  /** A new shape is shown at once, and the drawing glides to it. */
  const show = (design: ParamDesign) => {
    setM(design);
    player.finish();
  };
  const change = (patch: Partial<ParamDesign>) => show({ ...m, ...patch });
  const kvOptions = KV.filter((v) => v <= m.heads);
  const resize = (hidden: number) => {
    const heads = Math.max(1, Math.round((m.heads * hidden) / m.hidden));
    change({ hidden, heads, kvHeads: Math.min(m.kvHeads, heads), mlp: Math.round((m.mlp * hidden) / m.hidden) });
  };
  const preset = (label: string, design: ParamDesign) => ({ label, run: () => show(design), on: same(m, design) });
  const small = shape("qwen3-0.6b");
  const mixtral = shape("mixtral-8x7b");
  const known = IDS.find((id) => same(shape(id), m));

  const steps: LessonStep[] = [
    {
      title: "Where 8 billion weights live",
      body: (
        <>
          <p>
            “8B” means eight billion learned numbers, or <b>parameters</b>. They sit in matrices, and nearly all of them are in the layers, which all have the same shape.
          </p>
          <p>
            Each layer has <b>attention</b>, where tokens read each other, and a <b>feed-forward</b> network, which works on each token alone.
          </p>
        </>
      ),
      tries: [preset("Llama 3.1 8B", START), preset("Llama 3.1 70B", shape("llama3.1-70b"))],
      watch: "Feed-forward holds 70% of the 8B model and 80% of the 70B model. Attention gets the fame, but not the weights.",
    },
    {
      title: "Width costs more than depth",
      body: (
        <>
          <p>
            Twice the <b>layers</b> means twice the layer weights. But a matrix has two sides, so twice the <b>width</b> makes both sides longer, and four times the weights.
          </p>
          <p>In the drawing, more depth adds rows. More width makes every row both taller and longer.</p>
        </>
      ),
      tries: [preset("8B", START), preset("Twice the layers", { ...START, layers: 64 }), preset("Twice the width", widen(START, 2))],
      watch: "8 billion becomes 15 billion with twice the layers, and 30 billion with twice the width.",
    },
    {
      title: "Small models pay for their vocabulary",
      body: (
        <>
          <p>The embedding table has one row for every token in the vocabulary, and the output layer needs a table of the same size. In a small model these tables are a large share.</p>
          <p>
            So small models often <b>tie</b> them: one table does both jobs.
          </p>
        </>
      ),
      tries: [preset("0.6B, tied", small), preset("0.6B, not tied", { ...small, tied: false }), preset("8B, not tied", shape("qwen3-8b"))],
      watch: "Without tying, 41% of the small model would be vocabulary tables. In the 8B model it is 15%.",
    },
    {
      title: "Sharing keys and values",
      body: (
        <>
          <p>
            With <b>grouped-query attention</b>, several query heads share one key head and one value head. That makes two of the four attention matrices smaller.
          </p>
          <p>The weights saved are a bonus. The main reason is the KV cache, which shrinks by the same factor for every request.</p>
        </>
      ),
      tries: [preset("32 key/value heads", { ...START, kvHeads: 32 }), preset("8, as in Llama", START), preset("Only 1", { ...START, kvHeads: 1 })],
      watch: "From 32 to 8 key/value heads, the model loses 9% of its weights. Its KV cache loses 75%.",
    },
    {
      title: "Big, but only partly used",
      body: (
        <>
          <p>
            A <b>mixture of experts</b> has several feed-forward networks in each layer. A small router picks two of them for each token, and the others rest.
          </p>
          <p>So the model can store more without more work per token. But all of it must still fit in memory.</p>
        </>
      ),
      tries: [preset("One feed-forward", { ...mixtral, experts: 1, active: 1 }), preset("8 experts, use 2", mixtral)],
      watch: "Mixtral holds 47 billion weights and uses 13 billion for each token. The faint parts of the drawing are resting.",
    },
  ];

  return (
    <VisualizerPage
      route="parameter-budget"
      tab={tab}
      name="Parameter budget"
      title="A dozen numbers decide where billions of weights go."
      lede="Every weight of a language model, drawn to scale. Resize the model and see which part grows."
      code={{
        title: "Count a model from its config, in plain Python",
        body: (
          <>
            It lists every tensor by name and shape, then counts and groups them. The totals match five released models exactly. This is the reference answer to the exercise in the Practice tab, so try that
            first if you want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.parameterBudget}
      questions={PARAMETER_STAGE.questions}
      compute={PARAMETER_STAGE.compute}
    >
      {(learning) => (
        <>
          <div className="lab" data-learning={learning ? "" : undefined}>
            <aside className="panel controls" aria-label="Model shape">
              <div className="ctl" role="group" aria-label="Start from a real model">
                <div className="ctl-head">
                  <span>Start from a real model</span>
                </div>
                <div className="tries">
                  {IDS.map((id) => (
                    <button key={id} type="button" className="try" aria-pressed={known === id} onClick={() => show(shape(id))}>
                      {PARAM_MODELS[id].name}
                    </button>
                  ))}
                </div>
              </div>
              <Slider label="Width (hidden size)" value={nearest(HIDDEN, m.hidden)} min={0} max={HIDDEN.length - 1} display={n(m.hidden)} onChange={(i) => resize(HIDDEN[i]!)} />
              <Slider label="Layers" value={m.layers} min={2} max={100} step={2} display={`${m.layers}`} onChange={(layers) => change({ layers })} />
              <Slider label="Feed-forward width" value={nearest(RATIO, m.mlp / m.hidden)} min={0} max={RATIO.length - 1} display={`${m.mlp / m.hidden} × width`} onChange={(i) => change({ mlp: RATIO[i]! * m.hidden })} />
              <Slider label="Key/value heads" value={Math.max(0, kvOptions.indexOf(m.kvHeads))} min={0} max={kvOptions.length - 1} display={`${m.kvHeads}`} hint={`Shared by ${m.heads} query heads.`} onChange={(i) => change({ kvHeads: kvOptions[i]! })} />
              <Slider label="Vocabulary" value={nearest(VOCAB, m.vocab)} min={0} max={VOCAB.length - 1} display={n(m.vocab)} onChange={(i) => change({ vocab: VOCAB[i]! })} />
              <Segmented label="Experts in each layer" value={m.experts} options={[1, 4, 8].map((v) => ({ value: v, label: v === 1 ? "None" : `${v}, use 2` }))} onChange={(experts) => change({ experts, active: experts === 1 ? 1 : 2 })} />
              <Segmented label="Output layer" value={m.tied ? "tied" : "own"} options={[{ value: "own", label: "Its own" }, { value: "tied", label: "Tied" }]} onChange={(v) => change({ tied: v === "tied" })} />
            </aside>

            <section className="viz-main" aria-label="The model's weights">
              <PlayerBar player={player} label="Count the weights">
                <b>{layers}</b> of {m.layers} layers · <b>{big(sofar.counted)}</b> of {big(budget.total)} weights
              </PlayerBar>
              <ModelMap m={m} budget={budget} placed={placed} />
              <Shares budget={sofar} />
              <Doubling m={m} total={budget.total} />
              <dl className="viz-stats">
                <div>
                  <dt>Weights</dt>
                  <dd>
                    {big(budget.total)}
                    <small>{n(budget.total)}</small>
                  </dd>
                </div>
                <div>
                  <dt>In each layer</dt>
                  <dd>
                    {big(budget.perLayer)}
                    <small>{m.layers} layers alike</small>
                  </dd>
                </div>
                <div>
                  <dt>Used for each token</dt>
                  <dd>
                    {big(budget.used)}
                    <small>{budget.used === budget.total ? "all of them" : `${pct(budget.used / budget.total)} of all`}</small>
                  </dd>
                </div>
                <div>
                  <dt>Size at 16 bits</dt>
                  <dd>
                    {((budget.total * 2) / 1e9).toFixed(1)} GB
                    <small>{(budget.total / 2 / 1e9).toFixed(1)} GB at 4 bits</small>
                  </dd>
                </div>
              </dl>
            </section>

            {learning ? <Lesson label="Lesson: the parameter budget" steps={steps} onClose={() => go("parameter-budget")} /> : null}
          </div>
          <div className="below">
            <section className="panel" aria-labelledby="pb-sum">
              <h2 id="pb-sum">The sum</h2>
              <dl className="viz-facts">
                <dt>tables</dt>
                <dd>
                  {n(m.vocab)} tokens × {n(m.hidden)}
                  {m.tied ? ", used twice but stored once" : ", twice"}: <b>{n(budget.embedding + budget.output)}</b>
                </dd>
                <dt>attention</dt>
                <dd>
                  Queries and output: 2 × {n(m.hidden)} × {n(m.heads * m.headDim)}. Keys and values: 2 × {n(m.hidden)} × {n(m.kvHeads * m.headDim)}. In {m.layers} layers: <b>{n(budget.attention)}</b>
                </dd>
                <dt>feed-fwd</dt>
                <dd>
                  3 matrices × {n(m.hidden)} × {n(m.mlp)}
                  {m.experts > 1 ? ` × ${m.experts} experts` : ""}, in {m.layers} layers: <b>{n(budget.mlp)}</b>
                </dd>
                <dt>the rest</dt>
                <dd>
                  Norms{m.experts > 1 ? " and routers" : ""}: <b>{n(budget.small)}</b>
                </dd>
              </dl>
            </section>
            <section className="panel" aria-labelledby="pb-check">
              <h2 id="pb-check">Is it right?</h2>
              <p className="viz-axis-text">
                {known
                  ? `${PARAM_MODELS[known].name}: the released files hold ${n(PARAM_MODELS[known].published)} weights. ${m.tied ? `They store the shared table twice; counted that way, this page gives ${n(paramBudget({ ...m, tied: false }).total)}.` : `This page counts ${n(budget.total)}.`} ${paramBudget({ ...m, tied: false }).total === PARAM_MODELS[known].published ? "An exact match." : ""}`
                  : "You changed the shape, so there is no released model to compare with. Choose a real one to check the count."}
              </p>
              <p className="viz-axis-text">
                This covers models with the common modern block: no biases, a three-matrix feed-forward layer and small scale-only norms. Shapes come from the models' public config files. When you change the width, the
                query heads and the feed-forward layer grow with it.
              </p>
            </section>
          </div>
        </>
      )}
    </VisualizerPage>
  );
}

/* ── Every weight, drawn to scale ────────────────────────────────────── */

const MAP_W = 760;
const MAP_H = 400;

/** The largest scale at which the whole model fits: `s` weights along every side of one unit of the drawing. */
function layout(m: ParamDesign) {
  const attention = 2 * (m.heads + m.kvHeads) * m.headDim;
  const mlp = 3 * m.mlp;
  const long = attention + m.experts * mlp;
  const tables = m.tied ? 1 : 2;
  let s = Math.sqrt(paramBudget(m).total / (MAP_W * MAP_H));
  for (; ; s *= 1.01) {
    const row = m.hidden / s;
    const columns = Math.floor((MAP_W + 14) / (long / s + 14 + 3));
    if (columns < 1) continue;
    const rows = Math.ceil(m.layers / columns);
    const strips = Math.ceil(m.vocab / s / MAP_W);
    const gap = row > 4 ? 2 : 0.8;
    const table = strips * (row + gap);
    const height = tables * table + 2 * 12 + rows * (row + gap);
    if (height <= MAP_H) return { s, row, rows, strips, gap, table, attention, mlp, height, column: long / s + 3 };
  }
}

const ModelMap = React.memo(function ModelMap({ m, budget, placed }: { m: ParamDesign; budget: ParamBudget; placed: number }) {
  const tip = useTooltip();
  const g = React.useMemo(() => layout(m), [m]);
  const top = (MAP_H - g.height) / 2;
  const layersTop = top + g.table + 12;
  const tableRects = (kind: "embedding" | "output", y: number) =>
    Array.from({ length: g.strips }, (_, i) => {
      const width = Math.min(MAP_W, m.vocab / g.s - i * MAP_W);
      return <rect key={`${kind}${i}`} className="weights" data-part={kind} data-later={placed < (kind === "embedding" ? 1 : m.layers + 2) ? "" : undefined} x={0} y={y + i * (g.row + g.gap)} width={width} height={g.row} onPointerMove={tip.show(`${kind === "embedding" ? (m.tied ? "Embedding, also used as the output layer" : "Embedding") : "Output layer"}: ${n(m.vocab)} × ${n(m.hidden)} = ${big(budget.embedding)}`)} onPointerLeave={tip.hide} />;
    });
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">
        The whole model, to scale <span className="tag">exact</span>
      </h2>
      <ul className="viz-legend">
        <li data-weights="embedding">vocabulary tables</li>
        <li data-weights="attention">attention</li>
        <li data-weights="mlp">feed-forward</li>
        {m.experts > 1 ? <li data-weights="idle">experts at rest</li> : null}
      </ul>
      <svg viewBox={`0 0 ${MAP_W} ${MAP_H}`} role="img" aria-label={`${m.layers} layers between ${m.tied ? "a shared vocabulary table" : "two vocabulary tables"}. ${PARTS.map((p) => `${p.label} ${pct(budget[p.key] / budget.total)}`).join(", ")}.`}>
        {tableRects("embedding", top)}
        {Array.from({ length: m.layers }, (_, i) => {
          const x = Math.floor(i / g.rows) * (g.column + 14);
          const y = layersTop + (i % g.rows) * (g.row + g.gap);
          const attention = g.attention / g.s;
          const expert = g.mlp / g.s;
          return (
            <g key={i} className="weights-layer" data-later={placed < i + 2 ? "" : undefined}>
              <rect className="weights" data-part="attention" x={x} y={y} width={attention} height={g.row} onPointerMove={tip.show(`Layer ${i + 1}, attention: ${big(budget.attention / m.layers)}`)} onPointerLeave={tip.hide} />
              {Array.from({ length: m.experts }, (_, e) => {
                // Which experts work changes from token to token; this is one example.
                const rests = m.experts > 1 && e !== (i * 3) % m.experts && e !== (i * 5 + 1 + ((i * 3) % m.experts === (i * 5 + 1) % m.experts ? 1 : 0)) % m.experts;
                return <rect key={e} className="weights" data-part="mlp" data-idle={rests ? "" : undefined} x={x + attention + 3 + e * expert} y={y} width={Math.max(0.5, expert - (m.experts > 1 ? 1 : 0))} height={g.row} onPointerMove={tip.show(`Layer ${i + 1}, ${m.experts > 1 ? `expert ${e + 1}${rests ? ", at rest" : ""}` : "feed-forward"}: ${big(3 * m.hidden * m.mlp)}`)} onPointerLeave={tip.hide} />;
              })}
            </g>
          );
        })}
        {m.tied ? null : tableRects("output", layersTop + g.rows * (g.row + g.gap) + 12)}
      </svg>
      <p className="viz-axis-text">
        Area is the number of weights. Top to bottom: the embedding table, {m.layers} layers (read down each column), {m.tied ? "and no output table, because it is shared" : "the output table"}. The drawing is always fitted to the frame: a 10 ×
        10 square is now {big((g.s * 10) ** 2)} weights.
      </p>
      {tip.node}
    </div>
  );
});

function Shares({ budget }: { budget: ParamBudget }) {
  return (
    <div className="viz-figure">
      <h2 className="viz-figure-title">Share of all weights</h2>
      <ol className="prob-bars loss-bars share-bars">
        {PARTS.map((p) => (
          <li key={p.key}>
            <span>{p.label}</span>
            <span className="prob-track">
              <span className="prob-after" data-part={p.key} style={{ width: `${(budget[p.key] / budget.total) * 100}%` }} />
            </span>
            <span className="prob-value">
              {big(budget[p.key])} · {budget[p.key] > 0 && budget[p.key] / budget.total < 0.001 ? "<0.1%" : pct(budget[p.key] / budget.total, 1)}
            </span>
          </li>
        ))}
      </ol>
    </div>
  );
}

function Doubling({ m, total }: { m: ParamDesign; total: number }) {
  const rows = [
    { label: "the width", design: widen(m, 2) },
    { label: "the layers", design: { ...m, layers: 2 * m.layers } },
    { label: "the feed-forward width", design: { ...m, mlp: 2 * m.mlp } },
    { label: "the key/value heads", design: 2 * m.kvHeads <= m.heads ? { ...m, kvHeads: 2 * m.kvHeads } : null },
    { label: "the vocabulary", design: { ...m, vocab: 2 * m.vocab } },
  ].map((r) => ({ ...r, times: r.design ? paramBudget(r.design).total / total : null }));
  return (
    <div className="viz-figure">
      <h2 className="viz-figure-title">If you double one thing, the model becomes…</h2>
      <ol className="prob-bars loss-bars">
        {rows.map((r) => (
          <li key={r.label}>
            <span>{r.label}</span>
            <span className="prob-track">
              <span className="prob-after" style={{ width: `${((r.times ?? 0) / 4) * 100}%` }} />
            </span>
            <span className="prob-value">{r.times === null ? "max" : `${r.times.toFixed(2)}×`}</span>
          </li>
        ))}
      </ol>
      <p className="viz-axis-text">The full track is 4×. Doubling the width also doubles the heads and the feed-forward width, as model families do.</p>
    </div>
  );
}
