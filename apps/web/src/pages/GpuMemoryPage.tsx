import * as React from "react";
import { GiB, MODEL_PRESETS, estimateKvCache, formatBytes, memoryBudget, transformerParams, weightBytes } from "@glassbox/inference-core";
import { Segmented, Slider } from "../components/controls";
import { Lesson, type LessonStep } from "../components/Lesson";
import { useTooltip } from "../components/Tooltip";
import { PlayerBar, usePlayer } from "../components/motion";
import { VisualizerPage } from "../components/VisualizerPage";
import { EXERCISES } from "../practice-files";
import { resolveCompute } from "../study/StageView";
import { go } from "../study/route";
import { TEXT_PRESETS, TEXT_TRACK, defaultTextCtx, type TextPresetId } from "../study/text";
import "./viz.css";

const GPUS = [16, 24, 48, 80] as const;
const WEIGHT_PRECISIONS = [
  { value: "FP16", label: "FP16" },
  { value: "INT8", label: "8-bit" },
  { value: "INT4", label: "4-bit" },
] as const;
type WeightPrecision = (typeof WEIGHT_PRECISIONS)[number]["value"];
const CONTEXTS = [512, 1024, 2048, 4096, 8192];
const SHORT: Record<TextPresetId, string> = { "llama3-8b": "8B", "llama2-7b": "7B", "llama2-70b": "70B" };

const STAGE = TEXT_TRACK.stages.find((stage) => stage.id === "serve")!;
const COMPUTE = (STAGE.compute ?? []).map((q) => resolveCompute(q, defaultTextCtx()));
const gib = (bytes: number, digits = 2) => `${(bytes / GiB).toFixed(digits)} GiB`;
const n = (x: number) => x.toLocaleString("en-US");

/** The first part of the clock loads the weights; the rest adds requests. */
const WEIGHTS_SHARE = 0.2;

interface State {
  gpu: (typeof GPUS)[number];
  preset: TextPresetId;
  precision: WeightPrecision;
  tokens: number;
  batch: number;
  reservePct: number;
}

/** Everything the page shows, from the tested formulas. */
function plan(s: State) {
  const model = MODEL_PRESETS[s.preset];
  const params = transformerParams(model).total;
  const weights = weightBytes(params, s.precision);
  const kvAt = (tokens: number) => estimateKvCache({ numLayers: model.numLayers, numKvHeads: model.numKvHeads, headDim: model.headDim, batchSize: 1, contextLength: tokens, precision: "FP16" }).totalBytes;
  const gpuBytes = s.gpu * GiB;
  const reserve = (s.reservePct / 100) * gpuBytes;
  const budgetAt = (tokens: number, batch: number) => memoryBudget({ gpuBytes, weightBytes: weights, kvPerRequestBytes: kvAt(tokens), batch, reserveBytes: reserve });
  return { model, params, weights, kv: kvAt(s.tokens), gpuBytes, reserve, budget: budgetAt(s.tokens, s.batch), budgetAt };
}

export function GpuMemoryPage({ tab }: { tab: string | null }) {
  const [s, setS] = React.useState<State>({ gpu: 24, preset: "llama3-8b", precision: "FP16", tokens: 4096, batch: 8, reservePct: 10 });
  const player = usePlayer(1.5 + Math.min(6.5, s.batch * 0.5));
  const set = (patch: Partial<State>) => {
    setS((prev) => {
      const next = { ...prev, ...patch };
      return { ...next, tokens: Math.min(next.tokens, MODEL_PRESETS[next.preset].maxContextLength) };
    });
    player.finish();
  };
  /** Requests are added to the ones already there, one at a time. */
  const load = (batch: number) => {
    setS((prev) => ({ ...prev, batch }));
    if (batch > s.batch) player.show(WEIGHTS_SHARE + (1 - WEIGHTS_SHARE) * (s.batch / batch), 1);
    else player.finish();
  };
  const p = plan(s);
  const loaded = Math.min(1, player.t / WEIGHTS_SHARE);
  const shown = player.t >= 1 ? s.batch : Math.max(0, Math.floor(((player.t - WEIGHTS_SHARE) / (1 - WEIGHTS_SHARE)) * s.batch + 1e-6));
  const live = p.budgetAt(s.tokens, shown);
  const { budget } = p;
  const contexts = CONTEXTS.filter((c) => c <= p.model.maxContextLength);
  const weightsFit = p.weights + p.reserve <= p.gpuBytes;
  const fill = () => load(Math.max(1, Math.min(64, budget.maxBatch)));

  const steps: LessonStep[] = [
    {
      title: "The weights are loaded once",
      body: (
        <>
          <p>
            A model's <b>weights</b> are its parameters. They are loaded into GPU memory once and shared by every request. Their size is the parameter count times the bytes per parameter.
          </p>
          <p className="sum">
            {n(p.params)} params × {s.precision === "FP16" ? 2 : s.precision === "INT8" ? 1 : 0.5} B = {gib(p.weights)}
          </p>
          <p>Storing each weight in fewer bits is called quantization. It costs a little quality and saves a lot of memory.</p>
        </>
      ),
      tries: WEIGHT_PRECISIONS.map((w) => ({ label: `${w.label} weights`, run: () => set({ preset: "llama3-8b", gpu: 24, precision: w.value }), on: s.precision === w.value })),
      watch: "The blue block. It halves from FP16 to 8-bit and halves again to 4-bit.",
    },
    {
      title: "Every request brings its own cache",
      body: (
        <>
          <p>
            While a request is being answered, the model keeps a <b>KV cache</b> for it: two vectors per token, per layer. Requests cannot share it, so each one running at the same time adds another
            block.
          </p>
          <p>That is the orange part. The number of blocks that fit is how many people the GPU can serve at once.</p>
        </>
      ),
      tries: [
        { label: "1 request", run: () => load(1), on: s.batch === 1 },
        { label: "8 requests", run: () => load(8), on: s.batch === 8 },
        { label: "Fill the GPU", run: fill, on: s.batch === budget.maxBatch },
        { label: "One too many", run: () => load(Math.min(64, budget.maxBatch + 1)), on: s.batch === budget.maxBatch + 1 },
      ],
      watch: "The bar reaching the GPU's limit, and the red overflow when one more request is added.",
    },
    {
      title: "Longer conversations, fewer users",
      body: (
        <>
          <p>
            The cache grows with every token in the conversation. Doubling the tokens per request doubles each orange block, so half as many fit.
          </p>
          <p>The chart below plots this: requests that fit, against tokens per request. It falls fast.</p>
        </>
      ),
      tries: contexts.map((tokens) => ({ label: `${n(tokens)} tokens`, run: () => set({ tokens }), on: s.tokens === tokens })),
      watch: "The dot sliding down the curve, and the “requests that fit” figure.",
    },
    {
      title: "Smaller weights buy room for requests",
      body: (
        <>
          <p>
            Whatever the weights do not use is available for caches. Going from FP16 to 4-bit weights on a 24 GiB card frees about 11 GiB for an 8B model, which is room for many more requests.
          </p>
          <p>This is the main reason quantized models are served: not speed, but capacity.</p>
        </>
      ),
      tries: [
        { label: "8B, FP16, 24 GiB", run: () => set({ preset: "llama3-8b", gpu: 24, precision: "FP16", tokens: 8192 }), on: s.preset === "llama3-8b" && s.precision === "FP16" && s.gpu === 24 },
        { label: "Same, 4-bit", run: () => set({ preset: "llama3-8b", gpu: 24, precision: "INT4", tokens: 8192 }), on: s.preset === "llama3-8b" && s.precision === "INT4" && s.gpu === 24 },
        { label: "Fill the GPU", run: fill, on: s.batch === budget.maxBatch },
      ],
      watch: "Requests that fit at 8,192 tokens: 6 with FP16 weights, 17 with 4-bit.",
    },
    {
      title: "Some models do not fit at all",
      body: (
        <>
          <p>
            A 70B model at FP16 needs about 128 GiB for its weights alone. No single 80 GiB card holds it. The choices are to quantize it, or to split it across several GPUs.
          </p>
          <p>Always check the weights first. If they do not fit, nothing else matters.</p>
        </>
      ),
      tries: [
        { label: "70B, FP16, 80 GiB", run: () => set({ preset: "llama2-70b", gpu: 80, precision: "FP16", batch: 1 }), on: s.preset === "llama2-70b" && s.precision === "FP16" },
        { label: "70B, 4-bit, 80 GiB", run: () => set({ preset: "llama2-70b", gpu: 80, precision: "INT4", batch: 1 }), on: s.preset === "llama2-70b" && s.precision === "INT4" },
      ],
      watch: "The blue block running past the end of the GPU, then fitting once the weights are 4-bit.",
    },
  ];

  return (
    <VisualizerPage
      route="gpu-memory"
      tab={tab}
      name="GPU memory budget"
      title="How many requests fit on one GPU?"
      lede="The weights are loaded once. Every request being answered adds its own KV cache on top. Pick a GPU and a model, then add requests until the memory runs out."
      code={{
        title: "The budget in about 35 lines",
        body: (
          <>
            <code>transformer_params</code> counts the weights of a Llama-style model, <code>kv_bytes_per_request</code> sizes one request's cache, and <code>max_requests</code> divides what is left.
            This is the reference answer to the exercise in the Practice tab, so try that first if you want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.gpuMemory}
      questions={STAGE.questions}
      compute={COMPUTE}
    >
      {(learning) => (
        <>
          <div className="lab" data-learning={learning ? "" : undefined}>
            <aside className="panel controls" aria-label="GPU and model settings">
              <Segmented label="GPU memory" value={s.gpu} options={GPUS.map((g) => ({ value: g, label: `${g} GiB` }))} onChange={(gpu) => set({ gpu })} />
              <Segmented label="Model shape" value={s.preset} options={TEXT_PRESETS.map((id) => ({ value: id, label: SHORT[id], title: MODEL_PRESETS[id].name }))} onChange={(preset) => set({ preset })} />
              <p className="ctl-hint">
                {p.model.name}: {n(p.params)} parameters.
              </p>
              <Segmented label="Weight precision" value={s.precision} options={WEIGHT_PRECISIONS} onChange={(precision) => set({ precision })} />
              <Slider
                label="Tokens per request"
                value={contexts.indexOf(s.tokens)}
                min={0}
                max={contexts.length - 1}
                display={`${n(s.tokens)} tok`}
                hint="Prompt plus answer. The cache is kept at FP16."
                onChange={(i) => set({ tokens: contexts[i]! })}
              />
              <Slider label="Requests at once" value={s.batch} min={1} max={64} onChange={(batch) => set({ batch })} />
              <div className="tries">
                <button type="button" className="try" onClick={() => set({ batch: Math.max(1, s.batch - 1) })} disabled={s.batch <= 1}>
                  − 1
                </button>
                <button type="button" className="try" onClick={() => set({ batch: Math.min(64, s.batch + 1) })} disabled={s.batch >= 64}>
                  + 1
                </button>
                <button type="button" className="try" onClick={fill} disabled={budget.maxBatch < 1}>
                  Fill the GPU
                </button>
              </div>
              <Slider label="Reserve" value={s.reservePct} min={0} max={20} step={5} display={`${s.reservePct}%`} hint="Kept free for activations and allocator overhead." onChange={(reservePct) => set({ reservePct })} />
            </aside>

            <section className="viz-main" aria-label="GPU memory">
              <PlayerBar player={player} label="Load the GPU">
                {loaded < 1 ? (
                  "Loading the weights. Every request shares them."
                ) : (
                  <>
                    <b>{shown}</b> of {s.batch} request{s.batch === 1 ? "" : "s"} loaded, each with its own KV cache{live.fits ? "." : ". That is more than the GPU can hold."}
                  </>
                )}
              </PlayerBar>
              <MemoryBar s={s} plan={p} batch={shown} live={live} loaded={loaded} />
              <dl className="viz-stats">
                <div>
                  <dt>Weights</dt>
                  <dd>{gib(p.weights)}</dd>
                </div>
                <div>
                  <dt>KV cache per request</dt>
                  <dd>{formatBytes(p.kv)}</dd>
                </div>
                <div>
                  <dt>Requests that fit</dt>
                  <dd>{weightsFit ? n(budget.maxBatch) : "0"}</dd>
                </div>
                <div data-status={live.fits ? undefined : "bad"}>
                  <dt>{live.fits ? "Free" : "Over by"}</dt>
                  <dd>
                    {live.fits ? "✓ " : "✕ "}
                    {gib(Math.abs(live.freeBytes))}
                  </dd>
                </div>
              </dl>
              <CapacityChart s={s} plan={p} />
            </section>

            {learning ? <Lesson label="Lesson: the GPU memory budget" steps={steps} onClose={() => go("gpu-memory")} /> : null}
          </div>

          <div className="below">
            <section className="panel" aria-labelledby="mem-formula">
              <h2 id="mem-formula">
                requests = ⌊(GPU − reserve − weights) ÷ KV per request⌋ <span className="tag">calculated</span>
              </h2>
              <dl className="viz-facts">
                <dt>GPU</dt>
                <dd>{gib(p.gpuBytes, 0)}</dd>
                <dt>reserve</dt>
                <dd>
                  {s.reservePct}% of the GPU = {gib(p.reserve)}
                </dd>
                <dt>weights</dt>
                <dd>
                  {n(p.params)} parameters × {s.precision === "FP16" ? 16 : s.precision === "INT8" ? 8 : 4} bits ÷ 8 = <b>{gib(p.weights)}</b>
                </dd>
                <dt>KV per request</dt>
                <dd>
                  2 × {p.model.numLayers} layers × {p.model.numKvHeads} KV heads × {p.model.headDim} × 2 B × {n(s.tokens)} tokens = <b>{formatBytes(p.kv)}</b>
                </dd>
                <dt>requests</dt>
                <dd>
                  {weightsFit ? (
                    <>
                      ⌊({gib(p.gpuBytes, 0)} − {gib(p.reserve)} − {gib(p.weights)}) ÷ {formatBytes(p.kv)}⌋ = <b>{n(budget.maxBatch)}</b>
                    </>
                  ) : (
                    <>
                      The weights and reserve need {gib(p.weights + p.reserve)}, more than the GPU has. <b>0</b> requests.
                    </>
                  )}
                </dd>
              </dl>
            </section>
            <section className="panel" aria-labelledby="mem-notes">
              <h2 id="mem-notes">What this leaves out</h2>
              <dl className="viz-facts">
                <dt>real lengths</dt>
                <dd>Every request is counted at the full {n(s.tokens)} tokens. Real requests vary, and engines pack them by actual length, so more usually fit.</dd>
                <dt>quantized weights</dt>
                <dd>8-bit and 4-bit formats also store scales. That adds a few percent, which this page does not count.</dd>
                <dt>speed</dt>
                <dd>Fitting in memory says nothing about how fast each request runs. More requests at once means each one waits longer per token.</dd>
              </dl>
            </section>
          </div>
        </>
      )}
    </VisualizerPage>
  );
}

type Plan = ReturnType<typeof plan>;

/* ── The GPU as one bar ──────────────────────────────────────────────── */

function MemoryBar({ s, plan: p, batch, live: budget, loaded }: { s: State; plan: Plan; batch: number; live: Plan["budget"]; loaded: number }) {
  const tip = useTooltip();
  const W = 720;
  const X = 10;
  const span = W - 2 * X;
  // The scale is set by the finished picture, so it holds still while requests load.
  const extent = Math.max(p.gpuBytes, p.budget.usedBytes);
  const px = (bytes: number) => (bytes / extent) * span;
  const limit = X + px(p.gpuBytes);
  const kvW = px(p.kv);
  const separate = kvW >= 6;
  const kvStart = X + px(p.weights);
  const reserveStart = kvStart + px(budget.kvBytes);
  const end = reserveStart + px(p.reserve);
  const Y = 44;
  const H = 54;
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">
        {s.gpu} GiB GPU · {p.model.name} · {batch} request{batch === 1 ? "" : "s"} of {n(s.tokens)} tokens
      </h2>
      <ul className="viz-legend">
        <li data-key="weights">Weights {gib(p.weights)}</li>
        <li data-key="kv">
          KV cache {batch} × {formatBytes(p.kv)} = {gib(budget.kvBytes)}
        </li>
        <li data-key="reserve">Reserve {gib(p.reserve)}</li>
        {budget.fits ? <li data-key="free">Free {gib(budget.freeBytes)}</li> : null}
      </ul>
      <svg className="gpu-bar" data-rest={loaded === 1 && batch === s.batch ? "" : undefined} viewBox={`0 0 ${W} 128`} role="img" aria-label={`GPU memory: weights ${gib(p.weights)}, KV cache ${gib(budget.kvBytes)} for ${batch} requests, reserve ${gib(p.reserve)}. ${budget.fits ? `Fits with ${gib(budget.freeBytes)} free.` : `Does not fit: over by ${gib(-budget.freeBytes)}.`}`}>
        <defs>
          <pattern id="mem-hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <path className="viz-hatch" data-strong="" d="M0 0 V6" />
          </pattern>
        </defs>
        <rect className="mem-gpu" x={X} y={Y} width={px(p.gpuBytes)} height={H} />
        <g onPointerMove={tip.show(`Weights · ${gib(p.weights)} · loaded once, shared by every request`)} onPointerLeave={tip.hide}>
          <rect className="mem-weights" x={X} y={Y} width={Math.max(0, px(p.weights) * loaded - 2)} height={H} />
          {px(p.weights) * loaded > 96 ? (
            <text className="mem-text" x={X + 10} y={Y + 32}>
              WEIGHTS
            </text>
          ) : null}
        </g>
        {separate ? (
          Array.from({ length: batch }, (_, i) => (
            <rect key={i} className="mem-kv" x={kvStart + i * kvW} y={Y} width={Math.max(1, kvW - 2)} height={H} onPointerMove={tip.show(`Request ${i + 1} of ${batch} · KV cache ${formatBytes(p.kv)}`)} onPointerLeave={tip.hide} />
          ))
        ) : (
          <rect className="mem-kv" x={kvStart} y={Y} width={Math.max(0, px(budget.kvBytes) - 2)} height={H} onPointerMove={tip.show(`${batch} requests · KV cache ${gib(budget.kvBytes)} in total`)} onPointerLeave={tip.hide} />
        )}
        {p.reserve > 0 ? (
          <rect className="mem-reserve" x={reserveStart} y={Y} width={Math.max(1, px(p.reserve) - 2)} height={H} onPointerMove={tip.show(`Reserve · ${gib(p.reserve)} · kept free for activations and overhead`)} onPointerLeave={tip.hide} />
        ) : null}
        {budget.fits ? null : <rect className="mem-over" x={limit} y={Y - 5} width={Math.max(2, end - limit - 2)} height={H + 10} />}
        <path className="mem-limit" d={`M${limit} ${Y - 16} V${Y + H + 10}`} />
        <text className="mem-limit-text" x={limit - 6} y={Y - 20} textAnchor="end">
          {s.gpu} GiB limit
        </text>
        <text className="mem-status" data-status={budget.fits ? "ok" : "bad"} x={X} y={Y + H + 26}>
          {budget.fits ? `✓ Fits · ${gib(budget.freeBytes)} free` : `✕ Does not fit · ${gib(-budget.freeBytes)} over the limit`}
        </text>
      </svg>
      {tip.node}
    </div>
  );
}

/* ── Requests that fit, against tokens per request ───────────────────── */

function CapacityChart({ s, plan: p }: { s: State; plan: Plan }) {
  const tip = useTooltip();
  const [hover, setHover] = React.useState<number | null>(null);
  const W = 720;
  const H = 250;
  const M = { left: 52, right: 20, top: 18, bottom: 40 };
  const minT = 256;
  const maxT = p.model.maxContextLength;
  const samples = React.useMemo(() => {
    const count = 60;
    return Array.from({ length: count + 1 }, (_, i) => {
      const tokens = Math.round(minT * (maxT / minT) ** (i / count));
      return { tokens, fit: p.budgetAt(tokens, 1).maxBatch };
    });
  }, [p.weights, p.gpuBytes, p.reserve, maxT]); // eslint-disable-line react-hooks/exhaustive-deps
  const top = samples[0]!.fit;
  const here = p.budget.maxBatch;
  const title = <h2 className="viz-figure-title">Requests that fit, by tokens per request</h2>;
  if (top === 0) {
    return (
      <div className="viz-figure">
        {title}
        <p className="note">The weights and reserve already exceed this GPU, so no request fits at any length. Try fewer bits per weight or a larger GPU.</p>
      </div>
    );
  }
  const step = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000].find((v) => top / v <= 5) ?? 1000;
  const yMax = Math.ceil(top / step) * step;
  const x = (tokens: number) => M.left + (Math.log2(tokens / minT) / Math.log2(maxT / minT)) * (W - M.left - M.right);
  const y = (fit: number) => H - M.bottom - (fit / yMax) * (H - M.top - M.bottom);
  const xTicks = Array.from({ length: Math.log2(maxT / minT) + 1 }, (_, i) => minT * 2 ** i);
  const yTicks = Array.from({ length: yMax / step + 1 }, (_, i) => i * step);
  const line = samples.map((pt, i) => `${i ? "L" : "M"}${x(pt.tokens).toFixed(1)} ${y(pt.fit).toFixed(1)}`).join(" ");
  const onMove = (event: React.PointerEvent<SVGRectElement>) => {
    const box = event.currentTarget.getBoundingClientRect();
    const at = ((event.clientX - box.left) / box.width) * (W - M.left - M.right) + M.left;
    const nearest = samples.reduce((best, pt, i) => (Math.abs(x(pt.tokens) - at) < Math.abs(x(samples[best]!.tokens) - at) ? i : best), 0);
    setHover(nearest);
    tip.show(`${n(samples[nearest]!.tokens)} tokens → ${n(samples[nearest]!.fit)} request${samples[nearest]!.fit === 1 ? "" : "s"} fit`)(event);
  };
  const batchY = s.batch <= yMax ? y(s.batch) : null;
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      {title}
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Requests that fit falls from ${n(top)} at 256 tokens to ${n(samples[samples.length - 1]!.fit)} at ${n(maxT)} tokens. At ${n(s.tokens)} tokens, ${n(here)} fit.`}>
        {yTicks.map((t) => (
          <g key={t}>
            <path className="chart-grid" d={`M${M.left} ${y(t)} H${W - M.right}`} />
            <text className="chart-tick" x={M.left - 8} y={y(t) + 4} textAnchor="end">
              {n(t)}
            </text>
          </g>
        ))}
        {xTicks.map((t) => (
          <text key={t} className="chart-tick" x={x(t)} y={H - M.bottom + 16} textAnchor="middle">
            {n(t)}
          </text>
        ))}
        <text className="viz-axis-label" x={M.left} y={H - 6}>
          TOKENS PER REQUEST
        </text>
        <text className="viz-axis-label" x={M.left} y={11}>
          REQUESTS THAT FIT
        </text>
        {batchY !== null ? (
          <g>
            <path className="chart-ref" d={`M${M.left} ${batchY} H${W - M.right}`} />
            <text className="chart-ref-text" x={M.left + 8} y={batchY - 6}>
              {s.batch} running now
            </text>
          </g>
        ) : null}
        <path className="chart-line" d={line} />
        {hover !== null ? <path className="chart-cross" d={`M${x(samples[hover]!.tokens)} ${M.top} V${H - M.bottom}`} /> : null}
        {hover !== null ? <circle className="chart-dot" data-hover="" cx={x(samples[hover]!.tokens)} cy={y(samples[hover]!.fit)} r={4} /> : null}
        <circle className="chart-dot" cx={x(s.tokens)} cy={y(here)} r={5.5} />
        <text className="chart-here" x={x(s.tokens) + (x(s.tokens) > W - 190 ? -4 : 10)} y={y(here) - 20} textAnchor={x(s.tokens) > W - 190 ? "end" : "start"}>
          {n(here)} fit at {n(s.tokens)} tokens
        </text>
        <rect className="chart-hit" x={M.left} y={M.top} width={W - M.left - M.right} height={H - M.top - M.bottom} onPointerMove={onMove} onPointerLeave={() => (setHover(null), tip.hide())} />
      </svg>
      {tip.node}
    </div>
  );
}
