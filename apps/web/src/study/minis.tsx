import * as React from "react";
import type { ModelConfig } from "@glassbox/shared-types";
import { landedShare, runToy, sampleIndex, seededRandom, softmax, topK, topP, transformerParams, type ToyTarget } from "@glassbox/inference-core";
import { Slider } from "../components/controls";

const pct = (x: number, digits = 1) => `${(x * 100).toFixed(digits)}%`;

/* ── Sampling: temperature, top-k, top-p on a fixed set of logits ───── */

const CANDIDATES = ["Paris", "a", "the", "located", "one", "in", "known", "home", "not", "Lyon"];
/** Typed in by hand for the example; not produced by a model. */
const LOGITS = [6.2, 3.9, 3.6, 3.1, 2.6, 2.4, 2.0, 1.7, 1.2, 0.9];

export function SamplingMini() {
  const [temperature, setTemperature] = React.useState(1);
  const [k, setK] = React.useState(10);
  const [p, setP] = React.useState(1);
  const [draws, setDraws] = React.useState<number[]>([]);
  const seed = React.useRef(1);

  const base = softmax(LOGITS, temperature);
  const kept = topP(topK(base, k), p);
  const survivors = kept.filter((x) => x > 0).length;
  const draw = () => {
    const u = seededRandom(seed.current++)();
    setDraws((list) => [...list.slice(-11), sampleIndex(kept, u)]);
  };

  return (
    <figure className="mini">
      <figcaption className="mini-title">
        Try it: next token after “The capital of France is” <span className="tag">example logits</span>
      </figcaption>
      <div className="mini-controls">
        <Slider label="Temperature" value={temperature} min={0.1} max={2} step={0.05} display={temperature.toFixed(2)} onChange={setTemperature} />
        <Slider label="Top-k" value={k} min={1} max={10} onChange={setK} />
        <Slider label="Top-p" value={p} min={0.05} max={1} step={0.05} display={p.toFixed(2)} onChange={setP} />
      </div>
      <ol className="bars">
        {CANDIDATES.map((token, i) => (
          <li key={token} data-dropped={kept[i] === 0 ? "" : undefined}>
            <span className="bar-name">{token}</span>
            <span className="bar-track">
              <span className="bar-ghost" style={{ width: pct(base[i]!, 2) }} />
              <span className="bar-fill" style={{ width: pct(kept[i]!, 2) }} />
            </span>
            <span className="bar-value">{kept[i] === 0 ? "dropped" : pct(kept[i]!)}</span>
          </li>
        ))}
      </ol>
      <div className="mini-row">
        <button type="button" className="try" onClick={draw}>
          Draw a token
        </button>
        <span className="mini-readout">
          {survivors} of 10 candidates can be picked{draws.length ? ` · drawn: ${draws.map((i) => CANDIDATES[i]).join(", ")}` : ""}
        </span>
      </div>
      <p className="mini-note">
        The ten logits are written by hand, not taken from a model. Everything after them is the real calculation: softmax(logits ÷ T), then top-k, then top-p, then renormalize. The faint bar is the
        probability before filtering.
      </p>
    </figure>
  );
}

/* ── Causal mask: what prefill computes, and what one decode step computes ── */

const WORDS = ["The", "cat", "sat", "on", "the", "mat"];

export function MaskMini({ phase }: { phase: "prefill" | "decode" }) {
  const cell = 26;
  const pad = 44;
  const n = WORDS.length;
  return (
    <figure className="mini">
      <figcaption className="mini-title">Who can attend to whom: {phase === "prefill" ? "prefill computes every allowed score at once" : "a decode step computes one row"}</figcaption>
      <svg className="mask" viewBox={`0 0 ${pad + n * cell + 8} ${pad + n * cell + 8}`} role="img" aria-label={`Causal attention mask for ${n} tokens. Each token attends to itself and earlier tokens only.`}>
        {WORDS.map((word, i) => (
          <React.Fragment key={i}>
            <text className="mask-word" x={pad - 6} y={pad + i * cell + cell / 2 + 3.5} textAnchor="end">
              {word}
            </text>
            <text className="mask-word" x={pad + i * cell + cell / 2} y={pad - 8} textAnchor="middle">
              {word}
            </text>
          </React.Fragment>
        ))}
        {WORDS.map((_, row) =>
          WORDS.map((__, col) => {
            const allowed = col <= row;
            const now = allowed && (phase === "prefill" || row === n - 1);
            return <rect key={`${row}-${col}`} className="mask-cell" data-state={!allowed ? "masked" : now ? "now" : "earlier"} x={pad + col * cell + 1} y={pad + row * cell + 1} width={cell - 2} height={cell - 2} />;
          }),
        )}
      </svg>
      <ul className="mini-legend">
        <li data-state="now">computed in this pass</li>
        {phase === "decode" ? <li data-state="earlier">computed in earlier passes; their keys and values are read from the cache</li> : null}
        <li data-state="masked">masked: a token cannot look ahead</li>
      </ul>
      <p className="mini-note">Rows are the token asking (query), columns the token being looked at (key). Switch between prefill and decode above the map.</p>
    </figure>
  );
}

/* ── Where the parameters are ──────────────────────────────────────── */

export function ParamsMini({ model }: { model: ModelConfig }) {
  const p = transformerParams(model);
  const parts = [
    { name: "Embedding", value: p.embedding },
    { name: `Attention × ${model.numLayers}`, value: p.attention.total * model.numLayers },
    { name: `MLP × ${model.numLayers}`, value: p.mlp * model.numLayers },
    { name: "LM head", value: p.lmHead },
  ];
  return (
    <figure className="mini">
      <figcaption className="mini-title">
        Where the {(p.total / 1e9).toFixed(2)} B parameters are <span className="tag">calculated</span>
      </figcaption>
      <div className="stack" role="img" aria-label={parts.map((part) => `${part.name} ${pct(part.value / p.total)}`).join(", ")}>
        {parts.map((part, i) => (
          <span key={part.name} data-part={i} style={{ flexGrow: part.value }} />
        ))}
      </div>
      <ul className="stack-key">
        {parts.map((part, i) => (
          <li key={part.name} data-part={i}>
            {part.name} <b>{pct(part.value / p.total)}</b> <span>{(part.value / 1e6).toLocaleString("en-US", { maximumFractionDigits: 0 })} M</span>
          </li>
        ))}
      </ul>
      <p className="mini-note">Assumes a Llama-style block (no biases, RMSNorm, three-matrix SwiGLU MLP). The total matches the published size of this model exactly. Norm gains are too small to draw.</p>
    </figure>
  );
}

/* ── A diffusion model you can solve exactly ───────────────────────── */

const SIGMA = 0.22;
const BLOBS = [
  { x: -1.6, y: -1.6, weight: 0.25, name: "A" },
  { x: 1.6, y: -1.6, weight: 0.25, name: "B" },
  { x: -1.6, y: 1.6, weight: 0.25, name: "C" },
  { x: 1.6, y: 1.6, weight: 0.25, name: "D" },
];
const TARGET: ToyTarget = { blobs: BLOBS, sigma: SIGMA };
const VIEW = 3.4;
const SIZE = 300;
const px = (v: number) => ((v + VIEW) / (2 * VIEW)) * SIZE;

export interface ToyStart {
  readonly prompt: number;
  readonly scale: number;
  readonly steps: number;
}

export function DenoiseToy({ start }: { start: ToyStart }) {
  const [prompt, setPrompt] = React.useState(start.prompt);
  const [scale, setScale] = React.useState(start.scale);
  const [steps, setSteps] = React.useState(start.steps);
  const [seed, setSeed] = React.useState(1);
  const [frame, setFrame] = React.useState(start.steps);
  const [playing, setPlaying] = React.useState(false);

  const condition = React.useMemo<ToyTarget | undefined>(() => (prompt >= 0 ? { blobs: [{ ...BLOBS[prompt]!, weight: 1 }], sigma: SIGMA } : undefined), [prompt]);
  const run = React.useMemo(() => runToy({ target: TARGET, condition, scale, steps, count: 260, seed }), [condition, scale, steps, seed]);
  const shown = Math.min(frame, steps);

  // Any change to the run shows its result; Play then replays it from noise.
  React.useEffect(() => {
    setFrame(steps);
    setPlaying(false);
  }, [run, steps]);

  React.useEffect(() => {
    if (!playing) return;
    if (shown >= steps) {
      setPlaying(false);
      return;
    }
    const timer = window.setTimeout(() => setFrame(shown + 1), Math.max(60, 1400 / steps));
    return () => window.clearTimeout(timer);
  }, [playing, shown, steps]);

  const points = run.frames[shown]!;
  const goal = condition ?? TARGET;
  const landed = landedShare(run.frames[steps]!, goal, 3 * SIGMA);
  const count = points.length / 2;

  return (
    <figure className="mini">
      <figcaption className="mini-title">
        Try it: a diffusion model small enough to solve exactly <span className="tag">exact toy</span>
      </figcaption>
      <div className="toy">
        <svg className="toy-plot" viewBox={`0 0 ${SIZE} ${SIZE}`} role="img" aria-label={`${count} points after ${shown} of ${steps} sampler steps. ${pct(landed, 0)} finish on the target.`}>
          <rect className="toy-frame" x={0.5} y={0.5} width={SIZE - 1} height={SIZE - 1} />
          {BLOBS.map((b, i) => (
            <g key={b.name} className="toy-blob" data-on={prompt < 0 || prompt === i ? "" : undefined}>
              <circle cx={px(b.x)} cy={px(b.y)} r={(3 * SIGMA * SIZE) / (2 * VIEW)} />
              <text x={px(b.x)} y={px(b.y) + (b.y < 0 ? -36 : 44)} textAnchor="middle">
                {b.name}
              </text>
            </g>
          ))}
          {Array.from({ length: count }, (_, i) => (
            <circle key={i} className="toy-point" cx={px(points[2 * i]!)} cy={px(points[2 * i + 1]!)} r={1.7} />
          ))}
        </svg>
        <div className="mini-controls">
          <div className="ctl" role="group" aria-label="Prompt">
            <div className="ctl-head">
              <span>Prompt</span>
            </div>
            <div className="seg">
              <button type="button" aria-pressed={prompt < 0} onClick={() => setPrompt(-1)}>
                None
              </button>
              {BLOBS.map((b, i) => (
                <button key={b.name} type="button" aria-pressed={prompt === i} onClick={() => setPrompt(i)}>
                  “{b.name}”
                </button>
              ))}
            </div>
          </div>
          <Slider label="Sampler steps" value={steps} min={1} max={50} onChange={setSteps} />
          {prompt >= 0 ? <Slider label="Guidance scale" value={scale} min={0} max={10} step={0.5} display={scale.toFixed(1)} onChange={setScale} hint="0 ignores the prompt · 1 follows it · above 1 exaggerates it" /> : null}
          <Slider label="Show after step" value={shown} min={0} max={steps} display={`${shown} / ${steps} · t = ${run.times[shown]!.toFixed(2)}`} onChange={(v) => { setPlaying(false); setFrame(v); }} />
          <div className="mini-row">
            <button type="button" className="try" onClick={() => { setFrame(0); setPlaying(true); }}>
              Play from noise
            </button>
            <button type="button" className="try" onClick={() => setSeed((s) => s + 1)}>
              New noise
            </button>
          </div>
          <dl className="mini-stats">
            <dt>Denoiser evaluations</dt>
            <dd>
              {steps} step{steps === 1 ? "" : "s"} × {condition ? 2 : 1} = <b>{run.evaluations}</b>
            </dd>
            <dt>Finished on the target</dt>
            <dd>
              <b>{pct(landed, 0)}</b> of {count} points
            </dd>
          </dl>
        </div>
      </div>
      <p className="mini-note">
        The “images” are 2D points and the “dataset” is four round blobs (rings mark 3σ). For this dataset the ideal denoiser output has a closed form, so no network is involved: the only error is the
        sampler’s step size. The sampler and the guidance formula are the same ones a flow-matching image model uses. A prompt here means “draw from this blob”.
      </p>
    </figure>
  );
}
