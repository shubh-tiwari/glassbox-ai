import * as React from "react";
import { frameDistance, guidedVelocity, landedShare, runToy, type ToyMethod, type ToyRun, type ToyTarget } from "@glassbox/inference-core";
import { Segmented, Slider } from "../components/controls";
import { Lesson, type LessonStep } from "../components/Lesson";
import { useTooltip } from "../components/Tooltip";
import { PlayerBar, usePlayer } from "../components/motion";
import { VisualizerPage } from "../components/VisualizerPage";
import { EXERCISES } from "../practice-files";
import { resolveCompute } from "../study/StageView";
import { IMAGE_TRACK, defaultImageCtx } from "../study/image";
import { go } from "../study/route";
import "./viz.css";

const STAGES = IMAGE_TRACK.stages.filter((stage) => stage.id === "step" || stage.id === "cfg");
const QUESTIONS = STAGES.flatMap((stage) => stage.questions);
const COMPUTE = STAGES.flatMap((stage) => (stage.compute ?? []).map((q) => resolveCompute(q, defaultImageCtx())));

const SIGMA = 0.22;
const BLOBS = [
  { x: -1.6, y: -1.6, weight: 0.25, name: "A" },
  { x: 1.6, y: -1.6, weight: 0.25, name: "B" },
  { x: -1.6, y: 1.6, weight: 0.25, name: "C" },
  { x: 1.6, y: 1.6, weight: 0.25, name: "D" },
];
const TARGET: ToyTarget = { blobs: BLOBS, sigma: SIGMA };
const POINTS = 260;
const PATHS = 36;
const METHOD_LABEL: Record<ToyMethod, string> = { euler: "Euler", heun: "Heun" };
const pct = (x: number) => `${(x * 100).toFixed(0)}%`;

interface State {
  method: ToyMethod;
  steps: number;
  /** Blob index, or −1 for no prompt. */
  prompt: number;
  scale: number;
  seed: number;
}

const conditionOf = (prompt: number): ToyTarget | undefined => (prompt >= 0 ? { blobs: [{ ...BLOBS[prompt]!, weight: 1 }], sigma: SIGMA } : undefined);

export function DiffusionSamplerPage({ tab }: { tab: string | null }) {
  const [s, setS] = React.useState<State>({ method: "euler", steps: 20, prompt: -1, scale: 3, seed: 1 });
  const player = usePlayer(2.5 + 0.18 * Math.min(30, s.steps));
  const [arrows, setArrows] = React.useState(true);
  /** A changed setting shows its result at once; an example is played from noise. */
  const set = (patch: Partial<State>) => {
    setS((prev) => ({ ...prev, ...patch }));
    player.finish();
  };
  const play = (patch: Partial<State>) => {
    setS((prev) => ({ ...prev, ...patch }));
    player.show(0, 1);
  };
  const condition = React.useMemo(() => conditionOf(s.prompt), [s.prompt]);
  const run = React.useMemo(() => runToy({ target: TARGET, ...(condition ? { condition, scale: s.scale } : {}), steps: s.steps, count: POINTS, seed: s.seed, method: s.method }), [condition, s.scale, s.steps, s.seed, s.method]);
  const goal = condition ?? TARGET;
  const landed = landedShare(run.frames[s.steps]!, goal, 3 * SIGMA);

  // Within a step every point moves in a straight line, so the picture between two frames is exact for Euler.
  const clock = player.t * s.steps + 1e-6;
  const frame = Math.min(s.steps, Math.floor(clock));
  const within = frame < s.steps ? Math.max(0, clock - frame - 1e-5) : 0;
  const points = run.frames[frame]!.map((v, i) => (within ? v + (run.frames[frame + 1]![i]! - v) * within : v));
  const time = within ? run.times[frame]! + (run.times[frame + 1]! - run.times[frame]!) * within : run.times[frame]!;
  const landing = landedShare(points, goal, 3 * SIGMA);

  const steps: LessonStep[] = [
    {
      title: "Start from noise, follow the arrows",
      body: (
        <>
          <p>
            An image model does not draw. It starts from random noise and moves it, a little at a time, toward something that looks like its training data. At each moment the <b>denoiser</b> says which
            way to go.
          </p>
          <p>Here each “image” is one point, and the training data is four clusters, A to D. The arrows are the denoiser's directions.</p>
        </>
      ),
      tries: [
        { label: "Play", run: () => play({ method: "euler", steps: 20, prompt: -1 }) },
        { label: "Only noise", run: () => (set({ method: "euler", steps: 20, prompt: -1 }), player.seek(0)), on: player.t === 0 },
        { label: "Halfway", run: () => (set({ method: "euler", steps: 20, prompt: -1 }), player.seek(0.5)), on: s.steps === 20 && player.t === 0.5 },
      ],
      watch: "The arrows change as time passes. Early on they all point at the middle; later they split toward the nearest cluster.",
    },
    {
      title: "One step gives a blur",
      body: (
        <>
          <p>From pure noise, the denoiser cannot tell which cluster a point will end in. Its best guess is the average of all of them, and that is the dead centre, where there is no data.</p>
          <p>For images, the average of many pictures is a grey blur. That is why diffusion takes several steps.</p>
        </>
      ),
      tries: [1, 3, 10].map((n) => ({ label: `${n} step${n === 1 ? "" : "s"}`, run: () => play({ method: "euler", prompt: -1, steps: n }), on: s.steps === n })),
      watch: "The share that lands on a cluster: 0% with one step, most with three, nearly all with ten.",
    },
    {
      title: "A better step beats more steps",
      body: (
        <>
          <p>
            <b>Euler</b> goes straight in the current direction for the whole step. <b>Heun</b> looks at where that would land, asks again there, and uses the average.
          </p>
          <p>Each Heun step costs two denoiser calls. What matters is accuracy per call, because the denoiser takes nearly all the time.</p>
        </>
      ),
      tries: [
        { label: "Euler, 10 steps", run: () => play({ method: "euler", steps: 10, prompt: -1 }), on: s.method === "euler" && s.steps === 10 },
        { label: "Heun, 5 steps", run: () => play({ method: "heun", steps: 5, prompt: -1 }), on: s.method === "heun" && s.steps === 5 },
      ],
      watch: "Both make 10 calls. In the chart, the Heun dot is clearly lower. With only 4 calls or fewer, Euler wins.",
    },
    {
      title: "A prompt bends the field",
      body: (
        <>
          <p>
            With a prompt the model gives two directions: one with it and one without. <b>Classifier-free guidance</b> moves along the difference.
          </p>
          <p className="sum">v = v_none + s × (v_prompt − v_none)</p>
          <p>At scale 0 the prompt is ignored, at 1 it is followed. Above 1 it is exaggerated, which image models use to match the prompt more closely.</p>
        </>
      ),
      tries: [0, 1, 3, 10].map((scale) => ({ label: `Scale ${scale}`, run: () => play({ method: "euler", steps: 30, prompt: 1, scale }), on: s.prompt >= 0 && s.scale === scale })),
      watch: "At 1 the points fill cluster B. At 10 most are pushed past it. In images that shows up as harsh contrast and oversaturated colour.",
    },
  ];

  return (
    <VisualizerPage
      route="diffusion-sampler"
      tab={tab}
      name="Diffusion sampler"
      title="An image model walks noise toward data, one step at a time."
      lede="Watch 260 random points follow the denoiser's directions to the data. Change the number of steps, the solver and the prompt, and see what each costs and gains."
      code={{
        title: "Euler, Heun and guidance in a few lines each",
        body: (
          <>
            <code>velocity</code> is a perfect denoiser for this small dataset. <code>euler</code>, <code>heun</code> and <code>guided</code> are what a real image pipeline runs around its network. This is
            the reference answer to the exercise in the Practice tab, so try that first if you want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.diffusionSampler}
      questions={QUESTIONS}
      compute={COMPUTE}
    >
      {(learning) => (
        <>
          <div className="lab" data-learning={learning ? "" : undefined}>
            <aside className="panel controls" aria-label="Sampler settings">
              <Segmented label="Solver" value={s.method} options={(["euler", "heun"] as const).map((m) => ({ value: m, label: METHOD_LABEL[m] }))} onChange={(method) => set({ method })} />
              <Slider label="Steps" value={s.steps} min={1} max={50} onChange={(n) => set({ steps: n })} />
              <Segmented label="Prompt" value={s.prompt} options={[{ value: -1, label: "None" }, ...BLOBS.map((b, i) => ({ value: i, label: b.name }))]} onChange={(prompt) => set({ prompt })} />
              {s.prompt >= 0 ? <Slider label="Guidance scale" value={s.scale} min={0} max={10} step={0.5} display={s.scale.toFixed(1)} onChange={(scale) => set({ scale })} /> : null}
              <div className="tries">
                <button type="button" className="try" onClick={() => play({ seed: s.seed + 1 })}>
                  New noise
                </button>
                <button type="button" className="try" aria-pressed={arrows} onClick={() => setArrows((a) => !a)}>
                  Arrows
                </button>
              </div>
              <p className="ctl-hint">The directions come from an exact formula for these four clusters, not a trained network.</p>
            </aside>

            <section className="viz-main" aria-label="Sampling run">
              <PlayerBar player={player} label="Remove the noise">
                Step <b>{Math.min(s.steps, within ? frame + 1 : frame)}</b> of {s.steps} · t = <b>{time.toFixed(2)}</b> · {pct(landing)} on the data
              </PlayerBar>
              <div className="viz-pair">
                <Plot run={run} frame={frame} within={within} points={points} condition={condition} scale={s.scale} prompt={s.prompt} arrows={arrows} />
                <ErrorChart condition={condition} scale={s.scale} method={s.method} steps={s.steps} />
              </div>
              <dl className="viz-stats">
                <div>
                  <dt>Denoiser calls</dt>
                  <dd>
                    {run.evaluations}
                    <small>
                      {s.steps} step{s.steps === 1 ? "" : "s"}
                      {s.method === "heun" ? " × 2 (Heun)" : ""}
                      {condition ? " × 2 (guidance)" : ""}
                    </small>
                  </dd>
                </div>
                <div>
                  <dt>Finish on the data</dt>
                  <dd>
                    {pct(landed)}
                    <small>{condition ? `in cluster ${BLOBS[s.prompt]!.name}` : "in any cluster"}</small>
                  </dd>
                </div>
                <div>
                  <dt>Time now</dt>
                  <dd>
                    t = {time.toFixed(2)}
                    <small>1 is noise, 0 is data</small>
                  </dd>
                </div>
                <div>
                  <dt>Solver</dt>
                  <dd>{METHOD_LABEL[s.method]}</dd>
                </div>
              </dl>
            </section>

            {learning ? <Lesson label="Lesson: sampling from a diffusion model" steps={steps} onClose={() => go("diffusion-sampler")} /> : null}
          </div>
          <div className="below">
            <section className="panel" aria-labelledby="ds-formula">
              <h2 id="ds-formula">x_next = x − dt × v(x, t)</h2>
              <dl className="viz-facts">
                <dt>x</dt>
                <dd>The noisy image. Here, a point; in Stable Diffusion 1.5, a 4 × 64 × 64 latent.</dd>
                <dt>t</dt>
                <dd>How noisy it is: 1 at the start, 0 at the end.</dd>
                <dt>v(x, t)</dt>
                <dd>The denoiser's direction from data to noise. Going the other way removes noise.</dd>
                <dt>dt</dt>
                <dd>
                  The step size, 1 ÷ {s.steps} = {(1 / s.steps).toFixed(3)}.
                </dd>
              </dl>
            </section>
            <section className="panel" aria-labelledby="ds-real">
              <h2 id="ds-real">How this differs from a real model</h2>
              <dl className="viz-facts">
                <dt>the denoiser</dt>
                <dd>A real one is a large network that approximates the direction, so it adds its own errors.</dd>
                <dt>dimensions</dt>
                <dd>Two here, thousands there. The sampler and the guidance formula are the same.</dd>
                <dt>step spacing</dt>
                <dd>Real schedules use uneven steps, chosen for each model. These are even.</dd>
              </dl>
            </section>
          </div>
        </>
      )}
    </VisualizerPage>
  );
}

/* ── The plane: clusters, directions, paths and points ───────────────── */

const SIZE = 420;
const VIEW = 3.4;
const px = (v: number) => ((v + VIEW) / (2 * VIEW)) * SIZE;

function Plot({ run, frame, within, points, condition, scale, prompt, arrows }: { run: ToyRun; frame: number; within: number; points: ArrayLike<number>; condition: ToyTarget | undefined; scale: number; prompt: number; arrows: boolean }) {
  const t = run.times[frame]!;
  const field = React.useMemo(() => {
    const at = Array.from({ length: 11 }, (_, i) => -3 + i * 0.6);
    return at.flatMap((x) =>
      at.map((y) => {
        const [vx, vy] = guidedVelocity(x, y, Math.max(t, 0.02), TARGET, condition, scale);
        const size = Math.hypot(vx, vy) || 1;
        const length = 7 + 9 * Math.min(1, size / 4);
        return { x: px(x), y: px(y), dx: (-vx / size) * length, dy: (-vy / size) * length };
      }),
    );
  }, [t, condition, scale]);
  return (
    <div className="viz-figure">
      <h2 className="viz-figure-title">
        {within ? `During step ${frame + 1}` : frame === 0 ? "Pure noise" : frame === run.frames.length - 1 ? "The result" : `After step ${frame}`} <span className="tag">exact field</span>
      </h2>
      <svg viewBox={`0 0 ${SIZE} ${SIZE}`} role="img" aria-label={`${POINTS} points at t = ${t.toFixed(2)}.`}>
        <defs>
          <marker id="ds-head" viewBox="0 0 6 6" refX={4.5} refY={3} markerWidth={5} markerHeight={5} orient="auto">
            <path className="ds-head" d="M0 0.6 L5 3 L0 5.4 Z" />
          </marker>
          <clipPath id="ds-clip">
            <rect width={SIZE} height={SIZE} />
          </clipPath>
        </defs>
        <rect className="mem-gpu" x={0.5} y={0.5} width={SIZE - 1} height={SIZE - 1} />
        <g clipPath="url(#ds-clip)">
          {BLOBS.map((b, i) => (
            <g key={b.name} className="ds-blob" data-on={prompt < 0 || prompt === i ? "" : undefined}>
              <circle cx={px(b.x)} cy={px(b.y)} r={(3 * SIGMA * SIZE) / (2 * VIEW)} />
              <text x={px(b.x)} y={px(b.y) + (b.y < 0 ? -48 : 60)} textAnchor="middle">
                {b.name}
              </text>
            </g>
          ))}
          {arrows ? field.map((a, i) => <path key={i} className="ds-arrow" d={`M${a.x - a.dx / 2} ${a.y - a.dy / 2} l${a.dx} ${a.dy}`} markerEnd="url(#ds-head)" />) : null}
          {Array.from({ length: PATHS }, (_, i) => (
            <path key={i} className="ds-path" d={run.frames.slice(0, frame + 1).map((f, n) => `${n ? "L" : "M"}${px(f[2 * i]!).toFixed(1)} ${px(f[2 * i + 1]!).toFixed(1)}`).join(" ") + (within ? ` L${px(points[2 * i]!).toFixed(1)} ${px(points[2 * i + 1]!).toFixed(1)}` : "")} />
          ))}
          {Array.from({ length: POINTS }, (_, i) => (
            <circle key={i} className="ds-point" cx={px(points[2 * i]!)} cy={px(points[2 * i + 1]!)} r={2.4} />
          ))}
        </g>
      </svg>
      <p className="viz-axis-text">Circles: the clusters. Blue lines: the paths of {PATHS} of the points.</p>
    </div>
  );
}

/* ── Accuracy per denoiser call ──────────────────────────────────────── */

const STEP_LIST = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 25, 32, 40, 50];

const ErrorChart = React.memo(function ErrorChart({ condition, scale: liveScale, method, steps }: { condition: ToyTarget | undefined; scale: number; method: ToyMethod; steps: number }) {
  const tip = useTooltip();
  const scale = React.useDeferredValue(condition ? liveScale : 1);
  const measure = React.useMemo(() => {
    const end = (m: ToyMethod, n: number) => runToy({ target: TARGET, ...(condition ? { condition, scale } : {}), steps: n, count: 80, seed: 1, method: m }).frames[n]!;
    const best = end("heun", 200);
    return (m: ToyMethod, n: number) => frameDistance(end(m, n), best);
  }, [condition, scale]);
  const curves = React.useMemo(() => (["euler", "heun"] as const).map((m) => ({ m, pts: STEP_LIST.map((n) => ({ n, calls: n * (m === "heun" ? 2 : 1), error: measure(m, n) })) })), [measure]);
  const here = { calls: steps * (method === "heun" ? 2 : 1), error: React.useMemo(() => measure(method, steps), [measure, method, steps]) };
  const W = 420;
  const H = 420;
  const M = { left: 50, right: 16, top: 26, bottom: 44 };
  const LOW = 0.0005;
  const top = Math.max(10, ...curves.flatMap((c) => c.pts.map((p) => p.error)));
  const hi = Math.ceil(Math.log10(top));
  const lo = Math.floor(Math.log10(Math.max(LOW, Math.min(...curves.flatMap((c) => c.pts.map((p) => p.error))))));
  const x = (calls: number) => M.left + (Math.log2(calls) / Math.log2(100)) * (W - M.left - M.right);
  const y = (error: number) => M.top + ((hi - Math.log10(Math.max(error, 10 ** lo))) / (hi - lo)) * (H - M.top - M.bottom);
  const near = (event: React.PointerEvent<SVGRectElement>) => {
    const box = event.currentTarget.getBoundingClientRect();
    const calls = 2 ** (((event.clientX - box.left) / box.width) * Math.log2(100));
    const text = curves
      .map((c) => {
        const p = c.pts.reduce((a, b) => (Math.abs(Math.log(b.calls / calls)) < Math.abs(Math.log(a.calls / calls)) ? b : a));
        return `${METHOD_LABEL[c.m]}: ${p.calls} calls, off by ${p.error.toPrecision(2)}`;
      })
      .join(" · ");
    tip.show(text)(event);
  };
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">Accuracy for the work done</h2>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Error against denoiser calls for Euler and Heun. Now: ${METHOD_LABEL[method]} with ${here.calls} calls, off by ${here.error.toPrecision(2)}.`}>
        {Array.from({ length: hi - lo + 1 }, (_, i) => 10 ** (lo + i)).map((v) => (
          <g key={v}>
            <path className="chart-grid" d={`M${M.left} ${y(v)} H${W - M.right}`} />
            <text className="chart-tick" x={M.left - 7} y={y(v) + 4} textAnchor="end">
              {v < 1 ? v.toFixed(Math.round(-Math.log10(v))) : v}
            </text>
          </g>
        ))}
        {[1, 2, 5, 10, 20, 50, 100].map((v) => (
          <text key={v} className="chart-tick" x={x(v)} y={H - M.bottom + 17} textAnchor="middle">
            {v}
          </text>
        ))}
        <text className="viz-axis-label" x={M.left} y={12}>
          DISTANCE FROM THE EXACT RESULT
        </text>
        <text className="viz-axis-label" x={M.left} y={H - 6}>
          CALLS FOR ONE DIRECTION, LOG SCALE
        </text>
        {curves.map((c) => (
          <path key={c.m} className="chart-line" data-series={c.m === "euler" ? "1" : undefined} d={c.pts.map((p, i) => `${i ? "L" : "M"}${x(p.calls).toFixed(1)} ${y(p.error).toFixed(1)}`).join(" ")} />
        ))}
        <circle className="chart-dot" data-series={method === "euler" ? "1" : undefined} cx={x(here.calls)} cy={y(here.error)} r={6} />
        <rect className="chart-hit" x={M.left} y={M.top} width={W - M.left - M.right} height={H - M.top - M.bottom} onPointerMove={near} onPointerLeave={tip.hide} />
      </svg>
      <ul className="viz-legend" style={{ margin: "10px 0 4px" }}>
        <li data-key="weights">Euler</li>
        <li data-key="kv">Heun</li>
        <li data-key="none">Dot: your settings</li>
      </ul>
      {tip.node}
    </div>
  );
});
