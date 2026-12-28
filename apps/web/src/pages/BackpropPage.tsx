import * as React from "react";
import { activate, backward, countWeights, createNetwork, descend, forward, gradientSizes, hasSkip, NET, NET_EXAMPLES, nudge, slope, trainNetwork, type Activation, type Backward, type Forward, type NetDesign, type Network } from "@glassbox/inference-core";
import { Slider } from "../components/controls";
import { Lesson, type LessonStep } from "../components/Lesson";
import { useTooltip } from "../components/Tooltip";
import { PlayerBar, usePlayer } from "../components/motion";
import { VisualizerPage } from "../components/VisualizerPage";
import { EXERCISES } from "../practice-files";
import { BACKPROP_STAGE } from "../study/backprop";
import { go } from "../study/route";
import "./viz.css";
import "./backprop.css";

const OPEN: NetDesign = { depth: 3, activation: "relu", scale: 1, skip: false };
/** The weight followed at first: one with something to show. */
const ALIVE = { layer: 1, unit: 1, input: 3 };
const RATE = 0.1;
const STEPS = 400;
const STARTS = [1, 2, 3, 4, 5];
const ACTIVATIONS: Readonly<Record<Activation, string>> = { sigmoid: "Sigmoid", tanh: "Tanh", relu: "ReLU" };
/** The clock: values go forward, the loss is read, blame comes back, then the network trains. */
const FORWARD = 0.3;
const LOSS = 0.36;
const BACK = 0.68;

interface Pick {
  readonly layer: number;
  readonly unit: number;
  readonly input: number;
}

const same = (a: object, b: object) => JSON.stringify(a) === JSON.stringify(b);
const part = (t: number, from: number, to: number) => Math.min(1, Math.max(0, (t - from) / (to - from)));
/** Plain digits where they are readable, a power of ten where they are not. */
function num(x: number): string {
  const size = Math.abs(x);
  if (!Number.isFinite(x)) return "∞";
  if (size === 0) return "0";
  const sign = x < 0 ? "−" : "";
  if (size >= 0.001 && size < 10_000) return sign + (size >= 100 ? size.toFixed(0) : size >= 0.1 ? size.toFixed(2) : size.toFixed(4));
  const power = Math.floor(Math.log10(size));
  const digits = [..."⁰¹²³⁴⁵⁶⁷⁸⁹"];
  return `${sign}${(size / 10 ** power).toFixed(1)} × 10${power < 0 ? "⁻" : ""}${[...String(Math.abs(power))].map((d) => digits[Number(d)]).join("")}`;
}
const lossText = (x: number) => (Number.isFinite(x) ? x.toFixed(3) : "blew up");
const layerName = (layer: number, depth: number) => (layer === depth ? "output" : `layer ${layer + 1}`);

export function BackpropPage({ tab }: { tab: string | null }) {
  const player = usePlayer(13);
  const [design, setDesign] = React.useState<NetDesign>(OPEN);
  const [seed, setSeed] = React.useState(1);
  const [at, setAt] = React.useState(3);
  const [picked, setPicked] = React.useState<Pick>(ALIVE);
  const change = (patch: Partial<NetDesign>) => (player.finish(), setDesign((d) => ({ ...d, ...patch })));
  const live = React.useDeferredValue(design);
  const net = React.useMemo(() => createNetwork(live, seed), [live, seed]);
  const example = NET_EXAMPLES[at]!;
  const pass = React.useMemo(() => forward(net, example), [net, example]);
  const back = React.useMemo(() => backward(net, example, pass), [net, example, pass]);
  const sizes = React.useMemo(() => gradientSizes(net), [net]);
  const losses = React.useMemo(() => trainNetwork(net, RATE, STEPS).losses, [net]);
  const pick = picked.layer < live.depth ? picked : { layer: live.depth, unit: 0, input: picked.input };
  const stepped = React.useMemo(() => forward(descend(net, back, RATE), example).loss, [net, back, example]);
  const exam = useExam(live);

  const preset = (label: string, d: Partial<NetDesign>, more: { at?: number; pick?: Pick } = {}) => {
    const goal = { ...OPEN, ...d };
    const example = more.at ?? 3;
    return {
      label,
      run: () => {
        setDesign(goal);
        setSeed(1);
        setAt(example);
        if (more.pick) setPicked(more.pick);
        player.show(0, 1);
      },
      on: same(design, goal) && seed === 1 && at === example && (!more.pick || same(pick, more.pick)),
    };
  };

  const last = losses.at(-1)!;
  const step = player.t >= 1 ? STEPS : Math.round(part(player.t, BACK, 1) * STEPS);
  const first = sizes[0]!;
  const out = sizes.at(-1)!;
  const total = countWeights(net);
  const learned = exam.filter((loss) => loss !== null && loss < 0.05).length;
  const [low, high] = [Math.min(...sizes), Math.max(...sizes)];
  const goals = [
    { text: "at least 8 hidden layers", now: String(live.depth), ok: live.depth >= 8 },
    { text: "every layer's gradient between 0.01 and 10", now: `${num(low)} to ${num(high)}`, ok: low >= 0.01 && high <= 10 },
    { text: `loss under 0.05 from all ${STARTS.length} random starts`, now: exam.includes(null) ? "training…" : `${learned} of ${STARTS.length}`, ok: learned === STARTS.length },
  ];

  const steps: LessonStep[] = [
    {
      title: "Forward, then back",
      body: (
        <>
          <p>Two numbers go in on the left. Every unit adds up what reaches it, each value times the weight on its line, and passes the result on. One number comes out.</p>
          <p>
            That number is wrong, and the <b>loss</b> says by how much. Then the error travels back over the same lines, and every weight learns its share of the blame. That share is its <b>gradient</b>.
          </p>
        </>
      ),
      tries: [preset("Play it", {}), preset("Another example", {}, { at: 0 })],
      watch: "Blue is a value on its way forward. Orange is blame on its way back. The thicker the line, the more of it.",
    },
    {
      title: "One weight: value times error",
      body: (
        <>
          <p>A weight needs only two numbers, one from each end of its line: the value that came in on the left, and the error that came back on the right.</p>
          <p className="sum">gradient = value in × error back</p>
          <p>
            Is that right? Change the weight by a tiny bit and see how the loss moves. The panel below the figure does both. Click any line to test it.
          </p>
        </>
      ),
      tries: [preset("An early weight", {}, { pick: { layer: 0, unit: 1, input: 0 } }), preset("A late weight", {}, { pick: { layer: 3, unit: 0, input: 1 } })],
      watch: "The two answers agree. But the nudge needs two runs for every single weight, and going back once gives all of them.",
    },
    {
      title: "Many layers multiply",
      body: (
        <>
          <p>
            On its way back, the error is multiplied at every layer by a weight and by the <b>slope</b> of the activation. A sigmoid's slope is never more than ¼.
          </p>
          <p>With eight layers that is eight small factors in a row, and almost nothing reaches the front. This is the <b>vanishing gradient</b>.</p>
        </>
      ),
      tries: [preset("2 layers", { activation: "sigmoid", depth: 2 }), preset("8 layers", { activation: "sigmoid", depth: 8 }), preset("8, with ReLU", { activation: "relu", depth: 8 })],
      watch: "With 2 sigmoid layers, layer 1 gets 30 times less gradient than the output. With 8, it gets 400,000 times less, and training changes nothing. ReLU keeps the two within a factor of 2, and the loss falls to 0.003.",
    },
    {
      title: "Start with the right size",
      body: (
        <>
          <p>ReLU has a slope of 1 or 0, so it does not shrink the error. Now the weights decide. If they start too small, every layer shrinks the signal. If too large, every layer grows it.</p>
          <p>
            In between, sizes stay about the same from layer to layer. For ReLU that is √2 ÷ √inputs, about 1.4 on the slider. It is called <b>He initialisation</b>.
          </p>
        </>
      ),
      tries: [preset("Too small", { depth: 8, scale: 0.6 }), preset("About right", { depth: 8, scale: 1.4 }), preset("Too large", { depth: 8, scale: 2.5 })],
      watch: "At 0.6 the output is almost 0 and the loss stays at 0.500. At 1.4 it falls to 0.002. At 2.5 the gradients are in the thousands and the first step blows everything up.",
    },
    {
      title: "Give the error a shortcut",
      body: (
        <>
          <p>
            A <b>skip connection</b> adds a layer's input to its output. Going back, the error can then pass a layer untouched: it is added to, not only multiplied.
          </p>
          <p>That is why networks with a hundred layers can be trained at all. Every transformer has two skips in each layer.</p>
        </>
      ),
      tries: [preset("Without", { depth: 8, scale: 0.6 }), preset("With skips", { depth: 8, scale: 0.6, skip: true }), preset("Skips, large weights", { depth: 8, scale: 1.4, skip: true })],
      watch: "The same small weights now train to a loss of 0.001. But skips add up too: with weights of 1.4, the first step blows up. Real networks add normalisation to keep the sum in check.",
    },
  ];

  return (
    <VisualizerPage
      route="backpropagation"
      tab={tab}
      name="Backpropagation"
      title="Send one error back, and every weight learns its part."
      lede="A small network makes a guess and gets it wrong. Follow the error back through it, then add layers until nothing arrives."
      code={{
        title: "A network and its backward pass, in NumPy",
        body: (
          <>
            <code>forward</code> keeps every value it computes, <code>backward</code> walks the layers in reverse and reuses them, <code>nudge</code> checks one weight without any calculus, and <code>train</code> is the
            loop. This is the reference answer to the exercise in the Practice tab, so try that first if you want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.backpropagation}
      questions={BACKPROP_STAGE.questions}
      compute={BACKPROP_STAGE.compute}
    >
      {(learning) => (
        <>
          <div className="lab" data-learning={learning ? "" : undefined}>
            <aside className="panel controls" aria-label="The network">
              <Slider label="Hidden layers" value={design.depth} min={1} max={10} onChange={(depth) => change({ depth })} />
              <div className="ctl" role="group" aria-label="Activation">
                <div className="ctl-head">
                  <span>Activation</span>
                </div>
                <div className="tries">
                  {(Object.keys(ACTIVATIONS) as Activation[]).map((activation) => (
                    <button key={activation} type="button" className="try" aria-pressed={design.activation === activation} onClick={() => change({ activation })}>
                      {ACTIVATIONS[activation]}
                    </button>
                  ))}
                </div>
                <Curve activation={design.activation} />
              </div>
              <Slider label="Starting weights" value={design.scale} min={0.2} max={2.5} step={0.1} display={`${design.scale.toFixed(1)} ÷ √inputs`} onChange={(scale) => change({ scale })} />
              <div className="tries">
                <button type="button" className="try" aria-pressed={design.skip} onClick={() => change({ skip: !design.skip })}>
                  Skip connections
                </button>
              </div>
              <div className="ctl" role="group" aria-label="Example to follow">
                <div className="ctl-head">
                  <span>Example to follow</span>
                </div>
                <div className="bp-examples">
                  {[...NET_EXAMPLES.keys()]
                    .sort((a, b) => NET_EXAMPLES[b]!.x[1]! - NET_EXAMPLES[a]!.x[1]! || a - b)
                    .map((i) => {
                      const { x, y } = NET_EXAMPLES[i]!;
                      const text = `Inputs ${x.map(num).join(" and ")}: the answer is ${y > 0 ? "+1" : "−1"}`;
                      return (
                        <button key={i} type="button" title={text} aria-label={text} aria-pressed={i === at} data-up={y > 0 ? "" : undefined} onClick={() => (setAt(i), player.show(0, BACK))}>
                          {y > 0 ? "+" : "−"}
                        </button>
                      );
                    })}
                </div>
                <p className="ctl-hint">The answer is +1 when both inputs have the same sign.</p>
              </div>
              <div className="tries">
                <button type="button" className="try" onClick={() => (setSeed((s) => s + 1), player.show(0, 1))}>
                  New start
                </button>
                <button type="button" className="try" onClick={() => (setDesign(OPEN), setSeed(1), setAt(3), setPicked(ALIVE), player.show(0, 1))}>
                  Reset
                </button>
              </div>
            </aside>

            <section className="viz-main" aria-label="The network, its gradients and its training">
              <PlayerBar player={player} label="Run the network and train it">
                {player.t < FORWARD ? (
                  <>
                    <b>Forward</b>: values move to the right
                  </>
                ) : player.t < LOSS ? (
                  <>
                    It says <b>{num(pass.output)}</b>, the answer is <b>{example.y > 0 ? "+1" : "−1"}</b>
                  </>
                ) : player.t < BACK ? (
                  <>
                    <b>Back</b>: each weight gets its share of the blame
                  </>
                ) : (
                  <>
                    <b>Training</b> on all 16 examples: step {step} of {STEPS}, loss <b>{lossText(losses[Math.min(step, losses.length - 1)]!)}</b>
                  </>
                )}
              </PlayerBar>
              <NetworkFigure net={net} pass={pass} back={back} target={example.y} t={player.t} pick={pick} onPick={setPicked} />
              <div className="viz-pair">
                <GradientChart sizes={sizes} t={player.t} depth={live.depth} />
                <TrainChart losses={losses} step={step} />
              </div>
              <dl className="viz-stats">
                <div>
                  <dt>Loss, this example</dt>
                  <dd>
                    {num(pass.loss)}
                    <small>{num(stepped)} after one step on it</small>
                  </dd>
                </div>
                <div data-status={first < 0.001 || first > 100 ? "bad" : undefined}>
                  <dt>Gradient, layer 1</dt>
                  <dd>
                    {num(first)}
                    <small>typical size for one weight</small>
                  </dd>
                </div>
                <div data-status={out > 100 ? "bad" : undefined}>
                  <dt>Gradient, output</dt>
                  <dd>
                    {num(out)}
                    <small>{first > 0 ? `${num(out / first)} times layer 1` : "nothing reaches layer 1"}</small>
                  </dd>
                </div>
                <div data-status={last > 0.4 ? "bad" : undefined}>
                  <dt>Loss after training</dt>
                  <dd>
                    {lossText(last)}
                    <small>always answering 0 scores 0.500</small>
                  </dd>
                </div>
              </dl>
            </section>

            {learning ? <Lesson label="Lesson: backpropagation" steps={steps} onClose={() => go("backpropagation")} /> : null}
          </div>
          <div className="below">
            <WeightPanel net={net} pass={pass} back={back} pick={pick} at={at} onPick={setPicked} />
            <section className="panel" aria-labelledby="bp-goals">
              <h2 id="bp-goals">
                Train a deep network: {goals.filter((g) => g.ok).length} of {goals.length} goals met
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
              <p className="viz-axis-text">Then set the starting weights to 0.6 and pass again: what do you have to add?</p>
              <h2 className="bp-cost">
                Why nobody nudges <span className="tag">calculated</span>
              </h2>
              <dl className="viz-facts">
                <dt>nudging</dt>
                <dd>
                  2 runs for each of {total} weights = <b>{(2 * total).toLocaleString("en-US")} runs</b>
                </dd>
                <dt>going back</dt>
                <dd>
                  <b>1 run forward and 1 back</b>, for all of them
                </dd>
                <dt>at scale</dt>
                <dd>With 8 billion weights, nudging takes 16 billion runs for one training step. Going back still takes one, at two to three times the cost of the forward run</dd>
              </dl>
            </section>
          </div>
        </>
      )}
    </VisualizerPage>
  );
}

/** Trains the design from five other starts, one at a time so the page stays quick. null means still training. */
function useExam(design: NetDesign): readonly (number | null)[] {
  const [result, setResult] = React.useState<{ of: NetDesign; losses: readonly number[] }>({ of: design, losses: [] });
  const done = result.of === design ? result.losses : [];
  React.useEffect(() => {
    if (done.length === STARTS.length) return;
    const timer = window.setTimeout(() => setResult({ of: design, losses: [...done, trainNetwork(createNetwork(design, STARTS[done.length]!), RATE, STEPS).losses.at(-1)!] }), 120);
    return () => window.clearTimeout(timer);
  }, [design, done.length]);
  return STARTS.map((_, i) => done[i] ?? null);
}

/* ── The activation and its slope ────────────────────────────────────── */

function Curve({ activation }: { activation: Activation }) {
  const x = (z: number) => 110 + z * 26;
  const y = (v: number) => 46 - v * 26;
  const zs = Array.from({ length: 81 }, (_, i) => (i - 40) / 10);
  const line = (f: (z: number) => number) => zs.map((z, i) => `${i ? "L" : "M"}${x(z).toFixed(1)} ${y(Math.min(1.7, f(z))).toFixed(1)}`).join(" ");
  return (
    <div className="bp-curve">
      <svg viewBox="0 0 220 78" role="img" aria-label={`${ACTIVATIONS[activation]} and its slope. The slope is at most ${activation === "sigmoid" ? "one quarter" : "1"}.`}>
        <path className="chart-grid" d={`M4 ${y(0)} H216 M110 2 V76`} />
        <path className="chart-line" data-series="1" d={line((z) => activate(activation, z))} />
        <path className="chart-line" d={line((z) => slope(activation, z))} />
      </svg>
      <ul className="viz-legend">
        <li data-key="weights">output</li>
        <li data-key="kv">its slope, at most {activation === "sigmoid" ? "¼" : "1"}</li>
      </ul>
    </div>
  );
}

/* ── The network, with values going forward and blame coming back ────── */

const W = 760;
const H = 292;
const R = 15;

function NetworkFigure({ net, pass, back, target, t, pick, onPick }: { net: Network; pass: Forward; back: Backward; target: number; t: number; pick: Pick; onPick: (pick: Pick) => void }) {
  const tip = useTooltip();
  const { depth } = net.design;
  const columns = depth + 2;
  const x = (column: number) => 34 + (column / (columns - 1)) * 610;
  const y = (count: number, i: number) => 164 + (i - (count - 1) / 2) * (count === NET.inputs ? 84 : 62);
  // How many layers the values, and then the blame, have passed.
  const there = part(t, 0, FORWARD) * (depth + 1);
  const home = part(t, LOSS, BACK) * (depth + 1);
  const wires = net.weights.flatMap((layer, l) => layer.flatMap((row, unit) => row.map((weight, input) => ({ layer: l, unit, input, weight, sent: weight * pass.values[l]![input]!, gradient: back.weights[l]![unit]![input]! }))));
  const most = Math.max(...wires.map((w) => Math.abs(w.sent)), 1e-300);
  const worst = Math.max(...wires.map((w) => Math.abs(w.gradient)), 1e-300);
  const thick = (part: number) => 5 * Math.sqrt(part);
  const describe = (w: (typeof wires)[number]) => `${layerName(w.layer, depth)}: weight ${num(w.weight)}, gradient ${num(w.gradient)}`;
  const blameReached = (column: number) => home >= depth + 1 - column;
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">
        The network before training <span className="tag">calculated</span>
      </h2>
      <ul className="viz-legend">
        <li data-key="weights">value sent forward</li>
        <li data-key="kv">gradient: blame that came back</li>
      </ul>
      <svg viewBox={`0 0 ${W} ${H}`} role="group" aria-label={`A network with ${depth} hidden layers of ${NET.width} units. It answers ${num(pass.output)} and the right answer is ${target}. Largest gradient ${num(worst)}.`}>
        {Array.from({ length: depth }, (_, l) => l).filter((l) => hasSkip(net.design, l)).map((l) => (
          <g key={l}>
            <path className="bp-skip" d={`M${x(l)} 50 C${x(l) + 12} 18 ${x(l + 1) - 12} 18 ${x(l + 1)} 50`} />
            {home >= depth - l && t > LOSS ? <path className="bp-skip" data-back="" d={`M${x(l)} 50 C${x(l) + 12} 18 ${x(l + 1) - 12} 18 ${x(l + 1)} 50`} /> : null}
          </g>
        ))}
        {wires.map((w) => {
          const from = [x(w.layer), y(pass.values[w.layer]!.length, w.input)] as const;
          const to = [x(w.layer + 1), y(pass.values[w.layer + 1]!.length, w.unit)] as const;
          const between = (f: number) => `${from[0] + (to[0] - from[0]) * f} ${from[1] + (to[1] - from[1]) * f}`;
          const f = Math.min(1, Math.max(0, there - w.layer));
          const b = Math.min(1, Math.max(0, home - (depth - w.layer)));
          const line = `M${between(0)} L${between(1)}`;
          return (
            <g key={`${w.layer}.${w.unit}.${w.input}`} className="bp-wire" data-on={same(pick, { layer: w.layer, unit: w.unit, input: w.input }) ? "" : undefined} onClick={() => onPick({ layer: w.layer, unit: w.unit, input: w.input })} onPointerMove={tip.show(describe(w))} onPointerLeave={tip.hide}>
              <path className="bp-line" d={line} />
              {f > 0 && b < 1 ? <path className="bp-value" d={`M${between(0)} L${between(Math.min(f, 1 - b))}`} strokeWidth={thick(Math.abs(w.sent) / most)} /> : null}
              {b > 0 ? <path className="bp-blame" d={`M${between(1)} L${between(1 - b)}`} strokeWidth={thick(Math.abs(w.gradient) / worst)} /> : null}
              <path className="bp-hit" d={line} />
            </g>
          );
        })}
        {pass.values.map((values, column) =>
          values.map((value, i) => {
            const known = there >= column;
            const error = column ? back.errors[column - 1]![i]! : 0;
            const off = net.design.activation === "relu" && column > 0 && column <= depth && pass.sums[column - 1]![i]! <= 0;
            return (
              <g
                key={`${column}.${i}`}
                className="bp-node"
                data-off={known && off ? "" : undefined}
                data-blamed={column > 0 && blameReached(column) && t > LOSS ? "" : undefined}
                onPointerMove={tip.show(column ? `${layerName(column - 1, depth)}: value ${num(value)}, error ${num(error)}${off ? " (switched off)" : ""}` : `input ${num(value)}`)}
                onPointerLeave={tip.hide}
              >
                <circle cx={x(column)} cy={y(values.length, i)} r={R} />
                {known ? (
                  <text x={x(column)} y={y(values.length, i) + 3.5} textAnchor="middle">
                    {Math.abs(value) >= 100 ? "big" : Math.abs(value) >= 10 ? value.toFixed(0).replace("-", "−") : value.toFixed(Math.abs(value) < 0.05 && value !== 0 ? 0 : 1).replace(/^-/, "−").replace("−0", value > -0.05 ? "0" : "−0")}
                  </text>
                ) : null}
              </g>
            );
          }),
        )}
        {Array.from({ length: columns }, (_, column) => (
          <text key={column} className="chart-tick" x={x(column)} y={H - 6} textAnchor="middle">
            {column === 0 ? "in" : column === columns - 1 ? "out" : column}
          </text>
        ))}
        {t >= FORWARD ? (
          <g>
            <text className="ah-note" x={676} y={150}>
              says {num(pass.output)}
            </text>
            <text className="ah-note" x={676} y={169}>
              wants {target > 0 ? "+1" : "−1"}
            </text>
            <text className="ah-value" x={676} y={194}>
              loss {num(pass.loss)}
            </text>
          </g>
        ) : null}
      </svg>
      <p className="viz-axis-text" data-steady="">
        Line thickness is compared with the largest one in the picture. {net.design.activation === "relu" ? net.design.skip ? "A dashed circle is a unit that is switched off: only its skip carries anything. " : "A dashed circle is a unit that is switched off: no value leaves it and no blame passes. " : ""}Click a line to follow one weight.
      </p>
      {tip.node}
    </div>
  );
}

/* ── How much blame reaches each layer ───────────────────────────────── */

function GradientChart({ sizes, t, depth }: { sizes: readonly number[]; t: number; depth: number }) {
  const tip = useTooltip();
  const [w, h] = [370, 224];
  const M = { left: 48, right: 14, top: 12, bottom: 38 };
  const [LOW, HIGH] = [-8, 6];
  const x = (l: number) => M.left + 16 + (l / depth) * (w - M.left - M.right - 32);
  const y = (v: number) => h - M.bottom - ((Math.min(HIGH, Math.max(LOW, Math.log10(Math.max(v, 1e-300)))) - LOW) / (HIGH - LOW)) * (h - M.top - M.bottom);
  const home = t >= BACK ? depth + 1 : part(t, LOSS, BACK) * (depth + 1);
  const shown = sizes.flatMap((v, l) => (home >= depth + 1 - l && t > LOSS ? [{ v, l }] : []));
  const power = (e: number) => (e === 0 ? "1" : `10${e < 0 ? "⁻" : ""}${"⁰¹²³⁴⁵⁶⁷⁸⁹"[Math.abs(e)]}`);
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">Gradient in each layer</h2>
      <svg viewBox={`0 0 ${w} ${h}`} role="img" aria-label={`Typical gradient per layer: ${sizes.map((v, l) => `${layerName(l, depth)} ${num(v)}`).join(", ")}`}>
        {[-8, -6, -4, -2, 0, 2, 4, 6].map((e) => (
          <g key={e}>
            <path className="chart-grid" d={`M${M.left} ${y(10 ** e)} H${w - M.right}`} />
            <text className="chart-tick" x={M.left - 8} y={y(10 ** e) + 4} textAnchor="end">
              {power(e)}
            </text>
          </g>
        ))}
        <path className="chart-line" d={shown.map(({ v, l }, i) => `${i ? "L" : "M"}${x(l)} ${y(v)}`).join(" ")} />
        {sizes.map((v, l) => (
          <g key={l} onPointerMove={tip.show(`${layerName(l, depth)}: ${num(v)}`)} onPointerLeave={tip.hide}>
            {shown.some((s) => s.l === l) ? <circle className="chart-dot" cx={x(l)} cy={y(v)} r={5} /> : null}
            <rect className="chart-hit" x={x(l) - 12} y={M.top} width={24} height={h - M.top - M.bottom} />
            <text className="chart-tick" x={x(l)} y={h - M.bottom + 17} textAnchor="middle">
              {l === depth ? "out" : l + 1}
            </text>
          </g>
        ))}
      </svg>
      <p className="viz-axis-text">Typical size over all 16 examples. Each gridline is 100 times the one below.</p>
      {tip.node}
    </div>
  );
}

/* ── Does it learn? ──────────────────────────────────────────────────── */

function TrainChart({ losses, step }: { losses: readonly number[]; step: number }) {
  const tip = useTooltip();
  const [w, h] = [370, 224];
  const M = { left: 40, right: 14, top: 12, bottom: 38 };
  const x = (s: number) => M.left + (s / STEPS) * (w - M.left - M.right);
  const y = (v: number) => h - M.bottom - Math.min(1, v) * (h - M.top - M.bottom);
  const seen = losses.slice(0, step + 1);
  const failed = !Number.isFinite(losses.at(-1)!);
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">Loss while it trains</h2>
      <svg viewBox={`0 0 ${w} ${h}`} role="img" aria-label={`Loss over ${STEPS} training steps, from ${lossText(losses[0]!)} to ${lossText(losses.at(-1)!)}`}>
        {[0, 0.25, 0.5, 0.75, 1].map((v) => (
          <g key={v}>
            <path className="chart-grid" d={`M${M.left} ${y(v)} H${w - M.right}`} />
            <text className="chart-tick" x={M.left - 8} y={y(v) + 4} textAnchor="end">
              {v === 1 ? "1+" : v}
            </text>
          </g>
        ))}
        {[0, 100, 200, 300, 400].map((s) => (
          <text key={s} className="chart-tick" x={x(s)} y={h - M.bottom + 17} textAnchor="middle">
            {s}
          </text>
        ))}
        <path className="chart-ref" d={`M${M.left} ${y(0.5)} H${w - M.right}`} />
        <text className="chart-ref-text" x={w - M.right} y={y(0.5) - 6} textAnchor="end">
          learned nothing
        </text>
        <path className="chart-line" data-series="1" d={seen.map((v, s) => `${s ? "L" : "M"}${x(s).toFixed(1)} ${y(v).toFixed(1)}`).join(" ")} />
        {failed && step >= losses.length - 1 ? (
          <text className="turn-fail" x={x(losses.length - 1) + 12} y={y(1) + 18}>
            blew up at step {losses.length - 1}
          </text>
        ) : null}
        <rect
          className="chart-hit"
          x={M.left}
          y={M.top}
          width={w - M.left - M.right}
          height={h - M.top - M.bottom}
          onPointerMove={(e) => {
            const box = e.currentTarget.getBoundingClientRect();
            const s = Math.min(losses.length - 1, step, Math.max(0, Math.round(((e.clientX - box.left) / box.width) * STEPS)));
            tip.show(`step ${s}: loss ${lossText(losses[s]!)}`)(e);
          }}
          onPointerLeave={tip.hide}
        />
      </svg>
      <p className="viz-axis-text">Every step moves each weight by −{RATE} × its gradient, averaged over the 16 examples.</p>
      {tip.node}
    </div>
  );
}

/* ── One weight, worked out twice ────────────────────────────────────── */

function WeightPanel({ net, pass, back, pick, at, onPick }: { net: Network; pass: Forward; back: Backward; pick: Pick; at: number; onPick: (pick: Pick) => void }) {
  const { depth, activation } = net.design;
  const { layer, unit, input } = pick;
  const value = pass.values[layer]![input]!;
  const error = back.errors[layer]![unit]!;
  const gradient = back.weights[layer]![unit]![input]!;
  const weight = net.weights[layer]![unit]![input]!;
  const checked = nudge(net, NET_EXAMPLES[at]!, layer, unit, input);
  const off = layer < depth && slope(activation, pass.sums[layer]![unit]!) === 0;
  const all = net.weights.flatMap((rows, l) => rows.flatMap((row, u) => row.map((_, i) => ({ layer: l, unit: u, input: i }))));
  const here = all.findIndex((p) => same(p, pick));
  const move = (by: number) => onPick(all[(here + by + all.length) % all.length]!);
  return (
    <section className="panel" aria-labelledby="bp-weight">
      <div className="wire-nav bp-nav">
        <h2 id="bp-weight">
          One weight in {layer === depth ? "the output" : `layer ${layer + 1}`} <span className="tag">calculated</span>
        </h2>
        <button type="button" className="try" onClick={() => move(-1)} aria-label="Previous weight">
          ←
        </button>
        <button type="button" className="try" onClick={() => move(1)} aria-label="Next weight">
          →
        </button>
      </div>
      <dl className="viz-facts">
        <dt>value in</dt>
        <dd>
          <b>{num(value)}</b> came in from {layer === 0 ? `input ${input + 1}` : `unit ${input + 1} of layer ${layer}`}
        </dd>
        <dt>error back</dt>
        <dd>
          <b>{num(error)}</b>{" "}
          {layer === depth ? (
            <>= what it said − the answer = {num(pass.output)} − ({num(NET_EXAMPLES[at]!.y)})</>
          ) : (
            <>
              = blame from the right {num(back.blame[layer]![unit]!)} × slope {num(slope(activation, pass.sums[layer]![unit]!))}
              {off ? ". The unit is off, so its slope is 0 and nothing passes" : ""}
            </>
          )}
        </dd>
        <dt>gradient</dt>
        <dd>
          {num(value)} × {num(error)} = <b>{num(gradient)}</b>
        </dd>
        <dt>checked</dt>
        <dd>
          Nudging the weight up and down by 0.0001 changes the loss at a rate of <b>{num(Math.abs(checked) < 1e-11 ? 0 : checked)}</b>
        </dd>
        <dt>means</dt>
        <dd>{gradient === 0 ? "Changing this weight would not change this answer" : `Raising this weight ${gradient > 0 ? "raises" : "lowers"} the loss, so it goes ${gradient > 0 ? "down" : "up"}`}</dd>
        <dt>one step</dt>
        <dd>
          {num(weight)} − {RATE} × {num(gradient)} = <b>{num(weight - RATE * gradient)}</b>
        </dd>
      </dl>
    </section>
  );
}
