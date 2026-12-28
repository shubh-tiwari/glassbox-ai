import * as React from "react";
import { answerMap, askNet, averageBits, calibrationPoints, changedShare, GiB, LAPTOP, layerBits, MAP_QUESTIONS, MODEL_PRESETS, QUANT_NET, REAL_SHARING, rightShare, sharedBy, spiralPoints, stepTime, storeNet, trainQuantNet, transformerParams, valueGrids, type LevelGrid, type QuantDesign, type QuantNet, type ScaleSharing, type StepTime, type StoredNet } from "@glassbox/inference-core";
import { Segmented, Slider } from "../components/controls";
import { Lesson, type LessonStep } from "../components/Lesson";
import { useTooltip } from "../components/Tooltip";
import { PlayerBar, useEased, usePlayer } from "../components/motion";
import { VisualizerPage } from "../components/VisualizerPage";
import { EXERCISES } from "../practice-files";
import { QUANTIZATION_STAGE } from "../study/quantization";
import { go } from "../study/route";
import "./viz.css";
import "./quantization.css";

const BITS = [2, 3, 4, 5, 6, 8, 16];
const OPEN: QuantDesign = { bits: 4, sharing: "matrix", rounding: "nearest", keep: null, valueBits: 16, shifted: false, calibration: "typical" };
const MODEL = MODEL_PRESETS["llama3-8b"];
const PARAMS = transformerParams(MODEL).total;
const BATCHES = [1, 2, 4, 8, 16, 32, 64];
/** The clock: weights are stored first, then the real model writes for one second. */
const STORE = 0.64;
const ANSWERS = ["blue", "orange", "grey"];
const COLOR = ["var(--data-1)", "var(--data-2)", "var(--anatomy-mid)"];

const POINTS = spiralPoints(300, 1);
const NEW_POINTS = spiralPoints(600, 2);
/** The small network, trained when the page first needs it, with its answers and the values inside it. */
let trained: { readonly net: QuantNet; readonly answers: readonly number[]; readonly values: readonly (readonly number[])[]; readonly right: number } | null = null;
function original() {
  if (!trained) {
    const net = trainQuantNet(POINTS, 5);
    const inside = MAP_QUESTIONS.map((x) => askNet(net, x));
    trained = { net, answers: answerMap(net), values: [0, 1].map((l) => inside.flatMap((out) => out[l]!)), right: rightShare({ net, grids: [] }, NEW_POINTS) };
  }
  return trained;
}
/** Share of the map's answers that change. Remembered, because the chart asks for many designs. */
const known = new Map<string, number>();
function damage(design: QuantDesign, only?: number): number {
  const key = JSON.stringify([design, only]);
  if (!known.has(key)) {
    const { net, answers } = original();
    const stored = storeNet(net, only === undefined ? design : { ...design, valueBits: 16 }, POINTS, only);
    known.set(key, changedShare(answerMap(stored.net, stored.grids), answers));
  }
  return known.get(key)!;
}

const pct = (x: number) => `${(x * 100).toFixed(1)}%`;
const bitText = (x: number) => x.toFixed(2).replace(/\.?0+$/, "");
const signed = (x: number) => `${x < 0 ? "−" : ""}${Math.abs(x).toFixed(3)}`;
const ms = (s: number) => `${(s * 1000).toFixed(s < 0.01 ? 1 : 0)} ms`;
const same = (a: object, b: object) => JSON.stringify(a) === JSON.stringify(b);

export function QuantizationPage({ tab }: { tab: string | null }) {
  const player = usePlayer(14);
  const [design, setDesign] = React.useState<QuantDesign>(OPEN);
  const [batch, setBatch] = React.useState(1);
  const change = (patch: Partial<QuantDesign>) => (player.finish(), setDesign((d) => ({ ...d, ...patch })));
  const live = React.useDeferredValue(design);
  const { net, right } = original();
  const stored = React.useMemo(() => storeNet(net, live, POINTS), [net, live]);
  const changed = damage(live);
  const stillRight = React.useMemo(() => rightShare(stored, NEW_POINTS), [stored]);

  const storing = Math.min(1, player.t / STORE) * net.length;
  const layer = Math.min(net.length - 1, Math.floor(storing));
  const settled = Math.floor(Math.min(1, storing - layer) * net[layer]!.inputs + 1e-9);
  const frame = net.slice(0, layer).reduce((s, l) => s + l.inputs, 0) + settled;
  const racing = Math.max(0, (player.t - STORE) / (1 - STORE));

  const bits = averageBits(net, design);
  const plain = stepTime(MODEL, 16, batch);
  const yours = stepTime(MODEL, bits, batch);
  const alone = stepTime(MODEL, bits, 1);
  const seen = React.useMemo(() => calibrationPoints(POINTS, "middle").length, []);

  const preset = (label: string, d: Partial<QuantDesign>, many = 1) => {
    const goal = { ...OPEN, ...d };
    return { label, run: () => (setDesign(goal), setBatch(many), player.show(0, 1)), on: same(design, goal) && batch === many };
  };
  const keep = React.useCallback((l: number) => (player.finish(), setDesign((d) => ({ ...d, keep: d.keep === l ? null : l }))), [player.finish]);

  const goals = [
    { text: "the 8B model writes at least 28 tokens per second, alone", now: alone.speed.toFixed(1), ok: alone.speed >= 28 },
    { text: "at most 2% of the answers on the map change", now: pct(changed), ok: changed <= 0.02 },
    { text: "values in 8 bits or less, for chips that multiply whole numbers", now: `${live.valueBits} bits`, ok: live.valueBits <= 8 },
  ];

  const steps: LessonStep[] = [
    {
      title: "Every token reads every weight",
      body: (
        <>
          <p>To write one token, the chip fetches all weights from memory. For a single user that takes far longer than the arithmetic, so speed is roughly memory bandwidth divided by the size of the weights.</p>
          <p>
            <b>Quantization</b> stores weights in fewer bits. The model gets smaller, and faster by the same factor.
          </p>
        </>
      ),
      tries: [preset("16-bit", { bits: 16 }), preset("8-bit", { bits: 8 }), preset("4-bit", {})],
      watch: "Below the map, the 8B model goes from 6.2 to 12.5 to 24.9 tokens per second. The blue bars, reading, get shorter; the orange ones, calculating, do not.",
    },
    {
      title: "Fine for a long time, then it breaks",
      body: (
        <>
          <p>The map shows a small network at work. Every spot is a question, its colour is the answer. The thin lines are the borders before rounding, so colour that crosses a line is a changed answer.</p>
          <p>Each bit you remove doubles the distance between levels. The network has slack and hides that, until it runs out.</p>
        </>
      ),
      tries: [preset("8-bit", { bits: 8 }), preset("4-bit", {}), preset("3-bit", { bits: 3 }), preset("2-bit", { bits: 2 })],
      watch: "0.3% of the answers change at 8 bits, 2.7% at 4 and 8.4% at 3. At 2 bits it is 78.4%: only three levels are left, and most weights become 0.",
    },
    {
      title: "Spend the bits where they count",
      body: (
        <>
          <p>
            One scale per unit instead of one per matrix fits the levels to each row. <b>Rounding for the answers</b>, as GPTQ does, goes further: after each rounded input, the weights that are still free move to make up for the error.
          </p>
          <p>Layers differ too. Layer 1 has only 48 weights and everything passes through them, so keeping it in 8 bits costs little.</p>
        </>
      ),
      tries: [
        preset("Nearest", { bits: 3, sharing: "unit" }),
        preset("For the answers", { bits: 3, sharing: "unit", rounding: "answers" }),
        preset("+ layer 1 in 8 bits", { bits: 3, sharing: "unit", rounding: "answers", keep: 0 }),
      ],
      watch: "All three use 3 bits. Changed answers fall from 6.6% to 3.1% to 1.8%, and the average rises only to 3.35 bits per weight.",
    },
    {
      title: "Values need examples first",
      body: (
        <>
          <p>
            The values between the layers can be rounded too, but they are new for every question. So their range is measured beforehand on some examples: <b>calibration</b>. Anything larger later on is clipped.
          </p>
          <p>These values are never negative. Levels on both sides of 0 waste half of themselves. A shift, the zero point, puts them all to use.</p>
        </>
      ),
      tries: [
        preset("8-bit", { bits: 16, valueBits: 8 }),
        preset("Bad examples", { bits: 16, valueBits: 8, calibration: "middle" }),
        preset("4-bit", { bits: 16, valueBits: 4 }),
        preset("4-bit, shifted", { bits: 16, valueBits: 4, shifted: true }),
      ],
      watch: `With good examples 0.3% change. With ${seen} examples from the middle of the map it is 3.2%, although the levels are finer. At 4 bits the shift brings 6.1% down to 2.5%.`,
    },
    {
      title: "Where fewer bits stop helping",
      body: (
        <>
          <p>With many answers at once, the weights are still read only once per step, but the arithmetic is done for every answer. At some point the chip is busy calculating, and smaller weights no longer make it faster.</p>
          <p>They still save memory. The first pass over a long prompt behaves the same way: it handles many tokens at once.</p>
        </>
      ),
      tries: [preset("16-bit, alone", { bits: 16 }), preset("4-bit, alone", {}), preset("16-bit, 64 at once", { bits: 16 }, 64), preset("4-bit, 64 at once", {}, 64)],
      watch: "Alone, 4 bits make it 4 times as fast. With 64 answers at once, both reach 249 tokens per second: the orange bars are now the longer ones.",
    },
  ];

  const { bytesPerSecond, flops } = LAPTOP;
  const extra = 16 / REAL_SHARING[design.sharing];
  return (
    <VisualizerPage
      route="quantization"
      tab={tab}
      name="Quantization"
      title="Fewer bits, faster answers, until it breaks."
      lede="Round the weights of a trained network and ask it the same questions again. Watch which answers change, and how much faster a real model would write."
      code={{
        title: "Post-training quantization, in NumPy",
        body: (
          <>
            <code>level_grid</code> and <code>to_codes</code> turn numbers into small whole numbers, <code>quantize_rows</code> stores a matrix, <code>round_for_answers</code> is the core of GPTQ, <code>calibrate</code> finds the range of
            the values, and <code>tokens_per_second</code> says what it buys. This is the reference answer to the exercise in the Practice tab, so try that first if you want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.quantization}
      questions={QUANTIZATION_STAGE.questions}
      compute={QUANTIZATION_STAGE.compute}
    >
      {(learning) => (
        <>
          <div className="lab" data-learning={learning ? "" : undefined}>
            <aside className="panel controls" aria-label="How to store the model">
              <Slider label="Bits per weight" value={BITS.indexOf(design.bits)} min={0} max={BITS.length - 1} display={design.bits === 16 ? "16, not rounded" : String(design.bits)} onChange={(i) => change({ bits: BITS[i]! })} />
              <Segmented
                label="One scale for each"
                value={design.sharing}
                options={(["matrix", "unit", "group"] as const).map((value) => ({ value, label: value === "group" ? `${QUANT_NET.group} weights` : value, disabled: design.bits === 16, title: value === "unit" ? "One row of the matrix" : undefined }))}
                onChange={(sharing: ScaleSharing) => change({ sharing })}
              />
              <Segmented
                label="Round"
                value={design.rounding}
                options={[
                  { value: "nearest" as const, label: "to nearest", disabled: design.bits === 16 },
                  { value: "answers" as const, label: "for answers", disabled: design.bits === 16, title: "Make up for each error with the weights that are still free" },
                ]}
                onChange={(rounding) => change({ rounding })}
              />
              <Segmented label="Keep in 8 bits" value={design.keep ?? -1} options={[-1, 0, 1, 2].map((value) => ({ value, label: value < 0 ? "none" : `L${value + 1}`, disabled: design.bits >= 8, title: value < 0 ? undefined : `Layer ${value + 1}` }))} onChange={(v) => change({ keep: v < 0 ? null : v })} />
              <Segmented label="Values between layers" value={design.valueBits} options={[16, 8, 4].map((value) => ({ value, label: `${value} bits` }))} onChange={(valueBits) => change({ valueBits })} />
              <Segmented
                label="Calibrate with"
                value={design.calibration}
                options={[
                  { value: "typical" as const, label: `${POINTS.length} typical`, disabled: design.valueBits === 16 },
                  { value: "middle" as const, label: `${seen} central`, disabled: design.valueBits === 16, title: "Examples from the middle of the map only" },
                ]}
                onChange={(calibration) => change({ calibration })}
              />
              <div className="tries">
                <button type="button" className="try" aria-pressed={design.shifted} disabled={design.valueBits === 16} onClick={() => change({ shifted: !design.shifted })}>
                  Shift levels to start at 0
                </button>
              </div>
              <Slider label="Answers at once" value={BATCHES.indexOf(batch)} min={0} max={BATCHES.length - 1} display={String(batch)} hint="On the real model, below the map." onChange={(i) => (player.finish(), setBatch(BATCHES[i]!))} />
              <div className="tries">
                <button type="button" className="try" onClick={() => (setDesign(OPEN), setBatch(1), player.show(0, 1))}>
                  Reset
                </button>
              </div>
            </aside>

            <section className="viz-main" aria-label="Storing the network and using it">
              <PlayerBar player={player} label="Store the network, then write with the real model">
                {player.t < STORE ? (
                  live.bits === 16 ? (
                    <>
                      <b>Storing</b> layer {layer + 1}: its weights keep all 16 bits
                    </>
                  ) : (
                    <>
                      <b>Storing</b> layer {layer + 1} in {layerBits(live, layer)} bits: {settled} of {net[layer]!.inputs} inputs done
                    </>
                  )
                ) : (
                  <>
                    <b>Writing</b> with the 8B model: {racing.toFixed(2)} s, <b>{Math.floor(racing / yours.step + 1e-9) * batch}</b> tokens
                  </>
                )}
              </PlayerBar>
              <NetFigure stored={stored} design={live} frame={frame} layer={layer} settled={settled} moving={player.t < STORE} onKeep={keep} />
              <dl className="viz-stats">
                <div data-status={changed > 0.05 ? "bad" : undefined}>
                  <dt>Answers changed</dt>
                  <dd>
                    {pct(changed)}
                    <small>of {MAP_QUESTIONS.length.toLocaleString("en-US")} on the map</small>
                  </dd>
                </div>
                <div data-status={stillRight < 0.95 ? "bad" : undefined}>
                  <dt>Right on new points</dt>
                  <dd>
                    {pct(stillRight)}
                    <small>{pct(right)} before</small>
                  </dd>
                </div>
                <div>
                  <dt>Bits per weight</dt>
                  <dd>
                    {bitText(bits)}
                    <small>{design.bits === 16 ? "not rounded" : design.sharing === "group" ? `${extra} of it for scales` : design.keep !== null && design.bits < 8 ? "on average" : "scales cost almost nothing"}</small>
                  </dd>
                </div>
                <div>
                  <dt>8B model, {batch === 1 ? "alone" : `${batch} at once`}</dt>
                  <dd>
                    {yours.speed.toFixed(yours.speed < 100 ? 1 : 0)} tokens/s
                    <small>{plain.speed.toFixed(plain.speed < 100 ? 1 : 0)} with 16 bits</small>
                  </dd>
                </div>
              </dl>
              <SpeedFigure plain={plain} yours={yours} batch={batch} bits={bits} clock={player.t < STORE ? 0 : racing} />
              <CliffChart design={live} onBits={(b) => change({ bits: b })} />
              <ValuesFigure net={net} design={live} />
            </section>

            {learning ? <Lesson label="Lesson: Quantization" steps={steps} onClose={() => go("quantization")} /> : null}
          </div>
          <div className="below">
            <section className="panel" aria-labelledby="qz-goals">
              <h2 id="qz-goals">
                Fast on a laptop: {goals.filter((g) => g.ok).length} of {goals.length} goals met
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
              <p className="viz-axis-text">Only one way of storing the weights passes. The speed is for the 8B model with the same average bits, and the answers are those of the small network.</p>
            </section>
            <section className="panel" aria-labelledby="qz-paper">
              <h2 id="qz-paper">
                Size it on paper <span className="tag">calculated</span>
              </h2>
              <dl className="viz-facts">
                <dt>weights</dt>
                <dd>
                  {(PARAMS / 1e9).toFixed(2)} billion × {bitText(bits)} bits ÷ 8 = <b>{((PARAMS * bits) / 8 / 1e9).toFixed(1)} GB</b> ({((PARAMS * bits) / 8 / GiB).toFixed(1)} GiB)
                </dd>
                <dt>scales</dt>
                <dd>{design.bits === 16 ? "None" : design.sharing === "group" ? `Groups of ${REAL_SHARING.group} on the real model: 16 ÷ ${REAL_SHARING.group} = ${extra} bits per weight` : design.sharing === "unit" ? `One per row of 4,096 on the real model: 16 ÷ 4,096 = ${extra.toFixed(3)} bits per weight` : "One per matrix, too little to count"}</dd>
                <dt>reading</dt>
                <dd>
                  {((PARAMS * bits) / 8 / 1e9).toFixed(1)} GB ÷ {bytesPerSecond / 1e9} GB/s = <b>{ms(yours.read)}</b> per step
                </dd>
                <dt>calculating</dt>
                <dd>
                  {batch} × 2 × {(PARAMS / 1e9).toFixed(2)} billion ÷ {flops / 1e12} trillion per second = <b>{ms(yours.compute)}</b> per step
                </dd>
                <dt>break-even</dt>
                <dd>
                  Reading and calculating take equally long at about <b>{Math.max(1, Math.round(alone.read / alone.compute))} answers</b> at once. Beyond that, fewer bits bring no speed
                </dd>
                <dt>assumed</dt>
                <dd>A laptop with {bytesPerSecond / 1e9} GB/s of memory bandwidth and {flops / 1e12} trillion operations per second, both fully used. Real speeds are lower, and the KV cache has to be read too</dd>
                <dt>simplified</dt>
                <dd>The small network has {net.reduce((s, l) => s + l.weights.length, 0)} weights, so it has little slack. Large models usually keep most of their quality at 4 bits</dd>
              </dl>
            </section>
          </div>
        </>
      )}
    </VisualizerPage>
  );
}

/* ── The network, and its answers ────────────────────────────────────── */

const SIDE = QUANT_NET.side;
const CELL = 8;
const TOP = 48;
const MAP = { x: 446, y: 22, cell: 6.5 };
/** Where each matrix is drawn. The last one lies on its side: its inputs run downwards. */
const PLACE = [
  { x: 24, columns: 2, turned: false },
  { x: 112, columns: 24, turned: false },
  { x: 372, columns: 3, turned: true },
] as const;

/** Rows of equal cells, joined into one path. */
function area(is: (i: number) => boolean): string {
  let d = "";
  for (let row = 0; row < SIDE; row++)
    for (let c = 0; c < SIDE; c++) {
      if (!is(row * SIDE + c)) continue;
      const from = c;
      while (c + 1 < SIDE && is(row * SIDE + c + 1)) c++;
      d += `M${(MAP.x + from * MAP.cell).toFixed(1)} ${(MAP.y + row * MAP.cell).toFixed(1)}h${((c + 1 - from) * MAP.cell).toFixed(1)}v${MAP.cell}H${(MAP.x + from * MAP.cell).toFixed(1)}z`;
    }
  return d;
}
function borders(answers: readonly number[]): string {
  let d = "";
  answers.forEach((a, i) => {
    const [c, row] = [i % SIDE, Math.floor(i / SIDE)];
    if (c + 1 < SIDE && answers[i + 1] !== a) d += `M${MAP.x + (c + 1) * MAP.cell} ${MAP.y + row * MAP.cell}v${MAP.cell}`;
    if (row + 1 < SIDE && answers[i + SIDE] !== a) d += `M${MAP.x + c * MAP.cell} ${MAP.y + (row + 1) * MAP.cell}h${MAP.cell}`;
  });
  return d;
}

const NetFigure = React.memo(function NetFigure({ stored, design, frame, layer, settled, moving, onKeep }: { stored: StoredNet; design: QuantDesign; frame: number; layer: number; settled: number; moving: boolean; onKeep: (layer: number) => void }) {
  const tip = useTooltip();
  const { net, answers } = original();
  const now = stored.frames[frame]!;
  const map = React.useMemo(() => answerMap(now.net, now.grids), [now]);
  const lines = React.useMemo(() => borders(answers), [answers]);
  const areas = React.useMemo(() => ANSWERS.flatMap((_, a) => [area((i) => map[i] === a && answers[i] === a), area((i) => map[i] === a && answers[i] !== a)]), [map, answers]);
  const alone = design.bits === 16 ? null : net.map((_, l) => damage(design, l));
  const off = changedShare(map, answers);
  const fixed = design.bits >= 8;
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">
        The same questions, asked again <span className="tag">trained in your browser</span>
      </h2>
      <ul className="viz-legend">
        <li className="qz-key">borders before rounding</li>
        <li data-key="plain">strong colour: the answer changed</li>
      </ul>
      <svg viewBox="0 0 760 340" role="group" aria-label={`A network of three layers stored in ${design.bits} bits. ${pct(off)} of the answers on the map differ from the original.`}>
        {net.map((l, k) => {
          const { x, columns, turned } = PLACE[k]!;
          const [w, h] = [columns * CELL, 24 * CELL];
          const weights = now.net[k]!.weights;
          const widest = l.weights.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
          const share = sharedBy(l, design.sharing);
          const at = (i: number) => {
            const [unit, input] = [Math.floor(i / l.inputs), i % l.inputs];
            return turned ? [unit, input] : [input, unit];
          };
          const sweep = moving && k === layer && settled > 0 && settled < l.inputs;
          return (
            <g
              key={k}
              className="qz-layer"
              role="button"
              tabIndex={0}
              aria-disabled={fixed || undefined}
              aria-pressed={!fixed && design.keep === k}
              aria-label={`Layer ${k + 1}, ${l.weights.length} weights in ${layerBits(design, k)} bits. ${fixed ? "" : design.keep === k ? "Press to store it like the others" : "Press to keep it in 8 bits"}`}
              onClick={() => !fixed && onKeep(k)}
              onKeyDown={(e) => {
                if (e.key !== "Enter" && e.key !== " ") return;
                e.preventDefault();
                if (!fixed) onKeep(k);
              }}
              onPointerMove={(e) => {
                const box = e.currentTarget.querySelector(".qz-frame")!.getBoundingClientRect();
                const c = Math.floor(((e.clientX - box.left) / box.width) * columns);
                const row = Math.floor(((e.clientY - box.top) / box.height) * 24);
                if (c < 0 || row < 0 || c >= columns || row >= 24) return tip.hide();
                const i = turned ? c * l.inputs + row : row * l.inputs + c;
                tip.show(`${signed(l.weights[i]!)} is stored as ${signed(stored.net[k]!.weights[i]!)}`)(e);
              }}
              onPointerLeave={tip.hide}
            >
              <text className="ah-name" x={x - 1} y={20}>
                Layer {k + 1}
              </text>
              <text className="chart-tick" x={x - 1} y={36}>
                {layerBits(design, k)} bits
              </text>
              <g>
                {weights.map((v, i) => {
                  const [c, r] = at(i) as [number, number];
                  return <rect key={i} className="qz-cell" x={x + c * CELL} y={TOP + r * CELL} width={CELL} height={CELL} style={{ fill: `color-mix(in srgb, var(--anatomy-strong) ${Math.round((Math.abs(v) / widest) ** 0.75 * 100)}%, var(--anatomy-face))` }} />;
                })}
              </g>
              {design.bits === 16
                ? null
                : Array.from({ length: l.weights.length / share }, (_, b) => {
                    const [c, r] = at(b * share) as [number, number];
                    const [across, down] = design.sharing === "matrix" ? [columns, 24] : turned ? [1, share] : [share, 1];
                    return <rect key={b} className="qz-share" x={x + c * CELL} y={TOP + r * CELL} width={across * CELL} height={down * CELL} />;
                  })}
              {sweep ? <path className="qz-sweep" d={turned ? `M${x - 5} ${TOP + settled * CELL} h${w + 10}` : `M${x + settled * CELL} ${TOP - 5} v${h + 10}`} /> : null}
              <rect className="qz-frame" x={x - 3} y={TOP - 3} width={w + 6} height={h + 6} />
              <text className="chart-tick" x={x - 1} y={TOP + h + 20}>
                {l.weights.length} weights
              </text>
              <text className="chart-here" x={x - 1} y={TOP + h + 42}>
                {alone ? pct(alone[k]!) : "0.0%"}
              </text>
            </g>
          );
        })}
        <text className="chart-tick" x={23} y={TOP + 24 * CELL + 62}>
          share of answers that change when only this layer is rounded
        </text>
        {[[PLACE[0].x + 22, PLACE[1].x - 8], [PLACE[1].x + 200, PLACE[2].x - 8], [PLACE[2].x + 32, MAP.x - 6]].map(([a, b]) => (
          <path key={a} className="ah-wire" d={`M${a} ${TOP + 96} H${b} m-6 -4 l6 4 l-6 4`} />
        ))}
        {areas.map((d, k) => (
          <path key={k} className="qz-answer" d={d} style={{ fill: k % 2 ? COLOR[k >> 1] : `color-mix(in srgb, ${COLOR[k >> 1]} 38%, var(--anatomy-card))` }} />
        ))}
        <path className="qz-border" d={lines} />
        <rect
          className="chart-hit"
          x={MAP.x}
          y={MAP.y}
          width={SIDE * MAP.cell}
          height={SIDE * MAP.cell}
          onPointerMove={(e) => {
            const box = e.currentTarget.getBoundingClientRect();
            const c = Math.min(SIDE - 1, Math.max(0, Math.floor(((e.clientX - box.left) / box.width) * SIDE)));
            const row = Math.min(SIDE - 1, Math.max(0, Math.floor(((e.clientY - box.top) / box.height) * SIDE)));
            const i = row * SIDE + c;
            const [a, b] = [answers[i]!, map[i]!];
            tip.show(`(${MAP_QUESTIONS[i]!.map((v) => v.toFixed(2).replace("-", "−")).join(", ")}): ${a === b ? `still ${ANSWERS[a]}` : `was ${ANSWERS[a]}, now ${ANSWERS[b]}`}`)(e);
          }}
          onPointerLeave={tip.hide}
        />
        <text className="chart-here" x={MAP.x} y={14}>
          {pct(off)} changed
        </text>
      </svg>
      <p className="viz-axis-text" data-steady="">
        Two numbers go in, one of three answers comes out. Stronger cells are larger weights, and thin frames show which ones share a scale.{fixed ? "" : " Click a layer to keep it in 8 bits."}
      </p>
      {tip.node}
    </div>
  );
});

/* ── Bits against damage ─────────────────────────────────────────────── */

const CliffChart = React.memo(function CliffChart({ design, onBits }: { design: QuantDesign; onBits: (bits: number) => void }) {
  const tip = useTooltip();
  const list = [8, 6, 5, 4, 3, 2];
  const mine = list.map((bits) => damage({ ...design, bits }));
  const simple = list.map((bits) => damage({ ...OPEN, bits }));
  const [W, H] = [760, 208];
  const M = { left: 46, right: 40, top: 20, bottom: 32 };
  const x = (i: number) => M.left + 24 + (i / (list.length - 1)) * (W - M.left - M.right - 24);
  const y = (v: number) => H - M.bottom - (Math.min(0.8, v) / 0.8) * (H - M.top - M.bottom);
  const shown = useEased(mine);
  const line = (values: readonly number[]) => values.map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)} ${y(v).toFixed(1)}`).join(" ");
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">Answers changed, by bits per weight</h2>
      <ul className="viz-legend">
        <li data-key="weights">your way of storing</li>
        <li className="qz-key" data-key="before">
          the simplest: one scale per matrix, to nearest
        </li>
      </ul>
      <svg viewBox={`0 0 ${W} ${H}`} role="group" aria-label="Share of answers that change, for 8 bits down to 2">
        {[0, 0.2, 0.4, 0.6, 0.8].map((v) => (
          <g key={v}>
            <path className="chart-grid" d={`M${M.left} ${y(v)} H${W - M.right}`} />
            <text className="chart-tick" x={M.left - 8} y={y(v) + 4} textAnchor="end">
              {v * 100}%
            </text>
          </g>
        ))}
        <path className="recall-line" d={line(simple)} fill="none" />
        <path className="chart-line" data-series="1" d={line(shown)} />
        {list.map((bits, i) => (
          <g
            key={bits}
            className="qz-point"
            role="button"
            tabIndex={0}
            aria-pressed={design.bits === bits}
            aria-label={`${bits} bits: ${pct(mine[i]!)} of the answers change`}
            onClick={() => onBits(bits)}
            onKeyDown={(e) => {
              if (e.key !== "Enter" && e.key !== " ") return;
              e.preventDefault();
              onBits(bits);
            }}
            onPointerMove={tip.show(`${bits} bits: ${pct(mine[i]!)} yours, ${pct(simple[i]!)} the simplest way`)}
            onPointerLeave={tip.hide}
          >
            <rect className="chart-hit" x={x(i) - 40} y={M.top - 10} width={80} height={H - M.top + 6} />
            <circle cx={x(i)} cy={y(shown[i]!)} r={5.5} />
            <text className="chart-here qz-halo" x={x(i)} y={y(shown[i]!) - 11} textAnchor="middle">
              {pct(mine[i]!)}
            </text>
            <text className="chart-tick" x={x(i)} y={H - 12} textAnchor="middle">
              {bits} bits
            </text>
          </g>
        ))}
      </svg>
      {tip.node}
    </div>
  );
});

/* ── The values between the layers ───────────────────────────────────── */

const BINS = 44;

const ValuesFigure = React.memo(function ValuesFigure({ net, design }: { net: QuantNet; design: QuantDesign }) {
  const tip = useTooltip();
  const { values } = original();
  const grids = React.useMemo(() => valueGrids(net, design, POINTS), [net, design]);
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">Values between the layers</h2>
      <ul className="viz-legend">
        <li data-key="before">values over the whole map</li>
        <li data-key="kv">too large for the calibrated range: clipped</li>
        <li data-key="weights">levels</li>
      </ul>
      <svg viewBox="0 0 760 178" role="group" aria-label="How large the values between the layers are, and the levels they are stored on">
        {values.map((list, l) => (
          <Histogram key={l} list={list} grid={grids[l]!} x0={l ? 396 : 8} title={`After layer ${l + 1}`} show={tip.show} hide={tip.hide} />
        ))}
      </svg>
      <p className="viz-axis-text" data-steady="">
        {design.valueBits === 16
          ? "Not rounded now. In 8 or 4 bits, the range has to be fixed before the questions arrive. Zeros are left out here: they stay exact."
          : design.shifted
            ? "The levels start at 0, so every one of them is used. Zeros are left out here: they stay exact."
            : "The levels also reach as far below 0, where no value ever is. Zeros are left out here: they stay exact."}
      </p>
      {tip.node}
    </div>
  );
});

function Histogram({ list, grid, x0, title, show, hide }: { list: readonly number[]; grid: LevelGrid | null; x0: number; title: string; show: (text: string) => (e: React.PointerEvent) => void; hide: () => void }) {
  const { bins, widest } = React.useMemo(() => {
    const top = list.reduce((m, v) => Math.max(m, v), 0);
    const counts = new Array<number>(BINS).fill(0);
    for (const v of list) if (v > 0) counts[Math.min(BINS - 1, Math.floor((v / top) * BINS))]!++;
    return { bins: counts, widest: top };
  }, [list]);
  const [WIDTH, BASE, TALL] = [348, 128, 92];
  const most = Math.max(...bins);
  const used = grid ? grid.top - grid.zero + 1 : 0;
  const range = grid ? (used - 1) * grid.step : Infinity;
  const clipped = list.filter((v) => v > range + 1e-9).length / list.filter((v) => v > 0).length;
  const [edge] = useEased([x0 + Math.min(1, range / widest) * WIDTH]) as [number];
  return (
    <g onPointerMove={show(grid ? `${used} of ${grid.top + 1} levels are used, ${grid.step.toFixed(3)} apart. ${pct(clipped)} of the values are clipped` : "Not rounded")} onPointerLeave={hide}>
      <rect className="chart-hit" x={x0} y={0} width={WIDTH} height={178} />
      <text className="chart-here" x={x0} y={15}>
        {title}
      </text>
      <text className="chart-tick" x={x0 + WIDTH} y={15} textAnchor="end">
        {grid ? `${used} of ${grid.top + 1} levels used, ${pct(clipped)} clipped` : "not rounded"}
      </text>
      {bins.map((count, i) => (
        <rect key={i} className="qz-bin" data-clipped={((i + 0.5) / BINS) * widest > range ? "" : undefined} x={x0 + (i / BINS) * WIDTH} y={BASE - Math.sqrt(count / most) * TALL} width={WIDTH / BINS - 1} height={Math.sqrt(count / most) * TALL} />
      ))}
      <path className="chart-grid" d={`M${x0} ${BASE} H${x0 + WIDTH}`} />
      {grid
        ? Array.from({ length: used }, (_, k) => k * grid.step)
            .filter((v) => v <= widest)
            .map((v) => <path key={v} className="qz-level" data-dense={used > 40 ? "" : undefined} d={`M${x0 + (v / widest) * WIDTH} ${BASE + 3} v11`} />)
        : null}
      {grid && range < widest ? <path className="mem-limit" d={`M${edge} 28 V${BASE + 14}`} /> : null}
      <text className="chart-tick" x={x0} y={BASE + 32}>
        0
      </text>
      <text className="chart-tick" x={x0 + WIDTH} y={BASE + 32} textAnchor="end">
        {widest.toFixed(1)}
      </text>
    </g>
  );
}

/* ── One second of writing ───────────────────────────────────────────── */

const LANE = { x: 92, width: 560 };

function SpeedFigure({ plain, yours, batch, bits, clock }: { plain: StepTime; yours: StepTime; batch: number; bits: number; clock: number }) {
  const tip = useTooltip();
  const x = (s: number) => LANE.x + Math.min(1, s) * LANE.width;
  const lanes = [
    { name: "Original", size: 16, y: 18, time: plain },
    { name: "Yours", size: bits, y: 92, time: yours },
  ];
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">
        One second of writing, 8B model on a laptop <span className="tag">calculated</span>
      </h2>
      <ul className="viz-legend">
        <li data-key="weights">reading the weights from memory</li>
        <li data-key="kv">calculating</li>
        <li data-key="harm">{batch === 1 ? "a token" : `${batch} tokens, one per answer`}</li>
      </ul>
      <svg viewBox="0 0 760 190" role="img" aria-label={`16 bits: ${plain.speed.toFixed(1)} tokens per second. Yours: ${yours.speed.toFixed(1)}. A step waits for ${yours.read >= yours.compute ? "memory" : "the arithmetic"}.`}>
        {lanes.map(({ name, size, y, time }) => {
          const steps = Array.from({ length: Math.ceil(1 / time.step - 1e-9) }, (_, k) => k * time.step);
                    const bar = (from: number, long: number) => Math.max(0, x(Math.min(clock, from + long)) - x(from) - (long * LANE.width > 6 && clock >= from + long ? 1.5 : 0));
          const done = Math.floor(clock / time.step + 1e-9);
          return (
            <g key={name} onPointerMove={tip.show(`${bitText(size)} bits: ${ms(time.read)} to read, ${ms(time.compute)} to calculate. A step takes the longer of the two`)} onPointerLeave={tip.hide}>
              <rect className="chart-hit" x={0} y={y - 6} width={760} height={62} />
              <text className="viz-row-label" x={0} y={y + 12}>
                {name}
              </text>
              <text className="chart-tick" x={0} y={y + 27}>
                {bitText(size)} bits
              </text>
              <rect className="slot-lane" x={LANE.x} y={y} width={LANE.width} height={27} />
              {steps.map((s) => (clock > s ? <React.Fragment key={s}>
                <rect className="qz-read" x={x(s)} y={y} width={bar(s, time.read)} height={13} />
                <rect className="qz-compute" x={x(s)} y={y + 14} width={bar(s, time.compute)} height={13} />
              </React.Fragment> : null))}
              {steps.slice(0, done).map((s) => (
                <circle key={s} className="qz-token" cx={x(s + time.step) - 3} cy={y + 38} r={3} />
              ))}
              <text className="chart-here" x={LANE.x + LANE.width + 12} y={y + 12}>
                {time.speed.toFixed(time.speed < 100 ? 1 : 0)}
              </text>
              <text className="chart-tick" x={LANE.x + LANE.width + 12} y={y + 27}>
                tokens/s
              </text>
            </g>
          );
        })}
        {clock < 1 ? <path className="mem-limit" d={`M${x(clock)} 10 V150`} /> : null}
        {[0, 0.25, 0.5, 0.75, 1].map((s) => (
          <text key={s} className="chart-tick" x={x(s)} y={172} textAnchor={s === 0 ? "start" : s === 1 ? "end" : "middle"}>
            {s === 1 ? "1 s" : s}
          </text>
        ))}
      </svg>
      <p className="viz-axis-text" data-steady="">
        {yours.read >= yours.compute ? "Your steps wait for memory, so fewer bits still make them faster." : "Your steps wait for the arithmetic, so fewer bits no longer make them faster."} Each step reads all weights once and gives every answer one token. {clock < 1 && clock > 0 ? "Shown about five times slower." : ""}
      </p>
      {tip.node}
    </div>
  );
}
