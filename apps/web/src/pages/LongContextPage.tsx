import * as React from "react";
import { fewestDirectLooks, FIRST_TOKENS, fullLooks, isFullLayer, isShared, keptIn, longCacheGiB, looksIn, MARK_EVERY, nearestSeen, sees, strideOf, totalKept, totalLooks, traceFact, wayToLast, type FactTrace, type LongContextDesign, type LongPattern, type SharedTokens } from "@glassbox/inference-core";
import { Segmented, Slider } from "../components/controls";
import { Lesson, type LessonStep } from "../components/Lesson";
import { useTooltip } from "../components/Tooltip";
import { PlayerBar, usePlayer } from "../components/motion";
import { VisualizerPage } from "../components/VisualizerPage";
import { EXERCISES } from "../practice-files";
import { LONG_CONTEXT_STAGE } from "../study/long-context";
import { go } from "../study/route";
import "./viz.css";
import "./long-context.css";

const OPEN: LongContextDesign = { pattern: "window", window: 4, every: 4, shared: "none", layers: 12, length: 64 };
const LESSON: LongContextDesign = { ...OPEN, window: 8, layers: 8 };
const FACT = 8;
const PATTERNS: Readonly<Record<LongPattern, readonly [string, string]>> = {
  full: ["All", "Every layer sees the whole text so far"],
  window: ["Window", "Every layer sees only the nearest tokens"],
  spread: ["Spread", "Layers skip tokens: every 1st, 2nd, 4th, then 8th"],
  mixed: ["Mixed", "Most layers see a window, some see everything"],
};
const count = (n: number) => n.toLocaleString("en-US");
const percent = (v: number) => `${(v * 100).toFixed(1)}%`;
/** A share as a percentage, or as 1 in many once that would be all zeros. */
const shareText = (s: number) => (s === 0 ? "nothing" : s >= 0.001 ? percent(s) : `1 in ${count(Number((1 / s).toPrecision(2)))}`);
const layerName = (d: LongContextDesign, l: number) => (isFullLayer(d, l) ? "all" : strideOf(d, l) > 1 ? `every ${strideOf(d, l)}${strideOf(d, l) === 2 ? "nd" : "th"}` : "window");
const same = (a: LongContextDesign, b: LongContextDesign) => (Object.keys(a) as (keyof LongContextDesign)[]).every((k) => a[k] === b[k]);

export function LongContextPage({ tab }: { tab: string | null }) {
  const player = usePlayer(12);
  const [design, setDesign] = React.useState(OPEN);
  const [wanted, setFact] = React.useState(FACT);
  const [picked, setPicked] = React.useState<number | null>(null);
  const fact = Math.min(wanted, design.length - 2);
  const change = (patch: Partial<LongContextDesign>) => (player.finish(), setPicked(null), setDesign((d) => ({ ...d, ...patch })));

  const trace = React.useMemo(() => traceFact(design, fact), [design, fact]);
  const way = React.useMemo(() => wayToLast(trace), [trace]);
  const at = player.t * design.layers;
  const done = Math.floor(at);
  const last = design.length - 1;
  const hops = trace.hops.at(-1)![last]!;
  const share = trace.share.at(-1)![last]!;
  const furthest = trace.hops[done]!.reduce((far, h, i) => (h < Infinity ? i : far), fact);

  const looks = totalLooks(design) / fullLooks(design.layers, design.length);
  const kept = totalKept(design) / (design.layers * design.length);

  const test = React.useMemo(() => {
    const d = { ...design, length: 128 };
    return { direct: fewestDirectLooks(d), near: nearestSeen(d), looks: totalLooks(d) / fullLooks(d.layers, 128), kept: totalKept(d) / (d.layers * 128) };
  }, [design]);
  const goals = [
    { text: "the last token looks straight at every token, in 2 layers or more", now: test.direct === 1 ? "1 layer" : `${test.direct} layers`, ok: test.direct >= 2 },
    { text: "every layer sees the 8 nearest tokens without gaps", now: String(Math.min(test.near, 128)), ok: test.near >= 8 },
    { text: "at most 35% of the looks of full attention", now: percent(test.looks), ok: test.looks <= 0.35 },
    { text: "at most 30% of its keys and values kept", now: percent(test.kept), ok: test.kept <= 0.3 },
    { text: "at most 8 layers", now: String(design.layers), ok: design.layers <= 8 },
  ];

  const preset = (label: string, patch: Partial<LongContextDesign>, where = FACT) => {
    const d = { ...LESSON, ...patch };
    return { label, run: () => (setDesign(d), setFact(where), setPicked(null), player.show(0, 1)), on: same(design, d) && fact === where };
  };

  const steps: LessonStep[] = [
    {
      title: "Twice the text, four times the looks",
      body: (
        <>
          <p>In normal attention every token looks at every token before it. So the work grows with the square of the length.</p>
          <p>
            The memory grows too: the <b>keys and values</b> of all tokens must stay, in every layer, because the next token will look at them.
          </p>
        </>
      ),
      tries: [preset("32 tokens", { pattern: "full", length: 32 }), preset("64 tokens", { pattern: "full" }), preset("128 tokens", { pattern: "full", length: 128 })],
      watch: "4,224 looks, then 16,640, then 66,048. In return, a fact reaches the last token in a single look.",
    },
    {
      title: "Look at a window",
      body: (
        <>
          <p>Let every token see only itself and the 7 before it. Work and memory for each new token stay the same, however long the text gets.</p>
          <p>A fact can still travel further, because layers stack up: a token reads a neighbour, and the next layer reads that token. Each layer adds up to 7 tokens.</p>
        </>
      ),
      tries: [preset("4 layers", { layers: 4 }), preset("8 layers", {})],
      watch: "The fact is 55 tokens away. Four layers carry it 28 tokens, and it never arrives. Eight carry it 56, just enough. Only 23.3% of the looks are left.",
    },
    {
      title: "Arrived does not mean remembered",
      body: (
        <>
          <p>Every stop mixes the fact with whatever else that token sees. The colour in the first figure shows how much of it would be left if all visible tokens counted the same.</p>
          <p>A trained model can do better, since it chooses what to look at. But the tokens on the way must pass the fact on without knowing that anybody will ask for it.</p>
        </>
      ),
      tries: [preset("Window of 8", {}), preset("Window of 16", { window: 16 }), preset("All", { pattern: "full" })],
      watch: "After 8 stops, 1 part in 540,000,000 is left. With a window of 16 it is 0.7% after 4 stops, and with full attention 2.1% after one.",
    },
    {
      title: "Skip some, or share some",
      body: (
        <>
          <p>
            <b>Spread</b> layers look at every 2nd, 4th or 8th token and get far with few looks. But they miss what lies between.
          </p>
          <p>
            Or some tokens are <b>shared</b>: everybody sees them. The first ones hold the instructions. Marks along the text also collect everything before them, so they pass facts on.
          </p>
        </>
      ),
      tries: [preset("Spread", { pattern: "spread", window: 4 }), preset("First 4 shared", { shared: "first", layers: 4 }), preset("Marks", { shared: "marks", layers: 4 })],
      watch: "Spread arrives in 4 stops with 11.2% of the looks. Sharing the first 4 does nothing for a fact at token 8. Marks bring it in 2 stops, but the next mark will read everything, so 100% must be kept.",
    },
    {
      title: "Mostly windows, sometimes everything",
      body: (
        <>
          <p>Many recent models mix two kinds of layers. Window layers handle grammar and what was just said. A few full layers look things up anywhere in the text.</p>
          <p>That works because the last token knows the question. In a full layer it can look straight at the answer, with nothing in between.</p>
        </>
      ),
      tries: [preset("Every 4th full", { pattern: "mixed", window: 16 }), preset("The same, 128 tokens", { pattern: "mixed", window: 16, length: 128 })],
      watch: "One stop, as with full attention. It takes 57.6% of the looks at 64 tokens and 42.5% at 128: the longer the text, the more it saves. The two full layers already make up more than half of these looks.",
    },
  ];

  const shownLayer = picked ?? (player.t >= 1 ? 0 : Math.min(done, design.layers - 1));

  return (
    <VisualizerPage
      route="long-context"
      tab={tab}
      name="Long-context attention"
      title="Remember far, look near."
      lede="Looking at everything gets expensive in long texts. Decide who may look at whom, and see whether an early fact still reaches the end."
      code={{
        title: "Windows, shared tokens and a cache that forgets",
        body: (
          <>
            <code>layer_mask</code> decides who sees whom, <code>attend</code> uses it, and <code>RollingCache</code> keeps only what a window layer still needs. The tests check that reading token by token with that small cache gives the same numbers as
            the mask. This is the reference answer to the exercise in the Practice tab, so try that first if you want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.longContext}
      questions={LONG_CONTEXT_STAGE.questions}
      compute={LONG_CONTEXT_STAGE.compute}
    >
      {(learning) => (
        <>
          <div className="lab" data-learning={learning ? "" : undefined}>
            <aside className="panel controls" aria-label="The attention pattern">
              <Segmented label="A layer sees" value={design.pattern} options={(Object.keys(PATTERNS) as LongPattern[]).map((value) => ({ value, label: PATTERNS[value][0], title: PATTERNS[value][1] }))} onChange={(pattern) => change({ pattern })} />
              <Slider label="Tokens in the window" value={design.window} min={4} max={32} step={4} onChange={(window) => change({ window })} hint={design.pattern === "full" ? "Not used: every layer sees all." : "Itself included."} />
              <Segmented label="Full layers, if mixed" value={design.every} options={[2, 3, 4, 6].map((value) => ({ value, label: `1 in ${value}`, disabled: design.pattern !== "mixed" }))} onChange={(every) => change({ every })} />
              <Segmented
                label="Everybody also sees"
                value={design.shared}
                options={[
                  { value: "none" as SharedTokens, label: "None" },
                  { value: "first" as SharedTokens, label: `First ${FIRST_TOKENS}`, title: "The first tokens of the text" },
                  { value: "marks" as SharedTokens, label: `Each ${MARK_EVERY}th`, title: "Marks that also see everything before them" },
                ].map((o) => ({ ...o, disabled: design.pattern === "full" }))}
                onChange={(shared) => change({ shared })}
              />
              <Slider label="Layers" value={design.layers} min={2} max={12} onChange={(layers) => change({ layers })} />
              <Slider label="Tokens in the text" value={design.length} min={32} max={128} step={16} onChange={(length) => change({ length })} />
              <Slider label="The fact is token" value={fact} min={0} max={design.length - 2} onChange={(f) => (player.finish(), setFact(f))} hint="Or click a token in the first row." />
              <div className="tries">
                <button type="button" className="try" onClick={() => (setDesign(OPEN), setFact(FACT), setPicked(null), player.show(0, 1))}>
                  Reset
                </button>
              </div>
            </aside>

            <section className="viz-main" aria-label="A fact travels through the layers">
              <PlayerBar player={player} label="Through the layers">
                After <b>{done}</b> of {design.layers} layers · the fact has come <b>{furthest - fact}</b> of {last - fact} tokens
              </PlayerBar>
              <TravelFigure design={design} trace={trace} way={way} fact={fact} at={at} onFact={(f) => (player.finish(), setFact(f))} />
              <dl className="viz-stats">
                <div data-status={hops === Infinity ? "bad" : undefined}>
                  <dt>Fact at the last token</dt>
                  <dd>
                    {hops === Infinity ? "never" : hops === 1 ? "in 1 stop" : `in ${hops} stops`}
                    <small>{last - fact} tokens away</small>
                  </dd>
                </div>
                <div data-status={share < 0.001 ? "bad" : undefined}>
                  <dt>Left of it there</dt>
                  <dd>
                    {shareText(share)}
                    <small>if all looks count the same</small>
                  </dd>
                </div>
                <div>
                  <dt>Looks to calculate</dt>
                  <dd>
                    {percent(looks)}
                    <small>{count(totalLooks(design))} in all layers</small>
                  </dd>
                </div>
                <div>
                  <dt>Keys and values kept</dt>
                  <dd>
                    {percent(kept)}
                    <small>
                      {count(totalKept(design))} of {count(design.layers * design.length)}
                    </small>
                  </dd>
                </div>
              </dl>
              <div className="viz-pair">
                <MaskFigure design={design} layer={shownLayer} fact={fact} onLayer={setPicked} />
                <KeptFigure design={design} />
              </div>
              <GrowthFigure design={design} />
            </section>

            {learning ? <Lesson label="Lesson: long-context attention" steps={steps} onClose={() => go("long-context")} /> : null}
          </div>
          <div className="below">
            <section className="panel" aria-labelledby="lc-goals">
              <h2 id="lc-goals">
                Far and cheap: {goals.filter((g) => g.ok).length} of {goals.length} goals met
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
              <p className="viz-axis-text">Always tested on a text of 128 tokens. Why 2 layers? “Ana’s key is where Ben sleeps” takes two looks back: one for the key, and then one for Ben.</p>
            </section>
            <section className="panel" aria-labelledby="lc-paper">
              <h2 id="lc-paper">
                At real size <span className="tag">calculated</span>
              </h2>
              <dl className="viz-facts">
                <dt>one token</dt>
                <dd>8 heads × 128 numbers × 2 (key and value) × 2 bytes = 4 KiB in every layer</dd>
                <dt>all full</dt>
                <dd>
                  131,072 tokens × 32 layers × 4 KiB = <b>{longCacheGiB(131072, 32, 0, 0).toFixed(1)} GiB</b> for one reader
                </dd>
                <dt>1 in 4 full</dt>
                <dd>
                  8 full layers and 24 with a window of 4,096: <b>{longCacheGiB(131072, 8, 24, 4096).toFixed(1)} GiB</b>
                </dd>
                <dt>all windows</dt>
                <dd>
                  <b>{longCacheGiB(131072, 0, 32, 4096).toFixed(1)} GiB</b>, at any length
                </dd>
                <dt>simplified</dt>
                <dd>The figures use tiny texts, but the masks, stops and counts are exact. What is left of a fact assumes equal weights. A trained model chooses its weights, and only a test shows what it remembers</dd>
              </dl>
            </section>
          </div>
        </>
      )}
    </VisualizerPage>
  );
}

/* ── The fact on its way ─────────────────────────────────────────────── */

const [W, TOP, DEEP, LEFT, RIGHT] = [900, 34, 344, 92, 14];
const CELL = 11;
const strength = (s: number) => (s === 0 ? 0 : Math.min(1, Math.max(0.16, 1 + Math.log10(s) / 5)));

const Row = React.memo(function Row({ y, w, share, fact }: { y: number; w: number; share: readonly number[]; fact: number }) {
  return (
    <>
      <path className="lc-cells" d={share.map((_, i) => `M${LEFT + i * w} ${y}h${w - 1}v${CELL}h${1 - w}z`).join("")} />
      {share.map((s, i) => (s > 0 ? <rect key={i} className={i === fact && s === 1 ? "lc-fact" : "lc-has"} x={LEFT + i * w} y={y} width={w - 1} height={CELL} opacity={strength(s)} /> : null))}
    </>
  );
});

function TravelFigure({ design, trace, way, fact, at, onFact }: { design: LongContextDesign; trace: FactTrace; way: readonly number[] | null; fact: number; at: number; onFact: (fact: number) => void }) {
  const tip = useTooltip();
  const w = (W - LEFT - RIGHT) / design.length;
  const pitch = DEEP / design.layers;
  const y = (row: number) => TOP + row * pitch;
  const x = (token: number) => LEFT + (token + 0.5) * w - 0.5;
  const last = design.length - 1;
  // Lines leave the row above and arrive in the row below while the layer works.
  const reach = (l: number) => Math.min(1, Math.max(0, (at - l) / 0.75));
  const line = (l: number, from: number, to: number) => {
    const f = reach(l);
    const [y1, y2] = [y(l) + CELL, y(l + 1)];
    return `M${x(from).toFixed(1)} ${y1.toFixed(1)}L${(x(from) + (x(to) - x(from)) * f).toFixed(1)} ${(y1 + (y2 - y1) * f).toFixed(1)}`;
  };
  const token = (event: React.PointerEvent | React.MouseEvent) => {
    const box = event.currentTarget.getBoundingClientRect();
    return Math.min(last, Math.max(0, Math.floor(((event.clientX - box.left) / box.width) * design.length)));
  };
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">
        How far one fact travels <span className="tag">calculated</span>
      </h2>
      <ul className="viz-legend">
        <li data-lc="fact">the fact</li>
        <li data-lc="has">tokens that know of it, fading as less of it is left</li>
        <li data-lc="way">its shortest way to the last token</li>
      </ul>
      <svg viewBox={`0 0 ${W} ${TOP + DEEP + 34}`} role="img" aria-label={way ? `The fact at token ${fact} reaches the last token` : `The fact at token ${fact} never reaches the last token`}>
        <text className="chart-tick" x={x(fact)} y={TOP - 10} textAnchor={fact < 4 ? "start" : fact > last - 8 ? "end" : "middle"}>
          the fact
        </text>
        {Array.from({ length: design.layers }, (_, l) => (
          <text key={l} className="chart-tick" data-now={Math.floor(at) === l ? "" : undefined} x={LEFT - 10} y={y(l + 1) + 9} textAnchor="end">
            {l + 1} · {layerName(design, l)}
          </text>
        ))}
        <text className="chart-tick" x={LEFT - 10} y={y(0) + 9} textAnchor="end">
          the text
        </text>
        {trace.from.map((from, l) => (at > l ? <path key={l} className="lc-lines" d={from.map((k, q) => (trace.hops[l + 1]![q]! < Infinity ? line(l, k, q) : "")).join("")} /> : null))}
        {trace.share.map((share, row) => (
          <g key={row} opacity={row === 0 ? 1 : Math.min(1, Math.max(0, (at - row + 0.4) / 0.4))}>
            <Row y={y(row)} w={w} share={share} fact={fact} />
          </g>
        ))}
        {way ? <path className="lc-way" d={way.slice(1).map((to, l) => (at > l ? line(l, way[l]!, to) : "")).join("")} /> : null}
        <rect className="lc-last" data-ok={way && at >= design.layers ? "" : undefined} x={LEFT + last * w - 2} y={y(design.layers) - 2} width={w + 3} height={CELL + 4} />
        <text className="chart-here" x={W - RIGHT} y={y(design.layers) + CELL + 19} textAnchor="end">
          the last token{at >= design.layers ? (way ? " knows of it" : " has never heard of it") : ""}
        </text>
        {trace.share.map((share, row) => (
          <rect
            key={row}
            className="chart-hit"
            data-text={row === 0 ? "" : undefined}
            x={LEFT}
            y={y(row) - 3}
            width={w * design.length}
            height={CELL + 6}
            onPointerMove={(e) => {
              const i = token(e);
              tip.show(row === 0 ? (i === fact ? `Token ${i}, the fact` : `Token ${i}. Click to put the fact here`) : row > at ? `Token ${i}: layer ${row} is still to come` : share[i] ? `Token ${i} after layer ${row}: ${shareText(share[i]!)} of it is left` : `Token ${i} after layer ${row}: does not know of it`)(e);
            }}
            onPointerLeave={tip.hide}
            onClick={row === 0 ? (e) => onFact(Math.min(last - 1, token(e))) : undefined}
          />
        ))}
      </svg>
      {tip.node}
    </div>
  );
}

/* ── Who sees whom, in one layer ─────────────────────────────────────── */

/** Neighbouring true cells as one box each. */
const boxes = (row: readonly boolean[], y: number, w: number, h: number) => {
  let d = "";
  for (let i = 0; i < row.length; i++) {
    if (!row[i]) continue;
    const from = i;
    while (row[i + 1]) i++;
    d += `M${(from * w).toFixed(2)} ${y.toFixed(2)}h${((i + 1 - from) * w).toFixed(2)}v${h.toFixed(2)}H${(from * w).toFixed(2)}z`;
  }
  return d;
};

function MaskFigure({ design, layer, fact, onLayer }: { design: LongContextDesign; layer: number; fact: number; onLayer: (layer: number) => void }) {
  const tip = useTooltip();
  const n = design.length;
  const c = 300 / n;
  const grid = React.useMemo(() => Array.from({ length: n }, (_, q) => boxes(Array.from({ length: n }, (_, k) => sees(design, layer, q, k)), q * c, c, c)).join(""), [design, layer, n, c]);
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">Who looks at whom in layer {layer + 1}</h2>
      <div className="seg lc-layers" role="group" aria-label="Layer">
        {Array.from({ length: design.layers }, (_, l) => (
          <button key={l} type="button" aria-pressed={l === layer} aria-label={`Layer ${l + 1}, ${layerName(design, l)}`} onClick={() => onLayer(l)}>
            {l + 1}
          </button>
        ))}
      </div>
      <svg viewBox="-60 -6 420 340" role="img" aria-label={`${count(looksIn(design, layer))} looks in this layer`}>
        <rect className="lc-ground" width={300} height={300} />
        <path className="lc-later" d="M0 0H300V300z" />
        <path className="lc-sees" d={grid} />
        <rect className="lc-band" x={fact * c} y={0} width={c} height={300} />
        <text className="chart-tick" x={-8} y={10} textAnchor="end">
          first
        </text>
        <text className="chart-tick" x={-8} y={300} textAnchor="end">
          last
        </text>
        <text className="chart-tick" transform="translate(-14 150) rotate(-90)" textAnchor="middle">
          this token looks
        </text>
        <text className="chart-tick" x={150} y={324} textAnchor="middle">
          at this token
        </text>
        <rect
          className="chart-hit"
          width={300}
          height={300}
          onPointerMove={(e) => {
            const box = e.currentTarget.getBoundingClientRect();
            const [k, q] = [(e.clientX - box.left) / box.width, (e.clientY - box.top) / box.height].map((v) => Math.min(n - 1, Math.max(0, Math.floor(v * n)))) as [number, number];
            tip.show(k > q ? `Token ${k} comes after token ${q}` : `Token ${q} ${sees(design, layer, q, k) ? "looks" : "does not look"} at token ${k}${k !== q && (isShared(design, k) || isShared(design, q)) && !isFullLayer(design, layer) ? ", a shared one" : ""}`)(e);
          }}
          onPointerLeave={tip.hide}
        />
      </svg>
      <p className="viz-axis-text">{count(looksIn(design, layer))} looks. The orange line is the fact. Nobody looks ahead.</p>
      {tip.node}
    </div>
  );
}

/* ── What the next token needs ───────────────────────────────────────── */

function KeptFigure({ design }: { design: LongContextDesign }) {
  const tip = useTooltip();
  const [w, pitch] = [340 / design.length, 300 / design.layers];
  const rows = React.useMemo(() => Array.from({ length: design.layers }, (_, l) => keptIn(design, l)), [design]);
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">Keys and values to keep</h2>
      <ul className="viz-legend lc-kept-legend">
        <li data-lc="kept">kept</li>
        <li data-lc="gone">can be thrown away</li>
      </ul>
      <svg viewBox="-60 -6 420 340" role="img" aria-label={`Kept in each layer: ${rows.map((r) => r.filter(Boolean).length).join(", ")} tokens`}>
        {rows.map((row, l) => {
          const h = Math.min(20, pitch - 5);
          const y = l * pitch + (pitch - h) / 2;
          const n = row.filter(Boolean).length;
          return (
            <g key={l} onPointerMove={tip.show(`Layer ${l + 1} keeps ${n} of ${design.length} tokens`)} onPointerLeave={tip.hide}>
              <rect className="lc-gone" y={y} width={300} height={h} />
              <path className="lc-kept" transform={`scale(${300 / 340} 1)`} d={boxes(row, y, w, h)} />
              <text className="chart-tick" x={-8} y={y + h / 2 + 4} textAnchor="end">
                layer {l + 1}
              </text>
              <text className="chart-tick" x={308} y={y + h / 2 + 4}>
                {n}
              </text>
            </g>
          );
        })}
        <text className="chart-tick" x={0} y={324}>
          first token
        </text>
        <text className="chart-tick" x={300} y={324} textAnchor="end">
          last
        </text>
      </svg>
      <p className="viz-axis-text">Kept if any token still to come may look at it.</p>
      {tip.node}
    </div>
  );
}

/* ── What a longer text costs ────────────────────────────────────────── */

const LENGTHS = Array.from({ length: 15 }, (_, i) => 16 + i * 8);

function GrowthFigure({ design }: { design: LongContextDesign }) {
  const tip = useTooltip();
  const [GW, GH, L, R, T, B] = [764, 236, 64, 150, 14, 44];
  const mine = React.useMemo(() => LENGTHS.map((n) => totalLooks(design, n)), [design]);
  const full = LENGTHS.map((n) => fullLooks(design.layers, n));
  const most = full.at(-1)!;
  const x = (n: number) => L + ((n - 16) / 112) * (GW - L - R);
  const y = (v: number) => GH - B - (v / most) * (GH - T - B);
  const path = (values: readonly number[]) => values.map((v, i) => `${i ? "L" : "M"}${x(LENGTHS[i]!).toFixed(1)} ${y(v).toFixed(1)}`).join("");
  const now = LENGTHS.indexOf(design.length);
  const isFull = design.pattern === "full";
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">Looks in all layers, as the text gets longer</h2>
      <svg viewBox={`0 0 ${GW} ${GH}`} role="img" aria-label={`At 128 tokens: ${count(mine.at(-1)!)} looks, and ${count(most)} with full attention`}>
        {[0, 0.25, 0.5, 0.75, 1].map((f) => (
          <g key={f}>
            <path className="chart-grid" d={`M${L} ${y(f * most)}H${GW - R}`} />
            <text className="chart-tick" x={L - 8} y={y(f * most) + 4} textAnchor="end">
              {count(Math.round(f * most))}
            </text>
          </g>
        ))}
        {[16, 32, 64, 96, 128].map((n) => (
          <text key={n} className="chart-tick" x={x(n)} y={GH - B + 18} textAnchor="middle">
            {n}
          </text>
        ))}
        <text className="chart-tick" x={(L + GW - R) / 2} y={GH - 8} textAnchor="middle">
          tokens in the text
        </text>
        <path className="chart-cross" d={`M${x(design.length)} ${T}V${GH - B}`} />
        <path className="chart-line lc-all" d={path(full)} />
        {isFull ? null : <path className="chart-line" data-series="1" d={path(mine)} />}
        <circle className="chart-dot lc-all" cx={x(design.length)} cy={y(full[now]!)} r={4.5} />
        {isFull ? null : <circle className="chart-dot" data-series="1" cx={x(design.length)} cy={y(mine[now]!)} r={4.5} />}
        <text className="chart-here" x={GW - R + 10} y={y(most) + 4}>
          all layers see all
        </text>
        {isFull ? null : (
          <text className="chart-here" x={GW - R + 10} y={Math.max(y(mine.at(-1)!), y(most) + 18) + 4}>
            your design
          </text>
        )}
        {LENGTHS.map((n, i) => (
          <rect key={n} className="chart-hit" x={x(n) - 18} y={T} width={36} height={GH - T - B} onPointerMove={tip.show(`${n} tokens: ${count(mine[i]!)} looks, ${percent(mine[i]! / full[i]!)} of full attention`)} onPointerLeave={tip.hide} />
        ))}
      </svg>
      {tip.node}
    </div>
  );
}
