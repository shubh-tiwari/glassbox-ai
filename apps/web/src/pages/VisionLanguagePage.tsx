import * as React from "react";
import { knownResult, lookAt, PICTURE, readInSteps, TILE, TOKEN_WIDTH, tokensForPicture, viewsOf, visionCost, type Merge, type Patch, type Side, type VisionDesign, type VisionLook, type VisionResult, type Views } from "@glassbox/inference-core";
import { Segmented } from "../components/controls";
import { Lesson, type LessonStep } from "../components/Lesson";
import { PlayerBar, usePlayer } from "../components/motion";
import { useTooltip } from "../components/Tooltip";
import { VisualizerPage } from "../components/VisualizerPage";
import { EXERCISES } from "../practice-files";
import { VISION_LANGUAGE_STAGE } from "../study/vision-language";
import { go } from "../study/route";
import "./viz.css";
import "./vision-language.css";

const OPEN: VisionDesign = { side: 192, patch: 8, merge: "none", numbers: 8, views: "whole" };
/** "Which gate, and what is the last digit in row three?" */
const QUESTION = ["Which", " gate", ",", " and", " what", " is", " the", " last", " digit", " in", " row", " three", "?"];
const VIEWS: Readonly<Record<Views, readonly [string, string]>> = {
  whole: ["Whole", "All patches in one go"],
  tiles: ["Tiles", "Four tiles of 96 × 96 pixels, each on its own"],
  both: ["Tiles + small", "Four tiles, and the whole picture shrunk to 96 × 96"],
};
const percent = (v: number) => `${Math.round(v * 100)}%`;
const whole = (v: number) => v.toLocaleString("en-US");

/** Work in slices of a few milliseconds, so that the picture keeps moving. */
function useResult(design: VisionDesign): VisionResult | null {
  const [result, setResult] = React.useState<{ design: VisionDesign; r: VisionResult } | null>(null);
  const known = knownResult(design);
  React.useEffect(() => {
    if (knownResult(design)) return;
    let timer = 0;
    const work = readInSteps(design);
    const slice = () => {
      const end = performance.now() + 7;
      while (performance.now() < end) {
        const step = work.next();
        if (step.done) return setResult({ design, r: step.value });
      }
      timer = window.setTimeout(slice, 4);
    };
    timer = window.setTimeout(slice, 60);
    return () => window.clearTimeout(timer);
  }, [design]);
  return known ?? (result?.design === design ? result.r : null);
}

export function VisionLanguagePage({ tab }: { tab: string | null }) {
  const player = usePlayer(12);
  const [design, setDesign] = React.useState<VisionDesign>(OPEN);
  const [index, setIndex] = React.useState(0);
  const change = (patch: Partial<VisionDesign>) => (player.finish(), setDesign((d) => ({ ...d, ...patch })));
  const look = React.useMemo(() => lookAt(design, index), [design, index]);
  const cost = visionCost(design);
  const result = useResult(design);

  const preset = (label: string, patch: Partial<VisionDesign>) => {
    const d: VisionDesign = { side: 192, patch: 8, merge: "none", numbers: 16, views: "whole", ...patch };
    return { label, run: () => (setDesign(d), setIndex(0), player.show(0, 1)), on: JSON.stringify(d) === JSON.stringify(design) && index === 0 };
  };

  // The question comes last, once the picture is in.
  const reading = Math.min(1, player.t / 0.92);
  const tokensDone = player.t >= 1 ? cost.tokens : Math.min(cost.tokens, Math.floor(1 + (cost.tokens - 1) * reading ** 2.6 + 1e-9));
  const asked = Math.floor(Math.max(0, (player.t - 0.92) / 0.08) * QUESTION.length + 1e-9);

  const goals = [
    { text: "84% of the small digits can be read", now: result ? percent(result.print) : "…", ok: !!result && result.print >= 0.84 },
    { text: "the gate number in 95% of the pictures", now: result ? percent(result.gate) : "…", ok: !!result && result.gate >= 0.95 },
    { text: `at most 200 tokens, with at most ${TOKEN_WIDTH} numbers each`, now: `${whole(cost.tokens)} × ${cost.width}`, ok: cost.tokens <= 200 && cost.width <= TOKEN_WIDTH },
    { text: "at most 110,000 pairs of patches", now: whole(cost.pairs), ok: cost.pairs <= 110_000 },
  ];

  const steps: LessonStep[] = [
    {
      title: "A picture becomes tokens",
      body: (
        <>
          <p>
            A text model reads a row of tokens. So the picture is cut into <b>patches</b>, and each patch is turned into a list of numbers, just like a word. The model then reads both kinds in one row.
          </p>
          <p>A sharper picture has more patches. Twice the side means four times the tokens.</p>
        </>
      ),
      tries: [preset("64 pixels", { side: 64 }), preset("96 pixels", { side: 96 }), preset("192 pixels", { side: 192 })],
      watch: "64 pixels a side make 64 tokens, 96 make 144 and 192 make 576. Of the small digits, 35%, 54% and 87% can be read.",
    },
    {
      title: "How large is a patch?",
      body: (
        <>
          <p>Every patch gets the same 16 numbers here, whatever is on it. A patch of 4 × 4 pixels has 16 pixels, so nothing is lost. One of 16 × 16 has 256 pixels, with four small digits on it.</p>
          <p>Large patches make few tokens, but small print does not survive.</p>
        </>
      ),
      tries: [preset("4 × 4", { patch: 4 }), preset("8 × 8", {}), preset("16 × 16", { patch: 16 })],
      watch: "2,304, 576 or 144 tokens. With them, 99%, 87% or 48% of the small digits can be read. The large gate number is fine each time.",
    },
    {
      title: "Four neighbours, one token",
      body: (
        <>
          <p>Many models merge 2 × 2 neighbours before the text model reads them. That leaves a quarter of the tokens.</p>
          <p>
            <b>Averaging</b> them mixes four digits into one blur. <b>Stacking</b> puts their numbers one after the other: the token gets four times as wide, but keeps everything. This is also called pixel shuffle.
          </p>
        </>
      ),
      tries: [preset("Average", { merge: "average" }), preset("Stack", { merge: "stack" })],
      watch: "Both leave 144 tokens instead of 576. Averaged, 33% of the small digits can be read. Stacked, 87%, as many as before.",
    },
    {
      title: "Cut it into tiles",
      body: (
        <>
          <p>Inside the picture encoder, each patch looks at every other. With 576 patches that is a lot of pairs. Four tiles, each on its own, need only a quarter.</p>
          <p>But no tile sees the whole gate number. A small copy of the whole picture brings it back, for a few more tokens.</p>
        </>
      ),
      tries: [preset("Whole", {}), preset("Tiles", { views: "tiles" }), preset("Tiles + small", { views: "both" })],
      watch: "Pairs fall from 331,776 to 82,944, but the gate is right in only 13% of the pictures. With the small copy it is 100% again, for 103,680 pairs and 144 more tokens.",
    },
    {
      title: "It depends on the question",
      body: (
        <>
          <p>
            Your question has {QUESTION.length} tokens. The picture can take a hundred times as many, and you pay for them in every later message too.
          </p>
          <p>If you only need the gate, a tiny picture is enough. If you need the small print, it is not, and the model may then make up digits that look right.</p>
        </>
      ),
      tries: [preset("Only the gate", { side: 64, patch: 16, numbers: 8 }), preset("Every digit", { patch: 4 })],
      watch: "With 16 tokens the gate is right every time, but only 16% of the small digits. For 99% of them, the same picture takes 2,304 tokens.",
    },
  ];

  const single = design.side <= TILE;
  return (
    <VisualizerPage
      route="vision-language"
      tab={tab}
      name="Vision-language models"
      title="A picture, read like a sentence."
      lede="Cut a boarding pass into patches and turn them into tokens. See what they cost, and what can still be read."
      code={{
        title: "From pixels to tokens, in Python",
        body: (
          <>
            <code>patchify</code> cuts the picture, <code>fit_projection</code> and <code>embed</code> turn patches into numbers, <code>merge_stack</code> joins neighbours, and <code>splice</code> puts them into the text. This is the reference answer
            to the exercise in the Practice tab, so try that first if you want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.visionLanguage}
      questions={VISION_LANGUAGE_STAGE.questions}
      compute={VISION_LANGUAGE_STAGE.compute}
    >
      {(learning) => (
        <>
          <div className="lab" data-learning={learning ? "" : undefined}>
            <aside className="panel controls" aria-label="How the picture is read">
              <Segmented label="Picture, pixels a side" value={design.side} options={([64, 96, 192] as Side[]).map((value) => ({ value, label: String(value) }))} onChange={(side) => change({ side })} />
              <Segmented label="Patch, pixels a side" value={design.patch} options={([4, 8, 16] as Patch[]).map((value) => ({ value, label: String(value) }))} onChange={(patch) => change({ patch })} />
              <Segmented label="Numbers for each patch" value={design.numbers} options={[4, 8, 16, 32].map((value) => ({ value, label: String(value) }))} onChange={(numbers) => change({ numbers })} />
              <Segmented
                label="Four neighbours"
                value={design.merge}
                options={[
                  { value: "none" as Merge, label: "Keep", title: "Every patch is a token" },
                  { value: "average" as Merge, label: "Average", title: "One token with the mean of the four" },
                  { value: "stack" as Merge, label: "Stack", title: "One token, four times as wide" },
                ]}
                onChange={(merge) => change({ merge })}
              />
              <Segmented label="The encoder sees" value={design.views} options={(Object.keys(VIEWS) as Views[]).map((value) => ({ value, label: VIEWS[value][0], title: VIEWS[value][1], disabled: single }))} onChange={(views) => change({ views })} />
              <p className="viz-axis-text">{single ? `Tiles have ${TILE} pixels, so this picture is one.` : `A tile has ${TILE} × ${TILE} pixels.`}</p>
              <div className="tries">
                <button type="button" className="try" onClick={() => (setIndex((i) => i + 1), player.show(0, 1))}>
                  New picture
                </button>
                <button type="button" className="try" onClick={() => (setDesign(OPEN), setIndex(0), player.show(0, 1))}>
                  Reset
                </button>
              </div>
            </aside>

            <section className="viz-main" aria-label="From the picture to the tokens">
              <PlayerBar player={player} label="Reading the picture">
                <b>{whole(tokensDone)}</b> of {whole(cost.tokens)} picture tokens · the question has {QUESTION.length}
              </PlayerBar>
              <MainFigure look={look} design={design} done={tokensDone} asked={asked} total={cost.tokens} finished={player.t >= 1} />
              <dl className="viz-stats">
                <div data-status={result && result.print < 0.84 ? "bad" : undefined}>
                  <dt>Small digits read</dt>
                  <dd>
                    {result ? percent(result.print) : "…"}
                    <small>guessing gives 10%</small>
                  </dd>
                </div>
                <div data-status={result && result.gate < 0.95 ? "bad" : undefined}>
                  <dt>Gate number read</dt>
                  <dd>
                    {result ? percent(result.gate) : "…"}
                    <small>both digits, in 80 pictures</small>
                  </dd>
                </div>
                <div>
                  <dt>Tokens</dt>
                  <dd>
                    {whole(cost.tokens)}
                    <small>
                      with {cost.width} number{cost.width > 1 ? "s" : ""} each
                    </small>
                  </dd>
                </div>
                <div>
                  <dt>Pairs in the encoder</dt>
                  <dd>
                    {whole(cost.pairs)}
                    <small>patches that look at each other</small>
                  </dd>
                </div>
              </dl>
              <div className="viz-pair">
                <BackFigure look={look} design={design} />
                <ReadFigure look={look} read={result?.reads[index % result.reads.length] ?? null} />
              </div>
              <div className="viz-pair">
                <GrowthFigure design={design} />
                <PairsFigure design={design} />
              </div>
            </section>

            {learning ? <Lesson label="Lesson: vision-language models" steps={steps} onClose={() => go("vision-language")} /> : null}
          </div>
          <div className="below">
            <section className="panel" aria-labelledby="vl-goals">
              <h2 id="vl-goals">
                Sharp and small: {goals.filter((g) => g.ok).length} of {goals.length} goals met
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
              <p className="viz-axis-text">The text model takes tokens of up to {TOKEN_WIDTH} numbers. Read on 80 new pictures.</p>
            </section>
            <section className="panel" aria-labelledby="vl-paper">
              <h2 id="vl-paper">
                At real size <span className="tag">calculated</span>
              </h2>
              <dl className="viz-facts">
                <dt>a photo</dt>
                <dd>
                  1,024 × 1,024 pixels, patches of 14, four merged: {whole(tokensForPicture(1024, 1024, 14))} patches, <b>{whole(tokensForPicture(1024, 1024, 14, 2))} tokens</b>. A page of text has about 700
                </dd>
                <dt>a video</dt>
                <dd>
                  One minute, one picture a second, 256 tokens each: <b>{whole(60 * 256)} tokens</b>
                </dd>
                <dt>one matrix</dt>
                <dd>14 × 14 pixels in 3 colours are 588 numbers. One matrix turns them into about 1,000, the same for each patch</dd>
                <dt>place</dt>
                <dd>A patch does not know where it was. So its row and column are added, for example by turning the vectors (RoPE)</dd>
                <dt>simplified</dt>
                <dd>There is only the projection, no layers after it. It is the best one for redrawing patches, fitted on 60 pictures. Digits are read by least squares, fitted on 120 pictures and tested on 80 others. Nothing puts two tiles together again; a real text model partly can</dd>
              </dl>
            </section>
          </div>
        </>
      )}
    </VisualizerPage>
  );
}

/* ── Pixels as pictures ──────────────────────────────────────────────── */

/** Ink is dark on light paper, in both themes, like the real thing. */
function toImage(pixels: ArrayLike<number>, side: number): string {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = side;
  const context = canvas.getContext("2d")!;
  const image = context.createImageData(side, side);
  for (let i = 0; i < side * side; i++) {
    const v = 222 - 200 * Math.max(-0.1, Math.min(1.05, pixels[i]!));
    image.data.set([v, v, v, 255], i * 4);
  }
  context.putImageData(image, 0, 0);
  return canvas.toDataURL();
}

const BIG = 288;
const GAP = 8;
/** Where a view is drawn: tiles with gaps between them, the overview beside them. */
function placeOf(view: { x: number; y: number; side: number; of: number; overview: boolean }, tiled: boolean): { x: number; y: number; size: number } {
  if (view.overview) return { x: BIG + 24, y: 18, size: 104 };
  if (!tiled) return { x: 0, y: 18, size: BIG };
  const size = (BIG - GAP) / 2;
  return { x: view.x ? size + GAP : 0, y: 18 + (view.y ? size + GAP : 0), size };
}

/* ── The way of a patch ──────────────────────────────────────────────── */

const [W, H] = [780, 322];
const TX = 452;
const COLS = 54;
const STEP = 6;

function MainFigure({ look, design, done, asked, total, finished }: { look: VisionLook; design: VisionDesign; done: number; asked: number; total: number; finished: boolean }) {
  const tip = useTooltip();
  const clip = React.useId();
  const [over, setOver] = React.useState<number | null>(null);
  const tiled = look.views.length > 1;
  const scene = React.useMemo(() => {
    let first = 0;
    const views = look.views.map(({ tokens, pixels }) => {
      const at = placeOf(tokens.view, tiled);
      const n = tokens.view.side / design.patch;
      const s = at.size / n;
      let grid = "";
      for (let i = 0; i <= n; i++) grid += `M${at.x + i * s} ${at.y}v${at.size}M${at.x} ${at.y + i * s}h${at.size}`;
      const v = { at, tokens, pixels, first, count: tokens.across ** 2, grid, image: toImage(pixels, tokens.view.side) };
      first += v.count;
      return v;
    });
    // How much each token differs from the average patch, in four shades.
    const size = views.flatMap(({ tokens }) => Array.from({ length: tokens.across ** 2 }, (_, t) => Math.hypot(...tokens.values.subarray(t * tokens.width, (t + 1) * tokens.width))));
    const most = Math.max(...size);
    const shades = [0, 1, 2, 3].map((k) =>
      size.map((v, i) => (Math.min(3, Math.floor((v / most) * 4)) === k ? `M${TX + (i % COLS) * STEP} ${34 + Math.floor(i / COLS) * STEP}h${STEP - 1}v${STEP - 1}h${1 - STEP}z` : "")).join(""),
    );
    return { views, shades };
  }, [look, design.patch, tiled]);

  const now = Math.min(over ?? done - 1, total - 1);
  const view = scene.views.find((v) => now < v.first + v.count)!;
  const inside = now - view.first;
  const { across, width, values } = view.tokens;
  const s = view.at.size / across;
  const [nx, ny] = [view.at.x + (inside % across) * s, view.at.y + Math.floor(inside / across) * s];
  const numbers = values.subarray(inside * width, (inside + 1) * width);
  const px = view.tokens.view.side / across;
  const zoom = React.useMemo(() => {
    const out = new Float32Array(px * px);
    for (let y = 0; y < px; y++) for (let x = 0; x < px; x++) out[y * px + x] = view.pixels[(Math.floor(inside / across) * px + y) * view.tokens.view.side + (inside % across) * px + x]!;
    return toImage(out, px);
  }, [view, inside, across, px]);
  const [tx, ty] = [TX + (now % COLS) * STEP, 34 + Math.floor(now / COLS) * STEP];
  const zx = BIG + 24;
  const zy = 148;
  const peak = Math.max(0.5, ...numbers.map(Math.abs));
  const bar = 104 / width;
  const rows = Math.floor(done / COLS);
  const merged = design.merge !== "none";

  const pick = (e: React.PointerEvent<SVGElement>, find: (x: number, y: number) => number | null) => {
    const box = e.currentTarget.ownerSVGElement!.getBoundingClientRect();
    const i = find(((e.clientX - box.left) / box.width) * W, ((e.clientY - box.top) / box.height) * H);
    setOver(i);
    if (i === null) tip.hide();
    else tip.show(i < total ? `Token ${whole(i + 1)}: ${merged ? "4 patches, " : ""}${px} × ${px} pixels, ${width} numbers` : `Token ${whole(i + 1)}: “${QUESTION[i - total]!.trim()}”`)(e);
  };
  const leave = () => (setOver(null), tip.hide());

  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">
        From pixels to one row of tokens <span className="tag">calculated</span>
      </h2>
      <ul className="viz-legend">
        <li data-vl="picture">picture tokens, stronger if there is more to see</li>
        <li data-vl="text">tokens of your question</li>
      </ul>
      <svg className="vl-main" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`The picture is cut into ${whole(visionCost(design).patches)} patches and becomes ${whole(total)} tokens of ${width} numbers. The question has ${QUESTION.length}.`}>
        <text className="vl-label" x={0} y={10}>
          {tiled ? "4 tiles" : "The picture"}, {design.side} × {design.side} pixels
        </text>
        {scene.views.map((v) => {
          const n = v.tokens.across;
          const seen = Math.max(0, Math.min(v.count, done - v.first));
          const cell = v.at.size / n;
          const [r, c] = [Math.floor(seen / n), seen % n];
          return (
            <g key={v.first}>
              <image href={v.image} x={v.at.x} y={v.at.y} width={v.at.size} height={v.at.size} preserveAspectRatio="none" />
              <path className="vl-grid" d={v.grid} />
              {seen < v.count ? <path className="vl-veil" d={`M${v.at.x + c * cell} ${v.at.y + r * cell}H${v.at.x + v.at.size}V${v.at.y + v.at.size}H${v.at.x}V${v.at.y + (r + 1) * cell}H${v.at.x + c * cell}z`} /> : null}
              <rect className="vl-frame" x={v.at.x} y={v.at.y} width={v.at.size} height={v.at.size} />
              <rect
                className="vl-hit"
                x={v.at.x}
                y={v.at.y}
                width={v.at.size}
                height={v.at.size}
                onPointerMove={(e) => pick(e, (x, y) => v.first + Math.min(n - 1, Math.max(0, Math.floor((y - v.at.y) / cell))) * n + Math.min(n - 1, Math.max(0, Math.floor((x - v.at.x) / cell))))}
                onPointerLeave={leave}
              />
            </g>
          );
        })}
        <text className="vl-label" x={zx} y={10}>
          {scene.views.at(-1)!.tokens.view.overview ? "all of it, small" : ""}
        </text>
        <text className="vl-label" x={zx} y={zy - 8}>
          {merged ? "4 patches" : "one patch"}
        </text>
        <image href={zoom} x={zx} y={zy} width={104} height={104} preserveAspectRatio="none" />
        {merged ? <path className="vl-grid" style={{ strokeWidth: 1.4 }} d={`M${zx + 52} ${zy}v104M${zx} ${zy + 52}h104`} /> : null}
        <rect className="vl-now" x={zx} y={zy} width={104} height={104} />
        {[...numbers].map((v, k) => {
          const h = (Math.abs(v) / peak) * 21;
          return <rect key={k} className={v > 0 ? "vl-up" : "vl-down"} x={zx + k * bar} y={v > 0 ? 281 - h : 281} width={Math.max(bar - (bar > 2 ? 1 : 0.2), 0.6)} height={h} />;
        })}
        <text className="vl-small" x={zx} y={317}>
          {width} numbers
        </text>
        <rect className="vl-now" x={nx} y={ny} width={s} height={s} />
        <path className="vl-line" d={view.tokens.view.overview ? `M${nx + s / 2} ${ny + s}L${zx + 80} ${zy}` : `M${nx + s} ${ny + s / 2}L${zx} ${zy + 52}`} />
        <path className="vl-line" d={`M${zx + 104} 281L${tx} ${ty + 2.5}`} />

        <text className="vl-label" x={TX} y={10}>
          What the text model reads
        </text>
        <text className="vl-small" x={TX} y={25}>
          {whole(total)} + {QUESTION.length} tokens
        </text>
        <clipPath id={clip}>
          <path d={`M${TX} 34H${TX + COLS * STEP}V${34 + rows * STEP}H${TX}zM${TX} ${34 + rows * STEP}H${TX + (done % COLS) * STEP}v${STEP}H${TX}z`} />
        </clipPath>
        <g>
          {scene.shades.map((d, k) => (
            <path key={k} className="vl-slot" d={d} />
          ))}
        </g>
        <g clipPath={`url(#${clip})`}>
          {scene.shades.map((d, k) => (
            <path key={k} className="vl-token" d={d} opacity={0.3 + 0.23 * k} />
          ))}
        </g>
        {QUESTION.map((_, q) => (
          <rect key={q} className={finished || q < asked ? "vl-text" : "vl-slot"} x={TX + ((total + q) % COLS) * STEP} y={34 + Math.floor((total + q) / COLS) * STEP} width={STEP - 1} height={STEP - 1} />
        ))}
        <rect className="vl-now" x={tx - 1.5} y={ty - 1.5} width={STEP + 2} height={STEP + 2} />
        <rect
          className="vl-hit"
          x={TX}
          y={34}
          width={COLS * STEP}
          height={H - 34}
          onPointerMove={(e) =>
            pick(e, (x, y) => {
              const i = Math.floor((y - 34) / STEP) * COLS + Math.min(COLS - 1, Math.floor((x - TX) / STEP));
              return i >= 0 && i < total + QUESTION.length ? i : null;
            })
          }
          onPointerLeave={leave}
        />
      </svg>
      <p className="viz-axis-text">Point at a patch or a token to see where it comes from.</p>
      {tip.node}
    </div>
  );
}

/* ── What is left ────────────────────────────────────────────────────── */

function BackFigure({ look, design }: { look: VisionLook; design: VisionDesign }) {
  const tiled = look.views.length > 1;
  const images = React.useMemo(() => look.views.map(({ back, tokens }) => ({ at: placeOf(tokens.view, tiled), image: toImage(back, tokens.view.side), small: tokens.view.overview })), [look, tiled]);
  return (
    <div className="viz-figure">
      <h2 className="viz-figure-title">Drawn again from the tokens</h2>
      <svg className="vl-back" viewBox={`0 12 ${BIG + 130} 300`} role="img" aria-label="The picture as well as it can be drawn from the numbers in the tokens">
        {images.map(({ at, image }) => (
          <image key={`${at.x} ${at.y}`} href={image} x={at.x} y={at.y} width={at.size} height={at.size} preserveAspectRatio="none" />
        ))}
        {images.some((i) => i.small) ? null : (
          <text className="vl-small" x={BIG + 24} y={30}>
            no small copy
          </text>
        )}
      </svg>
      <p className="viz-axis-text vl-note">{design.merge === "average" ? "Four neighbours share one average, so they all look the same." : "What is blurred here, no text model can bring back."}</p>
    </div>
  );
}

function ReadFigure({ look, read }: { look: VisionLook; read: { readonly print: readonly number[]; readonly gate: readonly [number, number] } | null }) {
  const { gate, print } = look.pass;
  const right = read ? print.filter((d, i) => d === read.print[i]).length : 0;
  return (
    <div className="viz-figure">
      <h2 className="viz-figure-title">
        What can be read from them <span className="tag">measured</span>
      </h2>
      <svg className={read ? undefined : "vl-wait"} viewBox={`0 12 ${BIG + 130} 300`} role="img" aria-label={read ? `Gate ${read.gate.join("")}, true is ${gate.join("")}. ${right} of 80 small digits are right.` : "Working"}>
        <text className="vl-small" x={20} y={40}>
          gate
        </text>
        {gate.map((d, i) => (
          <text key={i} className="vl-gate" data-wrong={read && read.gate[i] !== d ? "" : undefined} x={20 + i * 52} y={106}>
            {read ? read.gate[i] : "·"}
          </text>
        ))}
        <text className="vl-small" x={150} y={104}>
          {read ? `it is ${gate.join("")}` : ""}
        </text>
        <text className="vl-small" x={20} y={150}>
          small print{read ? `: ${right} of 80 right` : ""}
        </text>
        {print.map((d, i) => (
          <text key={i} className="vl-digit" data-wrong={read && read.print[i] !== d ? "" : undefined} x={20 + (i % 20) * 19} y={176 + Math.floor(i / 20) * 30}>
            {read ? read.print[i] : "·"}
          </text>
        ))}
        {print.map((d, i) =>
          read && read.print[i] !== d ? (
            <text key={i} className="vl-small" x={21 + (i % 20) * 19} y={188 + Math.floor(i / 20) * 30}>
              {d}
            </text>
          ) : null,
        )}
      </svg>
      <p className="viz-axis-text vl-note">Orange is wrong, with the true digit below it.</p>
    </div>
  );
}

/* ── What it costs ───────────────────────────────────────────────────── */

function GrowthFigure({ design }: { design: VisionDesign }) {
  const tip = useTooltip();
  const [w, h] = [420, 230];
  const M = { left: 48, right: 74, top: 14, bottom: 40 };
  const sides: Side[] = [64, 96, 192];
  const tokens = (patch: Patch, side: Side) => visionCost({ ...design, patch, side }).tokens;
  const most = Math.max(...([4, 8, 16] as Patch[]).map((p) => tokens(p, 192)));
  const top = most > 1000 ? 3000 : 800;
  const x = (side: number) => M.left + ((side - 0) / PICTURE) * (w - M.left - M.right);
  const y = (n: number) => h - M.bottom - (n / top) * (h - M.top - M.bottom);
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">Sharper picture, more tokens</h2>
      <svg viewBox={`0 0 ${w} ${h}`} role="img" aria-label="Tokens against the side of the picture, for three sizes of patch">
        {[0, top / 2, top].map((n) => (
          <g key={n}>
            <line className="chart-grid" x1={M.left} x2={w - M.right} y1={y(n)} y2={y(n)} />
            <text className="chart-tick" x={M.left - 7} y={y(n) + 4} textAnchor="end">
              {whole(n)}
            </text>
          </g>
        ))}
        {sides.map((v) => (
          <text key={v} className="chart-tick" x={x(v)} y={h - M.bottom + 17} textAnchor="middle">
            {v}
          </text>
        ))}
        <text className="chart-tick" x={x(96)} y={h - 5} textAnchor="middle">
          pixels a side
        </text>
        {([4, 8, 16] as Patch[]).map((patch) => {
          // Without tiles, it is a square law all the way. An overview adds its part at 192.
          const curve = Array.from({ length: 41 }, (_, i) => 64 + (i / 40) * 128).map((v) => `${x(v)} ${y(((v / patch) ** 2 / (design.merge === "none" ? 1 : 4)))}`);
          const last = tokens(patch, 192);
          return (
            <g key={patch} className="vl-way" data-on={patch === design.patch ? "" : undefined}>
              <path className="vl-curve" d={`M${curve.join("L")}`} />
              {sides.map((side) => (
                <circle key={side} className="vl-point" cx={x(side)} cy={y(tokens(patch, side))} r={4} onPointerMove={tip.show(`${side} pixels, patch ${patch}: ${whole(tokens(patch, side))} tokens`)} onPointerLeave={tip.hide} />
              ))}
              <text className="chart-tick" x={x(192) + 12} y={y(last) + (patch === 16 ? 5 : patch === 8 ? 0 : 4)}>
                patch {patch}
              </text>
            </g>
          );
        })}
        <circle className="vl-you" cx={x(design.side)} cy={y(tokens(design.patch, design.side))} r={8} />
      </svg>
      <p className="viz-axis-text vl-note">The ring is yours.{design.views === "both" ? " Points above a curve include the small copy." : ""}</p>
      {tip.node}
    </div>
  );
}

function PairsFigure({ design }: { design: VisionDesign }) {
  const single = design.side <= TILE;
  const all = (Object.keys(VIEWS) as Views[]).map((views) => ({ views, pairs: visionCost({ ...design, views }).pairs, count: viewsOf({ ...design, views }).length }));
  const most = Math.max(...all.map((a) => a.pairs));
  return (
    <div className="viz-figure">
      <h2 className="viz-figure-title">Who looks at whom, in the encoder</h2>
      <dl className="vl-costs">
        {all.map((a) => (
          <div key={a.views} data-on={a.views === (single ? "whole" : design.views) ? "" : undefined}>
            <dt>
              {VIEWS[a.views][0]}, {a.count} view{a.count > 1 ? "s" : ""}
            </dt>
            <dd>{whole(a.pairs)} pairs</dd>
            <span className="prob-track">
              <span className="vl-bar" style={{ width: `${(a.pairs / most) * 100}%` }} />
            </span>
          </div>
        ))}
      </dl>
      <p className="viz-axis-text vl-note">{single ? "This picture is no larger than a tile, so nothing changes." : "Each patch looks at all patches of its own view, in every layer. Merging comes later and does not help here."}</p>
    </div>
  );
}
