import * as React from "react";
import { nounBefore, pairScores, positionArrow, positionReport, positionScore, positionSpeeds, ROPE, ropeSpeeds, type PositionDesign, type PositionMethod, type RopeStretch } from "@glassbox/inference-core";
import { Segmented, Slider } from "../components/controls";
import { Lesson, type LessonStep } from "../components/Lesson";
import { useTooltip } from "../components/Tooltip";
import { PlayerBar, useEased, usePlayer } from "../components/motion";
import { VisualizerPage } from "../components/VisualizerPage";
import { EXERCISES } from "../practice-files";
import { ROPE_STAGE } from "../study/rope";
import { go } from "../study/route";
import "./viz.css";
import "./rope.css";

const PLAY_SECONDS = 14;
const START: PositionDesign = { method: "rope", base: 10_000, stretch: "none" };
const BASES = [10, 100, 1000, 10_000, 100_000, 1_000_000];
const TURN = 2 * Math.PI;
const n = (x: number) => x.toLocaleString("en-US");
const signed = (x: number, digits = 2) => `${x < -0.5 * 10 ** -digits ? "−" : ""}${Math.abs(x).toFixed(digits)}`;
const same = (a: object, b: object) => JSON.stringify(a) === JSON.stringify(b);
const turns = (x: number) => (x >= 1 ? `${n(Number(x.toFixed(x < 10 ? 1 : 0)))} turns` : `${Math.round(x * 360)}°`);

/** Which word walks while the clock runs, and how the line of places is drawn. */
type Walk = "near" | "far" | "both";
const NEAR = 24;
const BOTH = 64;
const MOST_GAP = 12;
/** On the long line, the first step gets a share of its own; after that every factor of ten is equally wide. */
const FIRST = 0.07;

/** Share of the line (0 to 1) ⇄ places. */
function toPlace(walk: Walk, f: number): number {
  if (walk !== "far") return f * (walk === "near" ? NEAR : BOTH);
  return f <= FIRST ? f / FIRST : ROPE.reads ** ((f - FIRST) / (1 - FIRST));
}
function toShare(walk: Walk, place: number): number {
  if (walk !== "far") return place / (walk === "near" ? NEAR : BOTH);
  return place <= 1 ? place * FIRST : FIRST + (Math.log(place) / Math.log(ROPE.reads)) * (1 - FIRST);
}

const W = 764;
const M = { left: 46, right: 20 };

export function RopePage({ tab }: { tab: string | null }) {
  const player = usePlayer(PLAY_SECONDS);
  const [design, setDesign] = React.useState<PositionDesign>(START);
  const [walk, setWalk] = React.useState<Walk>("near");
  const [gap, setGap] = React.useState(3);
  // A changed setting is compared at the end of the walk; examples and new walks are played.
  const change = (patch: Partial<PositionDesign>) => (player.finish(), setDesign((d) => ({ ...d, ...patch })));
  const start = (next: Walk) => (setWalk(next), player.show(0, 1));
  const preset = (label: string, next: Walk, patch: Partial<PositionDesign>) => {
    const goal = { ...START, ...patch };
    return { label, run: () => (setDesign(goal), setGap(3), start(next)), on: walk === next && same(design, goal) && (next !== "both" || gap === 3) };
  };

  const speeds = React.useMemo(() => positionSpeeds(design), [design]);
  const report = React.useMemo(() => positionReport(design), [design]);
  const place = toPlace(walk, player.t);
  // Hands turn smoothly, but words only stand on whole places, so numbers are read there.
  const [a, b] = walk === "both" ? [place, place + gap] : [0, place];
  const score = positionScore(design.method, speeds, Math.round(a), Math.round(b));
  const nextPlace = toPlace(walk, Math.min(1, player.t + 1 / 60 / PLAY_SECONDS));
  const pace = player.playing ? nextPlace - place : 0;

  const goals = [
    { text: "one step lowers the score by 0.05 or more", now: signed(report.step, 3), ok: report.step >= 0.05 },
    { text: "the score depends on distance alone", now: report.drift < 1e-9 ? (report.step > 0 ? "yes" : "not even that") : `drifts by ${signed(report.drift)}`, ok: report.drift < 1e-9 && report.step > 0 },
    { text: "no hand meets a new angle", now: design.method === "none" ? "no hands" : report.unseen ? `${report.unseen} do` : "none does", ok: design.method !== "none" && report.unseen === 0 },
    { text: "the slowest hand never goes all the way round", now: turns(report.slowestTurns), ok: design.method !== "none" && report.slowestTurns < 1 },
    { text: "but it turns at least 30°, so it says something", now: turns(report.slowestTurns), ok: report.slowestTurns * 360 >= 30 },
  ];

  const steps: LessonStep[] = [
    {
      title: "Attention cannot count",
      body: (
        <>
          <p>
            Attention compares each word with every other word. Nothing in that sum says <b>where</b> a word stands, so “dog bites man” and “man bites dog” look the same.
          </p>
          <p>
            <b>RoPE</b> (rotary position embedding) turns the numbers of a word by an angle that depends on its place. Now a head can ask for “a noun, one place back”.
          </p>
        </>
      ),
      tries: [preset("No positions", "near", { method: "none" }), preset("RoPE", "near", {})],
      watch: "Who bites? Without positions it is 50% dog and 50% man, in both sentences. With RoPE the noun in front gets 92%.",
    },
    {
      title: "Every pair of numbers is a clock hand",
      body: (
        <>
          <p>Take the numbers of a word two at a time. Each pair is a hand on its own dial. Moving one place turns the first hand by 57°, the next by 18°, then 6°, and so on.</p>
          <p>
            The score is the average of how well the two hands agree on each dial: 1 when they point the same way, −1 when they are opposite.
          </p>
        </>
      ),
      tries: [preset("Walk away", "near", {})],
      watch: "The same word scores 1.00 in the same place, 0.94 one place away and 0.46 ten places away.",
    },
    {
      title: "Only the distance counts",
      body: (
        <>
          <p>Now both words walk, always three places apart. Both hands on a dial turn, but by the same angle, so the gap between them stays. That is why a pattern learned at the start of a text also works in the middle.</p>
          <p>
            The first transformers <b>added</b> a position arrow to the word instead. The two get mixed, and the score changes with the place.
          </p>
        </>
      ),
      tries: [preset("Added", "both", { method: "added" }), preset("RoPE", "both", {})],
      watch: "Same words, same distance. Added positions drift by 0.26 along the way. RoPE stays at 0.69 everywhere.",
    },
    {
      title: "Fast hands see near, slow hands see far",
      body: (
        <>
          <p>
            Fast hands separate neighbours, but far away they have gone round so often that they say nothing. Slow hands hardly notice a neighbour, yet still know 100 places from 1,000.
          </p>
          <p>
            The <b>base</b> sets how slow the slowest is. With base 10, all hands are fast and come round again. With a million, the last two barely move in a text this long.
          </p>
        </>
      ),
      tries: [preset("Base 10", "far", { base: 10 }), preset("Base 10,000", "far", {}), preset("Base 1,000,000", "far", { base: 1_000_000 })],
      watch: "With base 10, some word over 100 places away scores 0.84, about as close as a neighbour. With 10,000, the slowest hand turns only 148° in the whole text.",
    },
    {
      title: "Longer than anything it has read",
      body: (
        <>
          <p>
            This model trained on texts of {n(ROPE.trained)} words. Now it gets {n(ROPE.reads)}. Two slow hands reach angles that never came up in training (red), and the model has no idea what they mean.
          </p>
          <p>
            Slowing <b>all</b> hands by 4 keeps them at known angles, but makes neighbours hard to tell apart. Slowing <b>only the slow ones</b> fixes the angles and leaves neighbours alone. Llama 3.1 does this too.
          </p>
        </>
      ),
      tries: [preset("As trained", "far", {}), preset("Slow all", "far", { stretch: "all" }), preset("Only slow ones", "far", { stretch: "slow" })],
      watch: "One step lowers the score by 0.064, but by only 0.004 when all hands are slowed: “who bites?” drops from 92% to 55%. Slowing only the slow ones keeps 92%.",
    },
  ];

  return (
    <VisualizerPage
      route="position-encoding"
      tab={tab}
      name="Position encoding (RoPE)"
      title="Turn a word, and it knows its place."
      lede="Attention alone cannot tell the first word from the last. Move two words apart, watch their clock hands turn, and see how a model reads distance."
      code={{
        title: "Rotary positions in plain Python",
        body: (
          <>
            <code>speeds</code> gives every pair its pace, <code>turn</code> rotates a vector, <code>score</code> compares two turned words, <code>KeyCache</code> keeps positions right while text is generated, and{" "}
            <code>stretch</code> prepares for longer texts. This is the reference answer to the exercise in the Practice tab, so try that first if you want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.positionEncoding}
      questions={ROPE_STAGE.questions}
      compute={ROPE_STAGE.compute}
    >
      {(learning) => (
        <>
          <div className="lab" data-learning={learning ? "" : undefined}>
            <aside className="panel controls" aria-label="Positions and walk">
              <Segmented<PositionMethod>
                label="Positions are"
                value={design.method}
                options={[
                  { value: "none", label: "Left out" },
                  { value: "added", label: "Added" },
                  { value: "rope", label: "Turned" },
                ]}
                onChange={(method) => change({ method })}
              />
              <div className="ctl" role="group" aria-label="What walks">
                <div className="ctl-head">
                  <span>What walks</span>
                </div>
                <div className="tries">
                  {(
                    [
                      ["near", `One word, ${NEAR} places`],
                      ["far", `One word, ${n(ROPE.reads)} places`],
                      ["both", "Both words"],
                    ] as const
                  ).map(([value, label]) => (
                    <button key={value} type="button" className="try" aria-pressed={walk === value} onClick={() => start(value)}>
                      {label}
                    </button>
                  ))}
                </div>
              </div>
              <Slider label="Distance when both walk" value={gap} min={0} max={MOST_GAP} display={`${gap} ${gap === 1 ? "place" : "places"}`} onChange={(v) => (setGap(v), setWalk("both"), player.finish())} />
              <Slider label="Base" value={BASES.indexOf(design.base)} min={0} max={BASES.length - 1} display={n(design.base)} hint="Larger means slower hands. The first always turns 57° per place." onChange={(i) => change({ base: BASES[i]! })} />
              <Segmented<RopeStretch>
                label={`To read ${ROPE.reads / ROPE.trained}× longer texts, slow down`}
                value={design.stretch}
                options={[
                  { value: "none", label: "Nothing" },
                  { value: "all", label: "All hands" },
                  { value: "slow", label: "Slow ones" },
                ].map((o) => ({ ...o, value: o.value as RopeStretch, disabled: design.method === "none" }))}
                onChange={(stretch) => change({ stretch })}
              />
              <div className="tries">
                <button type="button" className="try" onClick={() => (setDesign(START), setGap(3), start("near"))}>
                  Reset
                </button>
              </div>
            </aside>

            <section className="viz-main" aria-label="Two words and their positions">
              <PlayerBar player={player} label={walk === "both" ? "Walk both words" : "Walk one word away"}>
                {walk === "both" ? (
                  <>
                    Places <b>{Math.round(a)}</b> and <b>{Math.round(b)}</b>
                  </>
                ) : (
                  <>
                    <b>{n(Math.round(b))}</b> {Math.round(b) === 1 ? "place" : "places"} apart
                  </>
                )}{" "}
                · score <b>{signed(score)}</b>
              </PlayerBar>
              <Dials design={design} speeds={speeds} walk={walk} a={a} b={b} pace={pace} />
              <ScoreChart design={design} speeds={speeds} walk={walk} gap={gap} t={player.t} onPick={player.seek} />
              <dl className="viz-stats">
                <div>
                  <dt>Score now</dt>
                  <dd>
                    {signed(score)}
                    <small>1 is a perfect match</small>
                  </dd>
                </div>
                <div data-status={report.step < 0.02 ? "bad" : undefined}>
                  <dt>One step away</dt>
                  <dd>
                    {report.step ? `−${report.step.toFixed(3)}` : "no change"}
                    <small>what a neighbour loses</small>
                  </dd>
                </div>
                <div>
                  <dt>Slowest hand</dt>
                  <dd>
                    {turns(report.slowestTurns)}
                    <small>over {n(ROPE.reads)} places</small>
                  </dd>
                </div>
                <div data-status={report.unseen ? "bad" : undefined}>
                  <dt>At new angles</dt>
                  <dd>
                    {report.unseen} of {ROPE.pairs} hands
                    <small>never seen in training</small>
                  </dd>
                </div>
              </dl>
              <Sentences design={design} />
            </section>

            {learning ? <Lesson label="Lesson: position encoding" steps={steps} onClose={() => go("position-encoding")} /> : null}
          </div>
          <div className="below">
            <section className="panel" aria-labelledby="rope-goals">
              <h2 id="rope-goals">
                Read a {n(ROPE.reads)}-word text: {goals.filter((g) => g.ok).length} of {goals.length} goals met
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
              <p className="viz-axis-text">The model trained on {n(ROPE.trained)} words. Two different bases can meet all five goals. Which ones, and what goes wrong on either side of them?</p>
            </section>
            <section className="panel" aria-labelledby="rope-paper">
              <h2 id="rope-paper">
                Work it out on paper <span className="tag">calculated</span>
              </h2>
              <dl className="viz-facts">
                <dt>hand k</dt>
                <dd>
                  turns base<sup>−(k−1)/{ROPE.pairs}</sup> radians per place
                </dd>
                <dt>hand 1</dt>
                <dd>1 radian is 57°, so it comes round every {TURN.toFixed(1)} places</dd>
                <dt>hand {ROPE.pairs}</dt>
                <dd>
                  {n(design.base)}
                  <sup>−{ROPE.pairs - 1}/{ROPE.pairs}</sup> = {ropeSpeeds(ROPE.pairs, design.base).at(-1)!.toPrecision(2)}, so it comes round every <b>{n(Math.round(TURN / ropeSpeeds(ROPE.pairs, design.base).at(-1)!))} places</b>
                </dd>
                <dt>why it works</dt>
                <dd>two hands at angles a·w and b·w agree by cos((a − b)·w): a and b appear only as a difference</dd>
                <dt>real size</dt>
                <dd>Llama 3.1 has 64 hands per head and base 500,000. To go beyond {n(8192)} tokens it slows its slow hands by 8, with a smooth change between slow and fast</dd>
                <dt>simplified</dt>
                <dd>{ROPE.pairs} hands, the same word twice, and one word per token. In a real model each hand also has a length and a starting angle that depend on the word.</dd>
              </dl>
            </section>
          </div>
        </>
      )}
    </VisualizerPage>
  );
}

const shareX = (f: number, walk: Walk) => M.left + f * (W - M.left - M.right) * (walk === "both" ? BOTH / (BOTH + MOST_GAP) : 1);

/* ── The two words on a line, and a dial for every pair ──────────────── */

const RADIUS = 34;
/** A point on a dial: angle 0 is straight up, and angles grow clockwise. */
const onDial = (cx: number, cy: number, r: number, angle: number) => [cx + r * Math.sin(angle), cy - r * Math.cos(angle)] as const;
function arc(cx: number, cy: number, r: number, from: number, to: number): string {
  const end = Math.min(to, from + TURN - 1e-3);
  const [p, q] = [onDial(cx, cy, r, from), onDial(cx, cy, r, end)];
  return `M${p[0].toFixed(2)} ${p[1].toFixed(2)} A${r} ${r} 0 ${end - from > Math.PI ? 1 : 0} 1 ${q[0].toFixed(2)} ${q[1].toFixed(2)}`;
}

function Dials({ design, speeds, walk, a, b, pace }: { design: PositionDesign; speeds: readonly number[]; walk: Walk; a: number; b: number; pace: number }) {
  const tip = useTooltip();
  const pitch = W / ROPE.pairs;
  const cy = 128;
  const parts = pairScores(design.method, speeds, Math.round(a), Math.round(b));
  const trained = ropeSpeeds(ROPE.pairs, design.base);
  const turning = design.method !== "none";
  const words = [
    { word: "a", name: "cat", at: a, y: 18 },
    { word: "b", name: "cat", at: b, y: 48 },
  ];
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">
        The same word, twice <span className="tag">calculated</span>
      </h2>
      <svg viewBox={`0 0 ${W} 212`} role="group" aria-label={`The word cat at places ${Math.round(a)} and ${Math.round(b)}. ${parts.map((x, i) => `Hand ${i + 1} agrees ${signed(x)}`).join(", ")}.`}>
        {words.map((w) => {
          const x = shareX(toShare(walk, w.at), walk);
          const left = x > W * 0.7;
          return (
            <g key={w.word}>
              <path className="chart-grid" d={`M${M.left} ${w.y} H${W - M.right}`} />
              <rect className="rope-place" data-word={w.word} x={x - 7} y={w.y - 7} width={14} height={14} />
              <text className="ah-note" x={x + (left ? -14 : 14)} y={w.y - 5} textAnchor={left ? "end" : "start"}>
                {w.name}, place {n(Math.round(w.at))}
              </text>
            </g>
          );
        })}
        {speeds.map((w, i) => {
          const cx = pitch * (i + 0.5);
          const spinning = turning && w * pace > 0.8;
          const reach = design.method === "added" ? RADIUS / 2 : RADIUS;
          const tipOf = (at: number) => {
            const [up, across] = positionArrow(design.method, w, at);
            return [cx + across * reach, cy - up * reach] as const;
          };
          const [p, q] = [tipOf(a), tipOf(b)];
          const seen = trained[i]! * ROPE.trained;
          const reached = w * ROPE.reads;
          const between = (((b - a) * w) % TURN + TURN) % TURN;
          const period = TURN / w;
          const text = turning ? `Hand ${i + 1} turns ${((w * 360) / TURN).toPrecision(2)}° per place. ${walk === "far" ? `In training it turned ${turns(seen / TURN)} in all; now it reaches ${turns(reached / TURN)}.` : `The two hands agree ${signed(parts[i]!)}.`}` : "Without positions, both hands always point the same way.";
          return (
            <g key={i} onPointerMove={tip.show(text)} onPointerLeave={tip.hide}>
              <circle className="rope-dial" cx={cx} cy={cy} r={RADIUS} />
              {spinning ? <circle className="rope-spin" cx={cx} cy={cy} r={RADIUS - 3} /> : null}
              {design.method === "rope" && !spinning && between > 0.01 ? <path className="rope-gap" d={`${arc(cx, cy, RADIUS * 0.55, a * w, a * w + between)} L${cx} ${cy} Z`} /> : null}
              {walk === "far" && turning ? (
                <>
                  <path className="rope-ring" d={arc(cx, cy, RADIUS + 5, 0, Math.min(TURN, seen, reached))} />
                  {seen < TURN && reached > seen + 1e-6 ? <path className="rope-ring" data-new="" d={arc(cx, cy, RADIUS + 5, seen, Math.min(TURN, reached))} /> : null}
                </>
              ) : null}
              <line className="rope-hand" x1={cx} y1={cy} x2={p[0]} y2={p[1]} />
              {spinning ? null : <line className="rope-hand" data-word="b" x1={cx} y1={cy} x2={q[0]} y2={q[1]} />}
              <text className="rope-number" x={cx} y={cy + RADIUS + 24} textAnchor="middle">
                {signed(parts[i]!)}
              </text>
              <text className="chart-tick" x={cx} y={cy + RADIUS + 41} textAnchor="middle">
                {turning ? `${period < 100 ? period.toFixed(0) : period < 1e6 ? n(Math.round(period)) : `${(period / 1e6).toFixed(1)}M`} / turn` : "still"}
              </text>
            </g>
          );
        })}
      </svg>
      <ul className="viz-legend rope-legend">
        <li data-key="weights">First word</li>
        <li data-key="kv">Second word{pace && walk === "far" ? " (a filled dial spins too fast to see)" : ""}</li>
        {walk === "far" && turning ? (
          <>
            <li data-rope="seen">angles seen in training</li>
            <li data-rope="new">new angles</li>
          </>
        ) : null}
      </ul>
      <p className="viz-axis-text" data-steady="">
        {design.method === "none"
          ? "Nothing turns, so every place looks the same."
          : design.method === "added"
            ? "Each hand is the word (straight up) plus a position arrow that turns. The number is what that pair adds to the score. The score is their average."
            : "The number is how well the two hands agree. The score is their average. Below it: how many places the hand needs for a full turn."}
      </p>
      {tip.node}
    </div>
  );
}

/* ── The score along the whole walk ──────────────────────────────────── */

function ScoreChart({ design, speeds, walk, gap, t, onPick }: { design: PositionDesign; speeds: readonly number[]; walk: Walk; gap: number; t: number; onPick: (t: number) => void }) {
  const tip = useTooltip();
  const H = 206;
  const [top, bottom] = [14, 34];
  const LOW = -1;
  const y = (v: number) => H - bottom - ((v - LOW) / (1 - LOW)) * (H - top - bottom);
  const x = (place: number) => shareX(toShare(walk, place), walk);
  const last = walk === "near" ? NEAR : walk === "far" ? ROPE.reads : BOTH;
  const at = React.useCallback((p: number) => (walk === "both" ? positionScore(design.method, speeds, p, p + gap) : positionScore(design.method, speeds, 0, p)), [design.method, speeds, walk, gap]);
  const points = React.useMemo(() => {
    // Many places can share one pixel on the long line: keep the lowest and highest of each.
    const columns = new Map<number, { low: number; high: number }>();
    for (let p = 0; p <= last; p++) {
      const [v, column] = [at(p), Math.round(x(p) * 2) / 2];
      const c = columns.get(column);
      columns.set(column, c ? { low: Math.min(c.low, v), high: Math.max(c.high, v) } : { low: v, high: v });
    }
    return [...columns].flatMap(([cx, c]) => (c.low === c.high ? [[cx, c.low] as const] : [[cx, c.low] as const, [cx, c.high] as const]));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [at, last, walk]);
  const path = points.map(([px, v], i) => `${i ? "L" : "M"}${px.toFixed(1)} ${y(v).toFixed(1)}`).join(" ");
  const here = Math.min(last, toPlace(walk, t));
  const [whole, part] = [Math.floor(here), here % 1];
  const level = part ? at(whole) * (1 - part) + at(whole + 1) * part : at(whole);
  const ticks = walk === "near" ? [0, 4, 8, 12, 16, 20, 24] : walk === "far" ? [0, 1, 10, 100, 1000, ROPE.reads] : [0, 16, 32, 48, 64];
  const right = shareX(1, walk);
  const share = (e: React.PointerEvent | React.MouseEvent) => {
    const box = e.currentTarget.getBoundingClientRect();
    return Math.min(1, Math.max(0, (e.clientX - box.left) / box.width));
  };
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">{walk === "both" ? `The score as both words walk, ${gap} apart` : "The score as the words move apart"}</h2>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Score along the walk. It starts at ${signed(at(0))} and ends at ${signed(at(last))}.`}>
        {[-1, -0.5, 0, 0.5, 1].map((v) => (
          <g key={v}>
            <path className="chart-grid" d={`M${M.left} ${y(v)} H${W - M.right}`} />
            <text className="chart-tick" x={M.left - 8} y={y(v) + 4} textAnchor="end">
              {v < 0 ? `−${-v}` : v}
            </text>
          </g>
        ))}
        {ticks.map((p) => (
          <text key={p} className="chart-tick" x={x(p)} y={H - bottom + 17} textAnchor={p === last && walk !== "both" ? "end" : "middle"}>
            {n(p)}
          </text>
        ))}
        <text className="chart-tick" x={W - M.right} y={H - 3} textAnchor="end">
          {walk === "both" ? "place of the first word" : `places apart${walk === "far" ? ", each factor of ten equally wide" : ""}`}
        </text>
        {walk === "far" ? (
          <>
            <path className="chart-ref" d={`M${x(ROPE.trained)} ${top} V${H - bottom}`} />
            <text className="chart-ref-text" x={x(ROPE.trained) - 6} y={top + 8} textAnchor="end">
              training ended at {n(ROPE.trained)}
            </text>
          </>
        ) : null}
        <path className="rope-curve-rest" d={path} />
        <clipPath id="rope-past">
          <rect x={0} y={0} width={x(here)} height={H} />
        </clipPath>
        <path className="chart-line" data-series="1" clipPath="url(#rope-past)" d={path} />
        <circle className="chart-dot" data-series="1" cx={x(here)} cy={y(level)} r={5} />
        <rect
          className="chart-hit"
          x={M.left}
          y={top}
          width={right - M.left}
          height={H - top - bottom}
          onPointerMove={(e) => {
            const p = Math.round(toPlace(walk, share(e)));
            tip.show(walk === "both" ? `Places ${p} and ${p + gap}: score ${signed(at(p))}` : `${n(p)} ${p === 1 ? "place" : "places"} apart: score ${signed(at(p))}`)(e);
          }}
          onPointerLeave={tip.hide}
          onClick={(e) => onPick(share(e))}
        />
      </svg>
      {tip.node}
    </div>
  );
}

/* ── What it means for a sentence ────────────────────────────────────── */

function Sentences({ design }: { design: PositionDesign }) {
  const [before, after] = useEased(nounBefore(design)) as [number, number];
  const X = [58, 178, 298];
  return (
    <div className="viz-figure">
      <h2 className="viz-figure-title">
        Who bites? <span className="tag">calculated</span>
      </h2>
      <svg viewBox={`0 0 ${W} 118`} role="img" aria-label={`A head at the word bites looks for a noun one place back. In dog bites man it gives dog ${Math.round(before * 100)}% and man ${Math.round(after * 100)}%. In man bites dog it gives man ${Math.round(before * 100)}% and dog ${Math.round(after * 100)}%.`}>
        {[
          ["dog", "bites", "man"],
          ["man", "bites", "dog"],
        ].map((words, s) => (
          <g key={s} transform={`translate(${s * 400} 0)`}>
            {[
              { to: 0, share: before },
              { to: 2, share: after },
            ].map(({ to, share }) => (
              <path key={to} className="viz-arc" style={{ transition: "none" }} d={`M${X[1]! + (to - 1) * 8} 56 C${X[1]! + (to - 1) * 16} 10 ${X[to]!} 10 ${X[to]!} 56`} strokeWidth={0.6 + share * 7} opacity={0.25 + share * 0.75} />
            ))}
            {words.map((word, i) => (
              <g key={i} className="viz-token" style={{ cursor: "default" }} data-on={i === 1 ? "" : undefined}>
                <rect x={X[i]! - 46} y={56} width={92} height={32} />
                <text x={X[i]!} y={76} textAnchor="middle">
                  {word}
                </text>
              </g>
            ))}
            {[0, 2].map((i) => (
              <text key={i} className="rope-number" x={X[i]!} y={108} textAnchor="middle">
                {Math.round((i ? after : before) * 100)}%
              </text>
            ))}
          </g>
        ))}
      </svg>
      <p className="viz-axis-text" data-steady="">
        A head at “bites” looks for a noun one place back. The number is how much of its attention each noun gets.
      </p>
    </div>
  );
}
