import * as React from "react";
import {
  answersFrom,
  ATTENTION_NUMBERS,
  bestReadout,
  FACT_VALUES,
  factPlaces,
  judgeState,
  numbersKept,
  parallelRounds,
  readText,
  realStateMiB,
  sampleTokens,
  scoreState,
  seededRandom,
  stateCells,
  tokenStretch,
  tokenTrace,
  type StateDesign,
  type StateScore,
  type StateText,
} from "@glassbox/inference-core";
import { Segmented, Slider } from "../components/controls";
import { Lesson, type LessonStep } from "../components/Lesson";
import { useEased, PlayerBar, usePlayer } from "../components/motion";
import { useTooltip } from "../components/Tooltip";
import { VisualizerPage } from "../components/VisualizerPage";
import { EXERCISES } from "../practice-files";
import { go } from "../study/route";
import { STATE_SPACE_STAGE } from "../study/state-space";
import "./viz.css";
import "./state-space.css";

type View = StateDesign & StateText;
const OPEN: View = { cells: 16, slowest: 8, speeds: "same", choosy: 0, attention: false, length: 64, facts: 4 };
const LESSON: View = { ...OPEN, cells: 32, slowest: 64 };
const SPREAD: View = { ...LESSON, speeds: "spread" };
const CHOOSY: View = { ...SPREAD, choosy: 1 };
const SEED = 4;
const count = (n: number) => n.toLocaleString("en-US");
const percent = (v: number) => `${Math.round(v * 100)}%`;
/** Facts are capital letters, filler words small ones. */
const letter = (token: number) => String.fromCharCode(token < FACT_VALUES ? 65 + token : 97 + token - FACT_VALUES);
const same = (a: View, b: View) => (Object.keys(a) as (keyof View)[]).every((k) => a[k] === b[k]);

export function StateSpacePage({ tab }: { tab: string | null }) {
  const player = usePlayer(11);
  const [view, setView] = React.useState(OPEN);
  const [seed, setSeed] = React.useState(SEED);
  const [picked, setPicked] = React.useState<number | null>(null);
  const change = (patch: Partial<View>) => (player.finish(), setPicked(null), setView((v) => ({ ...v, ...patch })));

  const tokens = React.useMemo(() => sampleTokens(view, seededRandom(seed)), [view.length, view.facts, seed]);
  const places = React.useMemo(() => factPlaces(view), [view.length, view.facts]);
  const followed = picked ?? places[0]!;
  const states = React.useMemo(() => readText(tokens, view), [tokens, view]);
  const settled = React.useDeferredValue(view);
  const score = React.useMemo(() => scoreState(settled, settled), [settled]);
  const verdict = React.useMemo(() => judgeState(settled), [settled.cells, settled.slowest, settled.speeds, settled.choosy, settled.attention]);
  const read = React.useMemo(() => (view.attention ? [...places, view.length - 1].map((t) => tokens[t]!) : answersFrom(states.at(-1)!, bestReadout(view, view))), [states, view, tokens, places]);

  const at = player.t * view.length;
  const done = Math.floor(at);
  const rounds = Math.log2(view.length);
  const kept = numbersKept(view.length, view);

  const preset = (label: string, v: View) => ({
    label,
    run: () => (setView(v), setSeed(SEED), setPicked(null), player.show(0, 1)),
    on: same(view, v) && seed === SEED,
  });

  const goals = [
    { text: "86% of the facts can be read at the end", now: percent(verdict.facts), ok: verdict.facts >= 0.86 },
    { text: "the oldest fact in 80% of the texts", now: percent(verdict.oldest), ok: verdict.oldest >= 0.8 },
    { text: "the last word in 90%, although it is filler", now: percent(verdict.lastWord), ok: verdict.lastWord >= 0.9 },
    { text: "at most 64 numbers to keep", now: count(verdict.kept), ok: verdict.kept <= 64 },
  ];

  const steps: LessonStep[] = [
    {
      title: "One state for everything",
      body: (
        <>
          <p>
            Attention keeps every token and looks back. A <b>state space model</b> keeps no tokens. It has a fixed row of numbers, the state, and mixes each new token into it.
          </p>
          <p>Each cell keeps part of its old value and takes in part of the new token. A fast cell takes in much and forgets soon. A slow one remembers longer, but hardly notices a single word.</p>
        </>
      ),
      tries: [preset("Fast cells", { ...LESSON, slowest: 4 }), preset("Slow cells", LESSON)],
      watch: "Follow the orange fact. In fast cells it is gone at once: the oldest fact is read in 12% of the texts, no better than a guess, but the last word in 66%. With slow cells it is 26% and 23%.",
    },
    {
      title: "Fast and slow together",
      body: (
        <>
          <p>So give the cells different speeds. Fast ones know what was just said, slow ones know the past. Because an old token fades differently in each cell, its age can be told too.</p>
          <p>But every filler word is mixed in as well. In a long text, there are far more of them than facts, and they bury the facts.</p>
        </>
      ),
      tries: [preset("64 tokens", SPREAD), preset("256 tokens", { ...SPREAD, length: 256 })],
      watch: "The last word is now read in 99% of the texts. But only 35% of the facts are, and 15% in the longer text.",
    },
    {
      title: "Choose what to keep",
      body: (
        <>
          <p>
            <b>Mamba</b> added a choice: how much a cell keeps and takes in depends on the token itself. At a filler word, the state stands almost still. At a fact, it opens.
          </p>
          <p>The choice is made while reading. If a question comes later about something that was ignored, it is gone. Attention can still look.</p>
        </>
      ),
      tries: [preset("All cells choose", CHOOSY), preset("Half of them", { ...SPREAD, choosy: 0.5 })],
      watch: "When all cells choose, 79% of the facts are read instead of 35%, but the last word only in 14%. When half of them do, it is 63% and 86%.",
    },
    {
      title: "Read in rounds, not in a row",
      body: (
        <>
          <p>Reading token by token is quick when writing, but slow for training, where the whole text is known and a GPU wants to work on all of it at once.</p>
          <p>
            Reading a stretch of text does only two things to a cell: keep a share, and add a number. Two stretches can be <b>joined into one</b> without knowing the state before them. So neighbours are joined, then pairs, then fours.
          </p>
        </>
      ),
      tries: [preset("64 tokens", CHOOSY), preset("256 tokens", { ...CHOOSY, length: 256 })],
      watch: "Look at “All at once”: 6 rounds instead of 64 steps, and 8 instead of 256. Below it, both ways give the same number.",
    },
    {
      title: "A state can be full",
      body: (
        <>
          <p>The state never grows, so there is a limit to what it can hold. Each new fact is written over the others. Copying a long list word for word is hard for such models, and easy for attention.</p>
          <p>That is why many models mix both: mostly state space layers, and a few with attention.</p>
        </>
      ),
      tries: [preset("2 facts", { ...CHOOSY, length: 128, facts: 2 }), preset("8 facts", { ...CHOOSY, length: 128, facts: 8 }), preset("Plus attention", { ...CHOOSY, length: 128, facts: 8, attention: true })],
      watch: "Of 2 facts, 100% are read, of 8 only 53%. With one attention layer it is 100% again, but 4,128 numbers must be kept instead of 32, and more with every token.",
    },
  ];

  return (
    <VisualizerPage
      route="state-space"
      tab={tab}
      name="State space models"
      title="A memory that never grows."
      lede="Read a text of any length into a few numbers. Decide what the numbers take in and how long they hold it, then see what can still be read."
      code={{
        title: "A state space layer, in Python",
        body: (
          <>
            <code>read</code> mixes tokens into a state one by one, <code>join</code> and <code>read_in_rounds</code> get the same states in a few parallel rounds, <code>convolve</code> does it for fixed cells, and <code>fit_readout</code> finds out what a
            state still knows. This is the reference answer to the exercise in the Practice tab, so try that first if you want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.stateSpace}
      questions={STATE_SPACE_STAGE.questions}
      compute={STATE_SPACE_STAGE.compute}
    >
      {(learning) => (
        <>
          <div className="lab" data-learning={learning ? "" : undefined}>
            <aside className="panel controls" aria-label="The state">
              <Segmented label="Cells in the state" value={view.cells} options={[8, 16, 32, 64].map((value) => ({ value, label: String(value) }))} onChange={(cells) => change({ cells })} />
              <Segmented label="Speed of the cells" value={view.speeds} options={[{ value: "same", label: "All the same" }, { value: "spread", label: "Fast to slow" }]} onChange={(speeds) => change({ speeds })} />
              <Slider label="Slowest cell" value={Math.log2(view.slowest)} min={2} max={10} display={`${count(view.slowest)} tokens`} onChange={(v) => change({ slowest: 2 ** v })} hint="After so many tokens, 37% of a value is left." />
              <Segmented label="Cells that choose" value={view.choosy} options={[{ value: 0, label: "None" }, { value: 0.25, label: "¼" }, { value: 0.5, label: "½" }, { value: 0.75, label: "¾" }, { value: 1, label: "All" }]} onChange={(choosy) => change({ choosy })} />
              <Segmented label="Extra layer with attention" value={view.attention ? "one" : "none"} options={[{ value: "none", label: "None" }, { value: "one", label: "One" }]} onChange={(v) => change({ attention: v === "one" })} />
              <Segmented label="Tokens in the text" value={view.length} options={[64, 128, 256].map((value) => ({ value, label: String(value) }))} onChange={(length) => change({ length })} />
              <Slider label="Facts in the text" value={view.facts} min={1} max={16} onChange={(facts) => change({ facts })} />
              <div className="tries">
                <button type="button" className="try" onClick={() => (setSeed((s) => s + 1), setPicked(null), player.show(0, 1))}>
                  New text
                </button>
                <button type="button" className="try" onClick={() => (setView(OPEN), setSeed(SEED), setPicked(null), player.show(0, 1))}>
                  Reset
                </button>
              </div>
            </aside>

            <section className="viz-main" aria-label="Reading a text into the state">
              <PlayerBar player={player} label="Reading">
                <b>{done}</b> of {view.length} tokens read · the state is still <b>{view.cells} numbers</b>
              </PlayerBar>
              <StateFigure view={view} tokens={tokens} places={places} states={states} followed={followed} at={at} onFollow={(t) => (player.finish(), setPicked(t))} />
              <ReadFigure score={score} places={places} tokens={tokens} read={read} followed={followed} finished={player.t >= 1} attention={view.attention} last={view.length - 1} />
              <dl className="viz-stats">
                <div data-status={score.mean < 0.5 ? "bad" : undefined}>
                  <dt>Facts read</dt>
                  <dd>
                    {percent(score.mean)}
                    <small>guessing gives 13%</small>
                  </dd>
                </div>
                <div data-status={score.lastWord < 0.5 ? "bad" : undefined}>
                  <dt>Last word read</dt>
                  <dd>
                    {percent(score.lastWord)}
                    <small>guessing gives 8%</small>
                  </dd>
                </div>
                <div>
                  <dt>Numbers to keep</dt>
                  <dd>
                    {count(kept)}
                    <small>{view.attention ? `${ATTENTION_NUMBERS} more with every token` : "for a text of any length"}</small>
                  </dd>
                </div>
                <div>
                  <dt>Rounds in training</dt>
                  <dd>
                    {rounds}
                    <small>instead of {view.length} steps</small>
                  </dd>
                </div>
              </dl>
              <div className="viz-pair">
                <RoundsFigure view={view} tokens={tokens} final={states.at(-1)!} t={player.t} />
                <GrowthFigure view={view} />
              </div>
            </section>

            {learning ? <Lesson label="Lesson: state space models" steps={steps} onClose={() => go("state-space")} /> : null}
          </div>
          <div className="below">
            <section className="panel" aria-labelledby="sm-goals">
              <h2 id="sm-goals">
                Small, but attentive: {goals.filter((g) => g.ok).length} of {goals.length} goals met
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
              <p className="viz-axis-text">Always tested on 400 texts with 256 tokens and 4 facts, whatever is on screen.</p>
            </section>
            <section className="panel" aria-labelledby="sm-paper">
              <h2 id="sm-paper">
                At real size <span className="tag">calculated</span>
              </h2>
              <dl className="viz-facts">
                <dt>state</dt>
                <dd>
                  64 layers × 8,192 channels × 16 numbers × 2 bytes = <b>{realStateMiB(64, 8192, 16)} MiB</b>, at any length
                </dd>
                <dt>attention</dt>
                <dd>At 128 KiB per token, keys and values take as much after 128 tokens, and 16 GiB after 131,072</dd>
                <dt>one token</dt>
                <dd>Writing the next token takes the same work at the start and after a whole book. With attention, it grows</dd>
                <dt>a real layer</dt>
                <dd>Each channel has its own small state, and Mamba lets every channel choose for itself</dd>
                <dt>simplified</dt>
                <dd>One layer with random weights, and it is told which tokens are facts. A trained model has to learn both, and does better with its weights. The attention layer is taken to find every token. The reading, joining and testing of the state are real</dd>
              </dl>
            </section>
          </div>
        </>
      )}
    </VisualizerPage>
  );
}

/* ── The state while it reads ────────────────────────────────────────── */

const [W, LEFT, RIGHT, TOP, TALL] = [900, 92, 14, 52, 288];

/** Two pictures, one pixel per number: what comes from the followed token, and what comes from all others. */
const StateCells = React.memo(function StateCells({ view, tokens, states, followed }: { view: View; tokens: readonly number[]; states: readonly (readonly number[])[]; followed: number }) {
  const id = React.useId();
  const [own, rest] = React.useMemo(() => {
    const trace = tokenTrace(tokens, view, followed);
    // Every row is scaled to its own largest value, or the slow cells would be invisible.
    const most = states[0]!.map((_, i) => Math.max(1e-9, ...states.map((h) => Math.abs(h[i]!))));
    return [true, false].map((mine) => {
      const canvas = document.createElement("canvas");
      [canvas.width, canvas.height] = [view.length, view.cells];
      const g = canvas.getContext("2d");
      if (!g) return "";
      states.forEach((h, t) =>
        h.forEach((v, i) => {
          const part = mine ? trace[t]![i]! : v - trace[t]![i]!;
          const shade = Math.round(255 * Math.min(1, Math.abs(part) / most[i]!) ** 0.8);
          g.fillStyle = `rgb(${shade},${shade},${shade})`;
          g.fillRect(t, i, 1, 1);
        }),
      );
      return canvas.toDataURL();
    });
  }, [view, tokens, states, followed]);
  const box = { x: LEFT, y: TOP, width: W - LEFT - RIGHT, height: TALL };
  return (
    <>
      <rect className="sm-ground" {...box} />
      {[rest, own].map((picture, k) => (
        <React.Fragment key={k}>
          <mask id={`${id}${k}`}>
            <image href={picture} {...box} preserveAspectRatio="none" style={{ imageRendering: "pixelated" }} />
          </mask>
          <rect className={k ? "sm-own" : "sm-rest"} {...box} mask={`url(#${id}${k})`} />
        </React.Fragment>
      ))}
    </>
  );
});

function StateFigure({ view, tokens, places, states, followed, at, onFollow }: { view: View; tokens: readonly number[]; places: readonly number[]; states: readonly (readonly number[])[]; followed: number; at: number; onFollow: (token: number) => void }) {
  const tip = useTooltip();
  const cells = React.useMemo(() => stateCells(view), [view]);
  const trace = React.useMemo(() => tokenTrace(tokens, view, followed), [tokens, view, followed]);
  const w = (W - LEFT - RIGHT) / view.length;
  const h = TALL / view.cells;
  const open = cells.filter((c) => !c.choosy).length;
  const isFact = new Set(places);
  const x = (t: number) => LEFT + t * w;
  const groups = [
    { from: 0, n: open, name: ["hear", "everything"] },
    { from: open, n: view.cells - open, name: ["choose"] },
  ].filter((g) => g.n > 0);
  const place = (event: React.PointerEvent | React.MouseEvent) => {
    const box = event.currentTarget.getBoundingClientRect();
    return [Math.min(view.length - 1, Math.max(0, Math.floor(((event.clientX - box.left) / box.width) * view.length))), Math.min(view.cells - 1, Math.max(0, Math.floor(((event.clientY - box.top) / box.height) * view.cells)))] as const;
  };
  const what = (t: number) => (isFact.has(t) ? `fact ${letter(tokens[t]!)}` : `the word ${letter(tokens[t]!)}`);
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">
        The state, after every token <span className="tag">calculated</span>
      </h2>
      <ul className="viz-legend">
        <li data-sm="own">comes from {what(followed)}</li>
        <li data-sm="rest">comes from all other tokens</li>
      </ul>
      <svg viewBox={`0 0 ${W} ${TOP + TALL + 26}`} role="group" aria-label={`A text of ${view.length} tokens with ${view.facts} facts, read into ${view.cells} cells`}>
        <text className="chart-tick" x={LEFT - 10} y={39} textAnchor="end">
          the text
        </text>
        {tokens.map((_, t) => (
          <rect key={t} className={isFact.has(t) ? "sm-fact" : "sm-filler"} data-on={t === followed ? "" : undefined} x={x(t)} y={isFact.has(t) ? 26 : 32} width={Math.max(w - 1, 1.6)} height={isFact.has(t) ? 18 : 12} />
        ))}
        {[...places, ...(isFact.has(followed) ? [] : [followed])].map((t) => (
          <text key={t} className="sm-letter" data-on={t === followed ? "" : undefined} x={x(t) + w / 2} y={19} textAnchor="middle">
            {letter(tokens[t]!)}
          </text>
        ))}
        <StateCells view={view} tokens={tokens} states={states} followed={followed} />
        <rect className="sm-cover" x={x(at)} y={TOP - 1} width={Math.max(0, W - RIGHT - x(at)) + 1} height={TALL + 2} />
        {at < view.length ? <line className="sm-now" x1={x(at)} x2={x(at)} y1={24} y2={TOP + TALL} /> : null}
        {groups.length > 1 ? <line className="sm-group" x1={LEFT} x2={W - RIGHT} y1={TOP + open * h} y2={TOP + open * h} /> : null}
        {groups.map((g) => (
          <g key={g.from}>
            {g.name.map((line, i) => (
              <text key={line} className="chart-tick sm-name" x={LEFT - 10} y={TOP + (g.from + g.n / 2) * h + 4 + (i - (g.name.length - 1) / 2) * 14} textAnchor="end">
                {line}
              </text>
            ))}
            {view.speeds === "spread" && g.n * h > 90 ? (
              <>
                <text className="chart-tick" x={LEFT - 10} y={TOP + g.from * h + 11} textAnchor="end">
                  fast
                </text>
                <text className="chart-tick" x={LEFT - 10} y={TOP + (g.from + g.n) * h - 4} textAnchor="end">
                  slow
                </text>
              </>
            ) : null}
          </g>
        ))}
        <text className="chart-tick" x={LEFT} y={TOP + TALL + 18}>
          first token
        </text>
        <text className="chart-tick" x={W - RIGHT} y={TOP + TALL + 18} textAnchor="end">
          last token
        </text>
        <rect
          className="chart-hit"
          x={LEFT}
          y={TOP}
          width={W - LEFT - RIGHT}
          height={TALL}
          onPointerMove={(e) => {
            const [t, i] = place(e);
            const [all, mine] = [states[t]![i]!, trace[t]![i]!];
            tip.show(t >= at ? "Not read yet" : `Cell ${i + 1} after token ${t + 1}: ${all.toFixed(3)}, of which ${mine.toFixed(3)} from ${what(followed)}. Speed: ${cells[i]!.speed < 10 ? cells[i]!.speed.toFixed(1) : Math.round(cells[i]!.speed)} tokens`)(e);
          }}
          onPointerLeave={tip.hide}
        />
        <rect className="chart-hit sm-key" x={LEFT} y={4} width={W - LEFT - RIGHT} height={42} onPointerMove={(e) => tip.show(`Token ${place(e)[0] + 1}, ${what(place(e)[0])}. Click to follow it`)(e)} onPointerLeave={tip.hide} onClick={(e) => onFollow(place(e)[0])} />
        {places.map((t, j) => (
          <rect
            key={t}
            className="sm-key"
            role="button"
            tabIndex={0}
            aria-pressed={t === followed}
            aria-label={`Follow fact ${j + 1}, ${letter(tokens[t]!)}`}
            x={x(t) + w / 2 - 8}
            y={6}
            width={16}
            height={40}
            onPointerMove={tip.show(`Fact ${j + 1} is ${letter(tokens[t]!)}. Click to follow it`)}
            onPointerLeave={tip.hide}
            onClick={() => onFollow(t)}
            onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && (e.preventDefault(), onFollow(t))}
          />
        ))}
      </svg>
      <p className="viz-axis-text">One row per cell, each scaled to its own largest value. Click a token to follow it. A linear mix has clear parts, so its share is exact.</p>
      {tip.node}
    </div>
  );
}

/* ── What can still be read ──────────────────────────────────────────── */

function ReadFigure({ score, places, tokens, read, followed, finished, attention, last }: { score: StateScore; places: readonly number[]; tokens: readonly number[]; read: readonly number[]; followed: number; finished: boolean; attention: boolean; last: number }) {
  const tip = useTooltip();
  const [H, BASE] = [208, 146];
  const all = [...score.facts, score.lastWord];
  const eased = useEased(all);
  const n = places.length + 1;
  const [L, R] = [50, 12];
  const pitch = (764 - L - R) / n;
  const width = Math.min(46, pitch - 6);
  const y = (v: number) => BASE - v * 128;
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">
        What can still be read at the end <span className="tag">200 texts</span>
      </h2>
      <ul className="viz-legend">
        <li data-sm="rest">facts, the oldest first</li>
        <li data-sm="last">the last word</li>
        <li data-sm="chance">by guessing</li>
      </ul>
      <svg viewBox={`0 0 764 ${H}`} role="img" aria-label={`Read correctly: ${score.facts.map((v, i) => `fact ${i + 1} ${percent(v)}`).join(", ")}, last word ${percent(score.lastWord)}`}>
        {[0, 0.5, 1].map((v) => (
          <g key={v}>
            <path className="chart-grid" d={`M${L} ${y(v)}H${764 - R}`} />
            <text className="chart-tick" x={L - 8} y={y(v) + 4} textAnchor="end">
              {percent(v)}
            </text>
          </g>
        ))}
        {all.map((v, q) => {
          const t = places[q] ?? last;
          const mid = L + (q + 0.5) * pitch;
          const shown = Math.max(0, eased.length === n ? eased[q]! : v);
          const ok = read[q] === tokens[t];
          return (
            <g key={q} onPointerMove={tip.show(`${q < n - 1 ? `Fact ${q + 1}` : "The last word"}: right in ${percent(v)} of the texts. In this one it was ${letter(tokens[t]!)}, and ${letter(read[q] ?? 0)} was read`)} onPointerLeave={tip.hide}>
              <rect className="sm-bar" data-on={q < n - 1 && t === followed ? "" : undefined} data-last={q === n - 1 ? "" : undefined} x={mid - width / 2} y={y(shown)} width={width} height={BASE - y(shown)} />
              <path className="sm-chance" d={`M${mid - pitch / 2 + 2} ${y(q < n - 1 ? 1 / 8 : 1 / 12)}h${pitch - 4}`} />
              <text className="sm-read" x={mid} y={BASE + 19} textAnchor="middle">
                {letter(tokens[t]!)}
              </text>
              <text className="sm-read" data-bad={finished && !ok ? "" : undefined} x={mid} y={BASE + 39} textAnchor="middle">
                {finished ? `${letter(read[q] ?? 0)}${ok ? "✓" : "✗"}` : "·"}
              </text>
              <rect className="chart-hit" x={mid - pitch / 2} y={4} width={pitch} height={H - 8} />
            </g>
          );
        })}
        <text className="chart-tick" x={L - 8} y={BASE + 19} textAnchor="end">
          true
        </text>
        <text className="chart-tick" x={L - 8} y={BASE + 39} textAnchor="end">
          read
        </text>
      </svg>
      <p className="viz-axis-text">{attention ? "The attention layer keeps every token, so it can look each one up." : "Read from the final state with a linear readout fitted by least squares, at 8 bits per number. The letters are the text on screen."}</p>
      {tip.node}
    </div>
  );
}

/* ── The same states, all at once ────────────────────────────────────── */

function RoundsFigure({ view, tokens, final, t }: { view: View; tokens: readonly number[]; final: readonly number[]; t: number }) {
  const tip = useTooltip();
  const N = 16;
  const cell = view.cells - 1;
  const joined = React.useMemo(() => parallelRounds(tokens.map((token) => tokenStretch(token, cell, view))).at(-1)!.at(-1)!.add, [tokens, cell, view]);
  const [pitch, gapY, size] = [23, 44, 13];
  const x = (i: number) => 58 + i * pitch;
  const y = (r: number) => 8 + r * gapY;
  // The rounds appear one after the other, together with the reading above.
  const at = t * 4.4;
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">All at once: the first 16 tokens</h2>
      <ul className="viz-legend">
        <li data-sm="part">covers a few tokens</li>
        <li data-sm="ready">covers all up to here</li>
      </ul>
      <svg viewBox="0 0 430 218" role="img" aria-label="Sixteen tokens joined in four rounds">
        {Array.from({ length: 5 }, (_, r) => (
          <g key={r} opacity={r === 0 ? 1 : Math.max(0, Math.min(1, at - r + 1))}>
            <text className="chart-tick" x={48} y={y(r) + 11} textAnchor="end">
              {r === 0 ? "tokens" : `round ${r}`}
            </text>
            {Array.from({ length: N }, (_, i) => {
              const gap = 2 ** (r - 1);
              const span = Math.min(2 ** r, i + 1);
              return (
                <g key={i} onPointerMove={tip.show(span === 1 ? `Token ${i + 1} alone` : `Covers tokens ${i + 2 - span} to ${i + 1}`)} onPointerLeave={tip.hide}>
                  {r > 0 && i >= gap ? <path className="sm-join" d={`M${x(i - gap) + size / 2} ${y(r - 1) + size}L${x(i) + size / 2} ${y(r)}M${x(i) + size / 2} ${y(r - 1) + size}V${y(r)}`} /> : null}
                  <rect className="sm-node" data-ready={span === i + 1 ? "" : undefined} x={x(i)} y={y(r)} width={size} height={size} />
                </g>
              );
            })}
          </g>
        ))}
      </svg>
      <p className="viz-axis-text">
        The last cell after all {view.length} tokens: {final[cell]!.toFixed(4)} step by step, {joined.toFixed(4)} in {Math.log2(view.length)} rounds.
      </p>
      {tip.node}
    </div>
  );
}

/* ── Memory while the text grows ─────────────────────────────────────── */

function GrowthFigure({ view }: { view: View }) {
  const tip = useTooltip();
  const M = { left: 52, right: 14, top: 12, bottom: 40 };
  const [w, h] = [430, 218];
  const top = 9000;
  const x = (v: number) => M.left + (v / 256) * (w - M.left - M.right);
  const y = (v: number) => h - M.bottom - (v / top) * (h - M.top - M.bottom);
  const attention = (v: number) => v * ATTENTION_NUMBERS;
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">Numbers to keep, as the text grows</h2>
      <ul className="viz-legend">
        <li data-sm="rest">the state</li>
        <li data-sm={view.attention ? "own" : "last"}>{view.attention ? "your attention layer" : "a layer with attention"}</li>
      </ul>
      <svg viewBox={`0 0 ${w} ${h}`} role="img" aria-label={`The state keeps ${view.cells} numbers at any length. An attention layer keeps ${count(attention(256))} after 256 tokens`}>
        {[0, 4000, 8000].map((v) => (
          <g key={v}>
            <path className="chart-grid" d={`M${M.left} ${y(v)}H${w - M.right}`} />
            <text className="chart-tick" x={M.left - 7} y={y(v) + 4} textAnchor="end">
              {count(v)}
            </text>
          </g>
        ))}
        {[0, 64, 128, 256].map((v) => (
          <text key={v} className="chart-tick" x={x(v)} y={h - M.bottom + 18} textAnchor={v === 256 ? "end" : "middle"}>
            {v}
          </text>
        ))}
        <text className="chart-tick" x={(M.left + w - M.right) / 2} y={h - 4} textAnchor="middle">
          tokens
        </text>
        <path className="sm-attention" data-on={view.attention ? "" : undefined} d={`M${x(0)} ${y(0)}L${x(256)} ${y(attention(256))}`} />
        <path className="sm-flat" d={`M${x(0)} ${y(view.cells)}H${x(256)}`} />
        <path className="sm-group" d={`M${x(view.length)} ${M.top}V${y(0)}`} />
        <rect
          className="chart-hit"
          x={M.left}
          y={M.top}
          width={w - M.left - M.right}
          height={h - M.top - M.bottom}
          onPointerMove={(e) => {
            const box = e.currentTarget.getBoundingClientRect();
            const v = Math.round(((e.clientX - box.left) / box.width) * 256);
            tip.show(`After ${v} tokens: ${view.cells} in the state, ${count(attention(v))} for attention`)(e);
          }}
          onPointerLeave={tip.hide}
        />
      </svg>
      <p className="viz-axis-text">Dashed: your text. Attention keeps a key and a value of 16 numbers for each token.</p>
      {tip.node}
    </div>
  );
}
