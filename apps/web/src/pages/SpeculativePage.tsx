import * as React from "react";
import {
  SPEC_COST,
  seededRandom,
  specGenerate,
  specModels,
  specOutcome,
  specOverlap,
  specPassTime,
  specRoom,
  specRound,
  specRoundTime,
  specSpeedup,
  specSurvey,
  specTokensPerRound,
  type SpecDraft,
  type SpecModels,
  type SpecRound,
  type SpecSurvey,
  type SpecText,
} from "@glassbox/inference-core";
import { Segmented, Slider } from "../components/controls";
import { Lesson, type LessonStep } from "../components/Lesson";
import { useTooltip } from "../components/Tooltip";
import { PlayerBar, useEased, usePlayer } from "../components/motion";
import { VisualizerPage } from "../components/VisualizerPage";
import { EXERCISES } from "../practice-files";
import { SPECULATIVE_STAGE } from "../study/speculative";
import { go } from "../study/route";
import "./viz.css";
import "./speculative.css";

interface Design {
  text: SpecText;
  draft: SpecDraft;
  /** Guesses per round. */
  k: number;
  /** Requests that share every pass. */
  requests: number;
  /** Never guess more than fits in the time it takes to read the weights. */
  adapt: boolean;
  seed: number;
}

const START: Design = { text: "story", draft: "small", k: 4, requests: 1, adapt: false, seed: 4 };
const TOKENS = 24;
const MOST = 10;
const LOADS = [1, 4, 8, 16, 32, 64, 128];
const PLAY_SECONDS = 16;
const DRAFTS: readonly SpecDraft[] = ["tiny", "small", "medium"];
const TEXTS: readonly SpecText[] = ["config", "story"];
const NAME: Readonly<Record<SpecDraft, string>> = { tiny: "Tiny", small: "Small", medium: "Medium" };
const TEXT_NAME: Readonly<Record<SpecText, string>> = { config: "Config file", story: "Story" };

const n = (x: number) => x.toLocaleString("en-US");
const pct = (x: number) => (x > 0 && x < 0.005 ? "<1%" : `${Math.round(x * 100)}%`);
const times = (x: number) => `${x.toFixed(2)}×`;
const ms = (x: number) => (x < 10 ? `${x.toFixed(1)} ms` : `${n(Math.round(x))} ms`);
const plural = (count: number, word: string, more = "s") => `${count} ${word}${count === 1 ? "" : more}`;

/** Each text's models and long runs are worked out once, when first needed. */
const MODELS = { config: specModels("config"), story: specModels("story") };
const surveys = new Map<string, SpecSurvey>();
const surveyOf = (text: SpecText, draft: SpecDraft): SpecSurvey => {
  const key = `${text}/${draft}`;
  const known = surveys.get(key) ?? specSurvey(MODELS[text], draft, MOST);
  surveys.set(key, known);
  return known;
};
const guessesOf = (d: Pick<Design, "k" | "adapt">, requests: number) => (d.adapt ? Math.min(d.k, specRoom(requests)) : d.k);
const speedOf = (d: Design, text: SpecText, requests: number) => specSpeedup(surveyOf(text, d.draft), d.draft, guessesOf(d, requests), requests);

/** One round of the race, with its place in time and the tokens it adds. */
interface Leg {
  readonly round: SpecRound;
  readonly start: number;
  readonly checkAt: number;
  readonly end: number;
  readonly words: readonly { readonly word: string; readonly guess: boolean }[];
}

function legs(models: SpecModels, d: Design, k: number): readonly Leg[] {
  let left = TOKENS;
  let clock = 0;
  return specGenerate(models, d.draft, k, TOKENS, d.seed).map((round) => {
    const start = clock;
    clock += specRoundTime(d.draft, k, d.requests);
    const all = [...round.guesses.slice(0, round.kept).map((g) => ({ word: models.words[g.token]!, guess: true })), { word: models.words[round.own]!, guess: false }];
    const words = all.slice(0, left);
    left -= words.length;
    return { round, start, checkAt: clock - specPassTime(d.requests, k + 1), end: clock, words };
  });
}

export function SpeculativePage({ tab }: { tab: string | null }) {
  const player = usePlayer(PLAY_SECONDS);
  const [design, setDesign] = React.useState<Design>(START);
  const [picked, setPicked] = React.useState<{ round: number; guess: number } | null>(null);
  // A changed setting shows its result at once; examples and new dice are played.
  const change = (patch: Partial<Design>) => (player.finish(), setPicked(null), setDesign((d) => ({ ...d, ...patch })));
  const play = (patch: Partial<Design>) => (setPicked(null), setDesign((d) => ({ ...d, ...patch })), player.show(0, 1));
  const live = React.useDeferredValue(design);
  const models = MODELS[live.text];
  const k = guessesOf(live, live.requests);
  const survey = surveyOf(live.text, live.draft);
  const speed = specSpeedup(survey, live.draft, k, live.requests);

  const plain = React.useMemo(() => legs(models, live, 0), [models, live]);
  const fast = React.useMemo(() => legs(models, live, k), [models, live, k]);
  const end = Math.max(plain.at(-1)!.end, fast.at(-1)!.end);
  const clock = player.t < 1 ? player.t * end : null;
  const written = (lane: readonly Leg[]) => lane.reduce((sum, leg) => sum + (clock === null || leg.end <= clock ? leg.words.length : 0), 0);

  // At rest, the first round with a rejection is the one worth reading.
  const firstMiss = Math.max(0, fast.findIndex((leg) => leg.round.kept < leg.round.guesses.length));
  const chosen = Math.min(picked?.round ?? firstMiss, fast.length - 1);
  const checked = clock === null ? -1 : fast.findLastIndex((leg) => leg.end <= clock);
  const shown = clock === null ? chosen : checked;
  const round = fast[chosen]!.round;
  const guess = Math.min(picked?.guess ?? round.kept, Math.max(0, round.guesses.length - 1));
  const focus = round.guesses[guess] ?? null;
  const context = focus?.context ?? round.ownContext;

  const example = (label: string, patch: Partial<Design>) => {
    const goal = { ...START, ...patch };
    return { label, run: () => play(goal), on: JSON.stringify(design) === JSON.stringify(goal) };
  };

  const storyKept = (surveyOf("story", live.draft).perRound[live.k]! - 1) / Math.max(1, live.k);
  const goals = [
    { text: "config file, one request: at least 2.5× faster", now: speedOf(live, "config", 1), ok: (x: number) => x >= 2.5 },
    { text: "story, one request: at least 2× faster", now: speedOf(live, "story", 1), ok: (x: number) => x >= 2 },
    { text: "story, 128 requests: not slower", now: speedOf(live, "story", 128), ok: (x: number) => x >= 1 },
  ].map((g) => ({ text: g.text, now: times(g.now), ok: g.ok(g.now) }));
  goals.push({ text: "story: at least half of the guesses are kept", now: live.k ? pct(storyKept) : "–", ok: live.k > 0 && storyKept >= 0.5 });

  const work = SPEC_COST.token * live.requests * (k + 1);
  const steps: LessonStep[] = [
    {
      title: "The large model mostly waits",
      body: (
        <>
          <p>
            To write one token, a model reads all its weights from memory. Here that takes {SPEC_COST.read} ms. The maths for one token takes {SPEC_COST.token} ms, so 99% of the time the chip is waiting.
          </p>
          <p>
            <b>Checking</b> five tokens takes no longer than writing one, because the weights are read once for all five. So a small <b>draft model</b> guesses ahead, and the large one checks.
          </p>
        </>
      ),
      tries: [example("One at a time", { k: 0 }), example("4 guesses", {})],
      watch: "Both lanes write 24 tokens. The top one needs 24 passes and 720 ms. With 4 guesses it takes 9 passes and 356 ms.",
    },
    {
      title: "Keep it or throw it out",
      body: (
        <>
          <p>
            For each guess, compare two numbers: how likely the draft model thought it was, and how likely the <b>large</b> one thinks it is.
          </p>
          <p className="sum">chance to keep = large ÷ draft, at most 100%</p>
          <p>
            The first rejection ends the round: later guesses were built on a wrong word. The large model then adds its own token, so <b>even a bad round moves forward</b>.
          </p>
        </>
      ),
      tries: [example("Small guesses", {}), example("Tiny guesses", { draft: "tiny" })],
      watch: "Click a round in the lower lane, then a guess below it. The tiny model barely looks at the last word, and only 38% of its guesses survive a check. For the small one it is 66%.",
    },
    {
      title: "The same odds, exactly",
      body: (
        <>
          <p>Does a worse model make worse text? No, and this is the clever part.</p>
          <p>
            A word the draft model likes <b>too much</b> is sometimes thrown out. A word it likes <b>too little</b> is what gets drawn after a rejection. The two effects add up to the large model's odds, for every word.
          </p>
        </>
      ),
      tries: [example("Tiny", { draft: "tiny" }), example("Small", {}), example("Medium", { draft: "medium" })],
      watch: "In “Where the next word comes from”, a worse draft has less orange and more blue, but the ends of the bars stay on the marks. Drawing 5,000 times gives the same shares.",
    },
    {
      title: "How far ahead, and by whom?",
      body: (
        <>
          <p>
            Guess 5 only counts if guesses 1 to 4 survived. So each extra guess adds less, but costs the same. The best number depends on <b>how predictable the text is</b>.
          </p>
          <p>A larger draft model is right more often, and slower. That pays off on the story, where the small one misses a lot. On the config file the small one is already good enough.</p>
        </>
      ),
      tries: [
        example("Story, small", {}),
        example("Story, medium", { draft: "medium" }),
        example("Config, small", { text: "config", k: 8 }),
        example("Config, medium", { text: "config", draft: "medium", k: 8 }),
      ],
      watch: "On the story: 1.92× with the small model, 2.03× with the medium one. On the config file with 8 guesses it is the other way round: 3.97× and 2.90×. The chart shows where each line peaks.",
    },
    {
      title: "A busy GPU has nothing to spare",
      body: (
        <>
          <p>
            Guessing works because the maths was idle. When many requests <b>share</b> each pass, the maths is already busy, and every rejected guess takes time from someone's real token.
          </p>
          <p>So servers guess less as they fill up, and stop when they are full.</p>
        </>
      ),
      tries: [example("1 request", {}), example("16", { requests: 16 }), example("64", { requests: 64 }), example("64, fewer when busy", { requests: 64, adapt: true })],
      watch: "1.92× for one request, and still 1.92× for 16. At 64 it is 0.72×, slower than not guessing at all. The last button falls back to 1.00×.",
    },
  ];

  return (
    <VisualizerPage
      route="speculative-decoding"
      tab={tab}
      name="Speculative decoding"
      title="Let a small model guess and a large one check."
      lede="Two ways to write 24 tokens race each other. The faster one lets a worse model guess ahead, and still every word has exactly the odds the large model gives it."
      code={{
        title: "Guess, check and correct, in plain Python",
        body: (
          <>
            <code>keep_chance</code> and <code>leftover</code> are the two rules that keep the odds exact, <code>speculate</code> is one full round, and <code>speedup</code> and <code>best_k</code> tell you whether it is worth it. This is the
            reference answer to the exercise in the Practice tab, so try that first if you want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.speculativeDecoding}
      questions={SPECULATIVE_STAGE.questions}
      compute={SPECULATIVE_STAGE.compute}
    >
      {(learning) => (
        <>
          <div className="lab" data-learning={learning ? "" : undefined}>
            <aside className="panel controls" aria-label="Text, draft model and load">
              <Segmented label="What to write" value={design.text} options={TEXTS.map((value) => ({ value, label: TEXT_NAME[value] }))} onChange={(text) => change({ text })} />
              <Segmented label="Who guesses" value={design.draft} options={DRAFTS.map((value) => ({ value, label: NAME[value] }))} onChange={(draft) => change({ draft })} />
              <p className="ctl-hint">
                {pct(SPEC_COST.size[design.draft])} the size of the large model. {design.draft === "tiny" ? "Barely looks at the last word." : design.draft === "small" ? "Looks at the last word." : "Looks at the last two words, less surely."}
              </p>
              <Slider label="Guesses per round" value={design.k} min={0} max={MOST} display={design.k ? String(design.k) : "none"} onChange={(k) => change({ k })} />
              <Slider label="Requests in each pass" value={LOADS.indexOf(design.requests)} min={0} max={LOADS.length - 1} display={String(design.requests)} onChange={(i) => change({ requests: LOADS[i]! })} />
              <div className="tries">
                <button type="button" className="try" aria-pressed={design.adapt} onClick={() => change({ adapt: !design.adapt })}>
                  Guess fewer when busy
                </button>
              </div>
              <div className="tries">
                <button type="button" className="try" onClick={() => play({ seed: design.seed + 1 })}>
                  New dice
                </button>
                <button type="button" className="try" onClick={() => play(START)}>
                  Reset
                </button>
              </div>
            </aside>

            <section className="viz-main" aria-label="Two ways to write the same number of tokens">
              <PlayerBar player={player} label="Write the text">
                <b>{ms(clock ?? end)}</b> ·{" "}
                {clock === null ? (
                  <>
                    this run took <b>{ms(plain.at(-1)!.end)}</b> one at a time and <b>{ms(fast.at(-1)!.end)}</b> with guesses
                  </>
                ) : (
                  <>
                    <b>{written(plain)}</b> tokens one at a time, <b>{written(fast)}</b> with guesses
                  </>
                )}
              </PlayerBar>
              <Race plain={plain} fast={fast} end={end} clock={clock} k={k} shown={shown} written={[written(plain), written(fast)]} onPick={(round) => (player.finish(), setPicked({ round, guess: fast[round]!.round.kept }))} />
              <CloseUp models={models} draft={live.draft} round={shown < 0 ? null : fast[shown]!.round} number={shown + 1} of={fast.length} on={clock === null && focus ? guess : null} k={k} onPick={(g) => (player.finish(), setPicked({ round: Math.max(0, shown), guess: g }))} />
              <dl className="viz-stats">
                <div data-status={speed < 0.995 ? "bad" : undefined}>
                  <dt>Speed</dt>
                  <dd>
                    {times(speed)}
                    <small>on average, over a long text</small>
                  </dd>
                </div>
                <div>
                  <dt>Tokens per check</dt>
                  <dd>
                    {survey.perRound[k]!.toFixed(2)}
                    <small>at most {k + 1}</small>
                  </dd>
                </div>
                <div>
                  <dt>A guess survives</dt>
                  <dd>
                    {pct(survey.accept)}
                    <small>when it gets checked</small>
                  </dd>
                </div>
                <div>
                  <dt>Guesses kept</dt>
                  <dd>
                    {k ? pct((survey.perRound[k]! - 1) / k) : "–"}
                    <small>{k ? "the rest is wasted work" : "nothing is guessed"}</small>
                  </dd>
                </div>
              </dl>
              <Origin models={models} draft={live.draft} context={context} />
              <SpeedChart design={live} onPick={(k) => change({ k })} />
            </section>

            {learning ? <Lesson label="Lesson: speculative decoding" steps={steps} onClose={() => go("speculative-decoding")} /> : null}
          </div>
          <div className="below">
            <section className="panel" aria-labelledby="spec-goals">
              <h2 id="spec-goals">
                One setting for the whole day: {goals.filter((g) => g.ok).length} of {goals.length} goals met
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
              <p className="viz-axis-text">Your draft model, number of guesses and “fewer when busy” are tested on all of these, whatever text and load are on screen.</p>
            </section>
            <section className="panel" aria-labelledby="spec-paper">
              <h2 id="spec-paper">
                Work it out on paper <span className="tag">calculated</span>
              </h2>
              <dl className="viz-facts">
                <dt>one check</dt>
                <dd>
                  {plural(live.requests, "request")} × {plural(k + 1, "token")} × {SPEC_COST.token} ms = {ms(work)} of maths. Reading the weights takes {SPEC_COST.read} ms. The slower one decides: <b>{ms(specPassTime(live.requests, k + 1))}</b>
                </dd>
                <dt>guessing</dt>
                <dd>
                  {k} × {ms(specPassTime(live.requests, 1, SPEC_COST.size[live.draft]))} = <b>{ms(k * specPassTime(live.requests, 1, SPEC_COST.size[live.draft]))}</b>
                </dd>
                <dt>tokens</dt>
                <dd>
                  1 + a + a² + … with a = {pct(survey.accept)} gives <b>{specTokensPerRound(survey.accept, k).toFixed(2)}</b>. The long run gave {survey.perRound[k]!.toFixed(2)}
                </dd>
                <dt>room</dt>
                <dd>
                  {specRoom(live.requests) ? `Up to ${plural(specRoom(live.requests), "guess", "es")} fit in one check for free` : "None. Every guess makes the check longer"}
                </dd>
                <dt>assumed</dt>
                <dd>Times are round numbers, not measurements. The models are tiny word counters, but every chance shown is really theirs.</dd>
              </dl>
            </section>
          </div>
        </>
      )}
    </VisualizerPage>
  );
}

const button = (run: () => void) => ({
  role: "button",
  tabIndex: 0,
  onClick: run,
  onKeyDown: (e: React.KeyboardEvent) => {
    if (e.key !== "Enter" && e.key !== " ") return;
    e.preventDefault();
    run();
  },
});

/* ── The race ────────────────────────────────────────────────────────── */

const W = 760;

function Race({ plain, fast, end, clock, k, shown, written, onPick }: { plain: readonly Leg[]; fast: readonly Leg[]; end: number; clock: number | null; k: number; shown: number; written: readonly [number, number]; onPick: (round: number) => void }) {
  const tip = useTooltip();
  const x = (t: number) => 2 + (t / end) * (W - 4);
  const now = clock ?? end;
  const lanes = [
    { name: "One at a time", legs: plain, y: 26 },
    { name: "With guesses", legs: fast, y: 92 },
  ];
  const step = [50, 100, 200, 500, 1000, 2000].find((v) => end / v <= 8) ?? 5000;
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">
        The race to {TOKENS} tokens <span className="tag">assumed timings</span>
      </h2>
      <ul className="viz-legend">
        <li data-key="weights">one pass of the large model, and the tokens it writes</li>
        <li data-key="kv">the draft model guesses</li>
      </ul>
      <svg viewBox={`0 0 ${W} 156`} role="group" aria-label={`One at a time: ${plain.length} passes, ${ms(plain.at(-1)!.end)}. With guesses: ${fast.length} passes, ${ms(fast.at(-1)!.end)}.`}>
        <clipPath id="spec-past">
          <rect x={0} y={0} width={clock === null ? W : x(clock)} height={156} />
        </clipPath>
        {lanes.map((lane, l) => (
          <g key={lane.name}>
            <text className="ah-name" x={2} y={lane.y - 8}>
              {lane.name}: {plural(clock === null ? lane.legs.length : lane.legs.filter((leg) => leg.start <= now).length, "pass", "es")}
            </text>
            <rect className="slot-lane" x={2} y={lane.y} width={W - 4} height={34} />
            <g clipPath="url(#spec-past)">
              {lane.legs.map((leg, i) => {
                const width = x(leg.end) - x(leg.checkAt);
                const body = (
                  <>
                    {Array.from({ length: l ? k : 0 }, (_, g) => {
                      const each = (leg.checkAt - leg.start) / k;
                      return <rect key={g} className="spec-draft" x={x(leg.start + g * each)} y={lane.y + 5} width={x(each) - x(0)} height={24} />;
                    })}
                    <rect className="spec-pass" x={x(leg.checkAt)} y={lane.y + 5} width={width} height={24} />
                    {now >= leg.end && width > 15 ? (
                      <text className="spec-count" x={x(leg.checkAt) + width / 2} y={lane.y + 21} textAnchor="middle">
                        +{leg.words.length}
                      </text>
                    ) : null}
                  </>
                );
                if (l === 0) return <g key={i}>{body}</g>;
                const text = `Round ${i + 1}: ${leg.round.kept} of ${k} guesses kept, ${plural(leg.words.length, "new token")}${leg.words.length <= leg.round.kept ? `, cut off at ${TOKENS}` : ""}`;
                return (
                  <g key={i} className="spec-round" aria-pressed={i === shown} aria-label={text} onPointerMove={tip.show(text)} onPointerLeave={tip.hide} {...button(() => onPick(i))}>
                    {body}
                    <rect className="chart-hit" x={x(leg.start)} y={lane.y} width={x(leg.end) - x(leg.start)} height={34} />
                  </g>
                );
              })}
            </g>
          </g>
        ))}
        {Array.from({ length: Math.floor(end / step) + 1 }, (_, i) => i * step).map((t) => (
          <text key={t} className="chart-tick" x={x(t)} y={148} textAnchor={t === 0 ? "start" : x(t) > W - 24 ? "end" : "middle"}>
            {n(t)}
            {t ? "" : " ms"}
          </text>
        ))}
        {clock === null ? null : <path className="playhead" d={`M${x(clock)} 20 V134`} />}
      </svg>
      <div className="spec-texts">
        {lanes.map((lane, l) => {
          let at = 0;
          return (
            <p key={lane.name} className="spec-text">
              <b>{lane.name}</b>
              {lane.legs.flatMap((leg, i) =>
                leg.words.map((w, j) => (
                  <React.Fragment key={`${i}/${j}`}>
                    <span data-guess={w.guess ? "" : undefined} data-ahead={at++ >= written[l]! ? "" : undefined}>
                      {w.word}
                    </span>{" "}
                  </React.Fragment>
                )),
              )}
            </p>
          );
        })}
      </div>
      <p className="viz-axis-text">Blue words come from the large model, orange ones are guesses it kept. The words differ because each lane throws its own dice. The odds are the same.</p>
      {tip.node}
    </div>
  );
}

/* ── One round up close ──────────────────────────────────────────────── */

function CloseUp({ models, draft, round, number, of, on, k, onPick }: { models: SpecModels; draft: SpecDraft; round: SpecRound | null; number: number; of: number; on: number | null; k: number; onPick: (guess: number) => void }) {
  const tip = useTooltip();
  const left = 92;
  const pitch = Math.min(108, (W - left) / (k + 1));
  const TOP = 34;
  const TALL = 66;
  const bar = Math.min(18, pitch / 4);
  const bars = (x: number, draft: number | null, large: number) => (
    <>
      {draft === null ? null : <rect className="mem-kv" x={x + pitch / 2 - bar - 1} y={TOP + TALL * (1 - draft)} width={bar} height={TALL * draft} />}
      <rect className="mem-weights" x={draft === null ? x + pitch / 2 - bar / 2 : x + pitch / 2 + 1} y={TOP + TALL * (1 - large)} width={bar} height={TALL * large} />
    </>
  );
  const missed = round !== null && round.kept < round.guesses.length;
  const ownOdds = round === null ? 0 : missed ? (() => {
    const g = round.guesses[round.kept]!;
    const [p, q] = [models.odds("large", ...g.context), models.odds(draft, ...g.context)];
    return specOutcome(p, q).redrawn[round.own]! / (1 - specOverlap(p, q));
  })() : models.odds("large", ...round.ownContext)[round.own]!;
  const rows = [
    { y: TOP + TALL + 22, name: "keep if dice" },
    { y: TOP + TALL + 42, name: "the dice" },
    { y: TOP + TALL + 64, name: "so it is" },
  ];
  const after = (context: readonly [number, number]) => `After “${context.map((c) => models.words[c]).join(" ")}”`;
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">{round ? `Round ${number} of ${of}, up close` : "The first round is still running"}</h2>
      <ul className="viz-legend">
        <li data-key="kv">how likely the draft model thought it was</li>
        <li data-key="weights">how likely the large model thinks it is</li>
      </ul>
      <svg viewBox={`0 0 ${W} ${TOP + TALL + 74}`} role="group" aria-label={round ? `Round ${number}: ${round.kept} of ${round.guesses.length} guesses kept` : "No round is finished yet"}>
        <text className="ah-note" x={0} y={16}>
          the guess
        </text>
        <path className="chart-grid" d={`M${left} ${TOP} H${W}`} />
        <path className="chart-ref" d={`M${left} ${TOP + TALL} H${W}`} />
        <text className="chart-tick" x={left - 8} y={TOP + 4} textAnchor="end">
          100%
        </text>
        <text className="chart-tick" x={left - 8} y={TOP + TALL + 4} textAnchor="end">
          0
        </text>
        {rows.map((r) => (
          <text key={r.name} className="ah-note" x={0} y={r.y}>
            {r.name}
          </text>
        ))}
        {round?.guesses.map((g, i) => {
          const x = left + i * pitch;
          const mid = x + pitch / 2;
          const word = models.words[g.token]!;
          const label = `${after(g.context)}, “${word}”: ${pct(g.draft)} for the draft model, ${pct(g.large)} for the large one`;
          return (
            <g key={i} className="spec-guess" data-unread={g.roll === null ? "" : undefined} aria-pressed={i === on} aria-label={`${label}. ${g.roll === null ? "Not checked" : g.kept ? "Kept" : "Thrown out"}`} onPointerMove={tip.show(label)} onPointerLeave={tip.hide} {...button(() => onPick(i))}>
              <text className="spec-word" data-out={g.roll !== null && !g.kept ? "" : undefined} x={mid} y={16} textAnchor="middle">
                {word}
              </text>
              {bars(x, g.draft, g.large)}
              {g.roll === null ? null : (
                <>
                  <text className="spec-number" x={mid} y={rows[0]!.y} textAnchor="middle">
                    {g.chance >= 1 ? "any" : `< ${pct(g.chance)}`}
                  </text>
                  <text className="spec-number" x={mid} y={rows[1]!.y} textAnchor="middle">
                    {pct(g.roll)}
                  </text>
                </>
              )}
              <text className="spec-verdict" data-out={g.roll !== null && !g.kept ? "" : undefined} x={mid} y={rows[2]!.y} textAnchor="middle">
                {g.roll === null ? "skipped" : g.kept ? "✓ kept" : "✗ out"}
              </text>
              <rect className="chart-hit" x={x + 1} y={1} width={pitch - 2} height={TOP + TALL + 71} />
            </g>
          );
        })}
        {round ? (
          <g>
            <text className="spec-word" x={left + (k + 0.5) * pitch} y={16} textAnchor="middle">
              {models.words[round.own]}
            </text>
            {bars(left + k * pitch, null, ownOdds)}
            <text className="spec-verdict" x={left + (k + 0.5) * pitch} y={rows[2]!.y} textAnchor="middle">
              {missed ? "+ redrawn" : k ? "+ bonus" : "+ written"}
            </text>
          </g>
        ) : null}
      </svg>
      {tip.node}
    </div>
  );
}

/* ── Why the odds do not change ──────────────────────────────────────── */

const DRAWS = 5000;

function Origin({ models, draft, context }: { models: SpecModels; draft: SpecDraft; context: readonly [number, number] }) {
  const tip = useTooltip();
  const [before, last] = context;
  const rows = React.useMemo(() => {
    const [p, q] = [models.odds("large", before, last), models.odds(draft, before, last)];
    const { kept, redrawn } = specOutcome(p, q);
    const drawn = p.map(() => 0);
    const random = seededRandom(11);
    for (let i = 0; i < DRAWS; i++) {
      const r = specRound(models, draft, 1, [before, last], random);
      drawn[r.kept ? r.guesses[0]!.token : r.own]! += 1 / DRAWS;
    }
    const order = p.map((_, i) => i).sort((a, b) => p[b]! - p[a]! || q[b]! - q[a]!);
    const row = (name: string, ids: readonly number[]) => {
      const sum = (list: readonly number[]) => ids.reduce((s, i) => s + list[i]!, 0);
      return { name, guess: sum(q), large: sum(p), kept: sum(kept), redrawn: sum(redrawn), drawn: sum(drawn) };
    };
    return [...order.slice(0, 5).map((i) => row(models.words[i]!, [i])), row(`${order.length - 5} others`, order.slice(5))];
  }, [models, draft, before, last]);
  const eased = useEased(rows.flatMap((r) => [r.guess, r.kept, r.redrawn, r.large]));
  const HIGH = 25;
  const [A, B, wide] = [104, 330, 190];
  const wideB = 240;
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">
        Where the next word comes from <span className="tag">calculated</span>
      </h2>
      <ul className="viz-legend">
        <li data-key="kv">a guess that was kept</li>
        <li data-key="weights">redrawn after a rejection</li>
        <li data-key="spec-truth">the large model on its own</li>
      </ul>
      <svg viewBox={`0 0 ${W} ${26 + rows.length * HIGH}`} role="img" aria-label={`After “${models.words[before]} ${models.words[last]}”. ${rows.map((r) => `${r.name}: kept ${pct(r.kept)}, redrawn ${pct(r.redrawn)}, large model ${pct(r.large)}`).join(". ")}.`}>
        <text className="ah-name" x={0} y={12}>
          … {models.words[before]} {models.words[last]}
        </text>
        <text className="ah-name" x={A} y={12}>
          the draft model guesses
        </text>
        <text className="ah-name" x={B} y={12}>
          what gets written
        </text>
        <text className="ah-name" x={W} y={12} textAnchor="end">
          in {n(DRAWS)} draws
        </text>
        {rows.map((r, i) => {
          const y = 24 + i * HIGH;
          const [guess, kept, redrawn, large] = [0, 1, 2, 3].map((j) => eased[i * 4 + j] ?? 0) as [number, number, number, number];
          return (
            <g key={i} onPointerMove={tip.show(`${r.name}: ${(r.kept * 100).toFixed(1)}% kept + ${(r.redrawn * 100).toFixed(1)}% redrawn = ${(r.large * 100).toFixed(1)}%, the large model's odds`)} onPointerLeave={tip.hide}>
              <rect className="chart-hit" x={0} y={y - 3} width={W} height={HIGH} />
              <text className="spec-word" x={0} y={y + 13}>
                {r.name}
              </text>
              <rect className="spec-draft" x={A} y={y + 2} width={guess * wide} height={14} opacity={0.55} />
              <text className="spec-number" x={A + guess * wide + 6} y={y + 13}>
                {pct(r.guess)}
              </text>
              <rect className="mem-kv" x={B} y={y + 2} width={kept * wideB} height={14} />
              <rect className="mem-weights" x={B + kept * wideB} y={y + 2} width={redrawn * wideB} height={14} />
              <path className="spec-truth" d={`M${B + large * wideB} ${y - 1} V${y + 19}`} />
              <text className="spec-number" x={B + large * wideB + 8} y={y + 13}>
                {pct(r.large)}
              </text>
              <text className="spec-number" x={W} y={y + 13} textAnchor="end">
                {(r.drawn * 100).toFixed(1)}%
              </text>
            </g>
          );
        })}
      </svg>
      <p className="viz-axis-text">Orange plus blue always ends on the mark, whichever model guesses. Click a guess in the round above to see the odds at that word.</p>
      {tip.node}
    </div>
  );
}

/* ── How many guesses are worth it ───────────────────────────────────── */

function SpeedChart({ design, onPick }: { design: Design; onPick: (k: number) => void }) {
  const tip = useTooltip();
  const H = 216;
  const M = { left: 40, right: 74, top: 12, bottom: 38 };
  const value = (draft: SpecDraft, k: number) => specSpeedup(surveyOf(design.text, draft), draft, guessesOf({ k, adapt: design.adapt }, design.requests), design.requests);
  const target = DRAFTS.flatMap((draft) => Array.from({ length: MOST + 1 }, (_, k) => value(draft, k)));
  const eased = useEased(target);
  const top = 5;
  const x = (k: number) => M.left + (k / MOST) * (W - M.left - M.right);
  const y = (v: number) => H - M.bottom - (v / top) * (H - M.top - M.bottom);
  const at = (d: number, k: number) => eased[d * (MOST + 1) + k]!;
  // Labels at the line ends, pushed apart when they would overlap.
  const ends = DRAFTS.map((draft, d) => ({ draft, y: y(at(d, MOST)) })).sort((a, b) => a.y - b.y);
  ends.forEach((e, i) => (e.y = i ? Math.max(e.y, ends[i - 1]!.y + 14) : e.y));
  const spill = Math.max(0, ends.at(-1)!.y - (H - M.bottom));
  const pointed = (e: React.PointerEvent | React.MouseEvent) => {
    const box = e.currentTarget.getBoundingClientRect();
    return Math.round(Math.min(1, Math.max(0, (e.clientX - box.left) / box.width)) * MOST);
  };
  const mine = DRAFTS.indexOf(design.draft);
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">
        How many guesses are worth it? <span className="tag">long run</span>
      </h2>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Speed for 0 to ${MOST} guesses, ${plural(design.requests, "request")} in each pass. ${NAME[design.draft]} draft: ${Array.from({ length: MOST + 1 }, (_, k) => times(value(design.draft, k))).join(", ")}.`}>
        {[0, 1, 2, 3, 4, 5].map((v) => (
          <g key={v}>
            <path className={v === 1 ? "chart-ref" : "chart-grid"} d={`M${M.left} ${y(v)} H${W - M.right}`} />
            <text className="chart-tick" x={M.left - 8} y={y(v) + 4} textAnchor="end">
              {v}×
            </text>
          </g>
        ))}
        {Array.from({ length: MOST + 1 }, (_, k) => (
          <text key={k} className="chart-tick" x={x(k)} y={H - M.bottom + 16} textAnchor="middle">
            {k}
          </text>
        ))}
        <text className="viz-axis-note" x={x(MOST / 2)} y={H - 4} textAnchor="middle">
          guesses per round
        </text>
        <text className="chart-ref-text" x={x(MOST) - 4} y={y(1) + (at(mine, MOST) < 1.05 ? -6 : 14)} textAnchor="end">
          one at a time
        </text>
        {[...DRAFTS.keys()]
          .sort((a, b) => Number(a === mine) - Number(b === mine))
          .map((d) => (
            <path key={d} className="spec-line" data-on={d === mine ? "" : undefined} d={Array.from({ length: MOST + 1 }, (_, k) => `${k ? "L" : "M"}${x(k).toFixed(1)} ${y(at(d, k)).toFixed(1)}`).join(" ")} />
          ))}
        <circle className="chart-dot" data-series="1" cx={x(design.k)} cy={y(at(mine, design.k))} r={5.5} />
        {ends.map((e) => (
          <text key={e.draft} className="spec-end" data-on={e.draft === design.draft ? "" : undefined} x={W - M.right + 8} y={e.y - spill + 4}>
            {NAME[e.draft]}
          </text>
        ))}
        <rect
          className="chart-hit"
          style={{ cursor: "pointer" }}
          x={M.left}
          y={M.top}
          width={W - M.left - M.right}
          height={H - M.top - M.bottom}
          onPointerMove={(e) => {
            const k = pointed(e);
            tip.show(`${k === 1 ? "1 guess" : `${k} guesses`}: ${DRAFTS.map((d) => `${NAME[d].toLowerCase()} ${times(value(d, k))}`).join(", ")}`)(e);
          }}
          onPointerLeave={tip.hide}
          onClick={(e) => onPick(pointed(e))}
        />
      </svg>
      {tip.node}
    </div>
  );
}
