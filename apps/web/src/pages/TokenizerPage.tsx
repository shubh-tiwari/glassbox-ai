import * as React from "react";
import { bytesText, encodeText, learnTokenizer, textBytes, tokenBytes, TOKENIZER_TESTS, type SplitRule, type TextId, type TokenizerDesign, type TokenMerge } from "@glassbox/inference-core";
import { Segmented, Slider } from "../components/controls";
import { Lesson, type LessonStep } from "../components/Lesson";
import { useTooltip } from "../components/Tooltip";
import { PlayerBar, usePlayer } from "../components/motion";
import { VisualizerPage } from "../components/VisualizerPage";
import { EXERCISES } from "../practice-files";
import { TOKENIZER_STAGE } from "../study/tokenizer";
import { go } from "../study/route";
import "./viz.css";
import "./tokenizer.css";

const NAMES: Readonly<Record<TextId, string>> = { english: "English", german: "German", hindi: "Hindi", code: "Python" };
const IDS = Object.keys(NAMES) as TextId[];
const RULES: Readonly<Record<SplitRule, string>> = { none: "No", letters: "Letters", scripts: "All scripts" };
const OPEN: TokenizerDesign = { texts: ["english"], rule: "letters", digits: false, merges: 100 };
const ALL: TokenizerDesign = { ...OPEN, texts: IDS, merges: 300 };
const NUMBERS = ["2023", "2024", "2025", "2026", "125000", "127000"];
const same = (a: TokenizerDesign, b: TokenizerDesign) => a.texts.join() === b.texts.join() && a.rule === b.rule && a.digits === b.digits && a.merges === b.merges;
const cost = (id: TextId, merges: readonly TokenMerge[], design: TokenizerDesign, size: number) => encodeText(TOKENIZER_TESTS[id], merges, design, size).length;

/** A token as text, with spaces made visible. Half a letter is shown as its bytes. */
function show(id: number, merges: readonly TokenMerge[]): { text: string; raw: boolean } {
  const bytes = tokenBytes(id, merges);
  const text = bytesText(bytes);
  if (text === null) return { text: bytes.map((b) => b.toString(16).toUpperCase().padStart(2, "0")).join(" "), raw: true };
  return { text: text.replaceAll(" ", "␣").replaceAll("\n", "↵"), raw: false };
}

export function TokenizerPage({ tab }: { tab: string | null }) {
  const player = usePlayer(14);
  const [design, setDesign] = React.useState<TokenizerDesign>(OPEN);
  const [text, setText] = React.useState(TOKENIZER_TESTS.english);
  const [picked, setPicked] = React.useState<number | null>(null);
  const change = (patch: Partial<TokenizerDesign>) => (player.finish(), setPicked(null), setDesign((d) => ({ ...d, ...patch })));

  const merges = React.useMemo(() => learnTokenizer(design), [design]);
  const size = merges.length;
  // The first merges matter most, so the clock starts slowly.
  const at = size * player.t ** 2.2;
  const done = Math.floor(at);
  const costs = React.useMemo(() => Object.fromEntries(IDS.map((id) => [id, cost(id, merges, design, size)])) as Record<TextId, number>, [merges, design, size]);
  const tokens = React.useMemo(() => encodeText(text, merges, design, done), [text, merges, design, done]);
  const patterns = React.useMemo(() => new Set(Array.from({ length: 100 }, (_, i) => encodeText(` ${2000 + i}`, merges, design).map((id) => tokenBytes(id, merges).length).join())).size, [merges, design]);
  const dearest = Math.max(costs.german, costs.hindi) / costs.english;

  const preset = (label: string, d: TokenizerDesign, sample: TextId = "english") => ({
    label,
    run: () => (setDesign(d), setText(TOKENIZER_TESTS[sample]), setPicked(null), player.show(0, 1)),
    on: same(design, d) && text === TOKENIZER_TESTS[sample],
  });

  const goals = [
    { text: "German and Hindi cost at most 1.3 times English", now: `${dearest.toFixed(2)}×`, ok: dearest <= 1.3 },
    { text: "the English text takes at most 66 tokens", now: String(costs.english), ok: costs.english <= 66 },
    { text: "the Python text takes at most 45 tokens", now: String(costs.code), ok: costs.code <= 45 },
    { text: "all years from 2000 to 2099 are cut the same way", now: patterns === 1 ? "yes" : `${patterns} ways`, ok: patterns === 1 },
    { text: "at most 560 entries in the vocabulary", now: String(256 + size), ok: 256 + size <= 560 },
  ];

  const steps: LessonStep[] = [
    {
      title: "Join the pair you see most",
      body: (
        <>
          <p>
            A model reads numbers, not letters. The simplest start is <b>bytes</b>: 256 of them can write any text, but one letter at a time is slow and expensive.
          </p>
          <p>
            <b>Byte-pair encoding</b> counts which two neighbours appear together most often and joins them into a new token. Then it counts again. Common words soon have a token of their own.
          </p>
        </>
      ),
      tries: [preset("20 merges", { ...OPEN, merges: 20 }), preset("100 merges", OPEN)],
      watch: "The first pair is h + e, seen 45 times. The text below was not used for training: it shrinks from 156 bytes to 64 tokens with 100 merges.",
    },
    {
      title: "Never an unknown word",
      body: (
        <>
          <p>To cut up new text, the merges are replayed in the order they were learned. Nothing is looked up in a dictionary.</p>
          <p>A word it has often seen is one token. A rare one falls into parts, down to single bytes if it must. So there is no text it cannot write.</p>
        </>
      ),
      tries: [preset("English text", OPEN), preset("Python, never seen", OPEN, "code")],
      watch: "This tokenizer has only read English. The Python text still works, but 128 bytes become 106 tokens. Type your own words into the box, and add a spelling mistake.",
    },
    {
      title: "Other languages pay more",
      body: (
        <>
          <p>The vocabulary holds what the training text was made of. Everybody else pays for more tokens: a higher bill, slower answers, and less room in the context.</p>
          <p>Hindi starts far behind, because each of its letters takes 3 bytes.</p>
        </>
      ),
      tries: [preset("English only", OPEN, "hindi"), preset("All four texts", ALL, "hindi")],
      watch: "The same message takes 64 tokens in English and 330 in Hindi, 5.2 times as many. Trained on all four texts with 300 merges it is 63 and 99.",
    },
    {
      title: "A rule written for English",
      body: (
        <>
          <p>Text is first cut into words, so that no token reaches across two of them. But what is a word? GPT-2 said: a run of letters.</p>
          <p>In Hindi, most vowels are signs attached to a letter, and Unicode calls them marks. That rule cuts words apart at each of them, and no merge can ever repair it.</p>
        </>
      ),
      tries: [preset("Letters", ALL, "hindi"), preset("All scripts", { ...ALL, rule: "scripts" }, "hindi"), preset("No cutting", { ...ALL, rule: "none" }, "hindi")],
      watch: "Counting marks as part of the word brings the Hindi text from 99 to 80 tokens. Without any cutting, look at the last tokens learned: whole phrases that were only seen twice.",
    },
    {
      title: "Numbers need a rule too",
      body: (
        <>
          <p>Merges follow frequency, not place value. A year that was in the training text becomes one token, and the next year becomes two. A model then has to learn sums on numbers that are cut differently every time.</p>
          <p>Many newer tokenizers therefore fix the cut: every digit alone, or groups of three.</p>
        </>
      ),
      tries: [preset("Merge digits", ALL), preset("Digits alone", { ...ALL, digits: true })],
      watch: "Look at “How numbers are cut”: 2024 is one token, but 2026 is 202 + 6. With digits alone, all years look alike, and the price is more tokens per number.",
    },
  ];

  return (
    <VisualizerPage
      route="tokenizer"
      tab={tab}
      name="Tokenizer trainer"
      title="Teach it where words begin."
      lede="Before a model reads anything, text is cut into tokens. Train a tokenizer in your browser, and see who pays when it has only read English."
      code={{
        title: "Byte-pair encoding, in Python",
        body: (
          <>
            <code>count_pairs</code> and <code>merge</code> are the two steps, <code>train</code> repeats them, <code>encode</code> replays them on new text, and <code>decode</code> turns tokens back into text. This is the reference answer to the
            exercise in the Practice tab, so try that first if you want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.tokenizer}
      questions={TOKENIZER_STAGE.questions}
      compute={TOKENIZER_STAGE.compute}
    >
      {(learning) => (
        <>
          <div className="lab" data-learning={learning ? "" : undefined}>
            <aside className="panel controls" aria-label="The tokenizer">
              <div className="ctl" role="group" aria-label="Train on">
                <div className="ctl-head">
                  <span>Train on</span>
                </div>
                <div className="seg tok-texts">
                  {IDS.map((id) => {
                    const on = design.texts.includes(id);
                    return (
                      <button key={id} type="button" aria-pressed={on} disabled={on && design.texts.length === 1} title={on && design.texts.length === 1 ? "It needs at least one text" : undefined} onClick={() => change({ texts: IDS.filter((t) => (t === id ? !on : design.texts.includes(t))) })}>
                        {NAMES[id]}
                      </button>
                    );
                  })}
                </div>
              </div>
              <Slider label="Merges" value={design.merges} min={0} max={400} step={20} onChange={(m) => change({ merges: m })} hint={size < design.merges ? `Stopped at ${size}: no pair appears twice.` : "Each one adds a token."} />
              <Segmented label="Cut into words first" value={design.rule} options={(Object.keys(RULES) as SplitRule[]).map((value) => ({ value, label: RULES[value], title: { none: "Tokens may reach across words", letters: "A word is a run of letters", scripts: "Vowel signs and accents belong to the word" }[value] }))} onChange={(rule) => change({ rule })} />
              <Segmented label="Digits" value={design.digits ? "alone" : "merge"} options={[{ value: "merge", label: "May merge" }, { value: "alone", label: "Stay alone" }]} onChange={(v) => change({ digits: v === "alone" })} />
              <div className="tries">
                <button type="button" className="try" onClick={() => (setDesign(OPEN), setText(TOKENIZER_TESTS.english), setPicked(null), player.show(0, 1))}>
                  Reset
                </button>
              </div>
            </aside>

            <section className="viz-main" aria-label="Training the tokenizer">
              <PlayerBar player={player} label="Training">
                {done} of {size} merges · vocabulary <b>{256 + done}</b> · this text takes <b>{tokens.length} tokens</b>
              </PlayerBar>
              <TextFigure text={text} onText={setText} tokens={tokens} merges={merges} at={at} />
              <div className="viz-pair">
                <PairFigure merges={merges} at={at} />
                <NumberFigure merges={merges} design={design} done={done} />
              </div>
              <CostChart merges={merges} design={design} at={at} />
              <dl className="viz-stats">
                <div>
                  <dt>Same message, English</dt>
                  <dd>
                    {costs.english} tokens
                    <small>{(textBytes(TOKENIZER_TESTS.english).length / costs.english).toFixed(1)} bytes in each</small>
                  </dd>
                </div>
                <div data-status={costs.german / costs.english > 1.3 ? "bad" : undefined}>
                  <dt>In German</dt>
                  <dd>
                    {costs.german} tokens
                    <small>{(costs.german / costs.english).toFixed(2)} times English</small>
                  </dd>
                </div>
                <div data-status={costs.hindi / costs.english > 1.3 ? "bad" : undefined}>
                  <dt>In Hindi</dt>
                  <dd>
                    {costs.hindi} tokens
                    <small>{(costs.hindi / costs.english).toFixed(2)} times English</small>
                  </dd>
                </div>
                <div>
                  <dt>Vocabulary</dt>
                  <dd>
                    {256 + size}
                    <small>256 bytes and {size} merges</small>
                  </dd>
                </div>
              </dl>
              <VocabularyFigure merges={merges} done={done} picked={picked} onPick={setPicked} />
            </section>

            {learning ? <Lesson label="Lesson: tokenizer trainer" steps={steps} onClose={() => go("tokenizer")} /> : null}
          </div>
          <div className="below">
            <section className="panel" aria-labelledby="tok-goals">
              <h2 id="tok-goals">
                Fair to everyone: {goals.filter((g) => g.ok).length} of {goals.length} goals met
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
              <p className="viz-axis-text">Always measured on the four test texts, which were not used for training. Once it passes, take German out of the training. Who else gets cheaper?</p>
            </section>
            <section className="panel" aria-labelledby="tok-paper">
              <h2 id="tok-paper">
                Why not a huge vocabulary? <span className="tag">calculated</span>
              </h2>
              <dl className="viz-facts">
                <dt>table</dt>
                <dd>
                  Every token needs its own row in the model. 128,000 tokens × 4,096 numbers × 2 bytes = <b>1.05 GB</b>, and often once more for the output
                </dd>
                <dt>practice</dt>
                <dd>A token that is rare in training stays badly trained. The model hardly knows what it means</dd>
                <dt>gain</dt>
                <dd>Each doubling saves less: the frequent pairs are joined first</dd>
                <dt>for life</dt>
                <dd>The tokenizer is fixed before the model is trained. Changing it later means training the model again</dd>
                <dt>simplified</dt>
                <dd>Real tokenizers train on gigabytes and learn 30,000 to 250,000 merges. These texts are about a page each, so the numbers are smaller. The method is the real one</dd>
              </dl>
            </section>
          </div>
        </>
      )}
    </VisualizerPage>
  );
}

/* ── The text, cut into tokens ───────────────────────────────────────── */

const SHOWN = 330;

function TextFigure({ text, onText, tokens, merges, at }: { text: string; onText: (text: string) => void; tokens: readonly number[]; merges: readonly TokenMerge[]; at: number }) {
  const tip = useTooltip();
  const id = React.useId();
  // While a merge is on its way, its pair lights up. Then the two become one.
  const next = at < merges.length ? merges[Math.floor(at)]! : null;
  const fresh = next && at >= 1 ? 255 + Math.floor(at) : null;
  const marked = new Set<number>();
  if (next && at % 1 > 0.4)
    for (let i = 0; i + 1 < tokens.length; i++)
      if (tokens[i] === next.left && tokens[i + 1] === next.right) {
        marked.add(i).add(i + 1);
        i++;
      }
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">
        <label htmlFor={id}>A text it has never seen. Pick one, or type your own</label>
      </h2>
      <div className="tries tok-samples">
        {IDS.map((t) => (
          <button key={t} type="button" className="try" aria-pressed={text === TOKENIZER_TESTS[t]} onClick={() => onText(TOKENIZER_TESTS[t])}>
            {NAMES[t]}
          </button>
        ))}
      </div>
      <textarea id={id} className="query-input tok-input" rows={3} maxLength={400} spellCheck={false} value={text} onChange={(e) => onText(e.target.value)} />
      <ul className="viz-legend">
        <li data-tok="plain">a token</li>
        <li data-tok="fresh">just joined</li>
        <li data-tok="next">the next pair to join</li>
        <li data-tok="raw">part of a letter, as bytes</li>
      </ul>
      <div className="tok-text" role="group" aria-label={`${tokens.length} tokens`}>
        {tokens.slice(0, SHOWN).map((token, i) => {
          const { text: label, raw } = show(token, merges);
          return (
            <span key={i} data-raw={raw ? "" : undefined} data-fresh={token === fresh ? "" : undefined} data-next={marked.has(i) ? "" : undefined} data-odd={i % 2 ? "" : undefined} onPointerMove={tip.show(`Token ${token}${token < 256 ? ", a single byte" : `, ${tokenBytes(token, merges).length} bytes`}`)} onPointerLeave={tip.hide}>
              {label}
            </span>
          );
        })}
        {tokens.length > SHOWN ? <em>… and {tokens.length - SHOWN} more</em> : null}
      </div>
      <p className="viz-axis-text">␣ is a space, ↵ a new line. A space belongs to the word after it.</p>
      {tip.node}
    </div>
  );
}

/* ── Which pair is next ──────────────────────────────────────────────── */

function PairFigure({ merges, at }: { merges: readonly TokenMerge[]; at: number }) {
  const step = Math.min(merges.length - 1, Math.floor(at));
  const over = at >= merges.length;
  const now = merges[step];
  const label = (id: number) => show(id, merges).text;
  return (
    <div className="viz-figure">
      <h2 className="viz-figure-title">{merges.length === 0 ? "No merges" : over ? `The last merge, number ${merges.length}` : `Most frequent pairs for merge ${step + 1}`}</h2>
      <ol className="tok-pairs">
        {(now?.top ?? []).map((p, i) => (
          <li key={i} data-first={i === 0 ? "" : undefined}>
            <span>
              {label(p.left)} <i>+</i> {label(p.right)}
            </span>
            <span className="prob-track">
              <span className="tok-count" style={{ width: `${(p.count / now!.top[0]!.count) * 100}%` }} />
            </span>
            <b>{p.count}</b>
          </li>
        ))}
      </ol>
      <p className="viz-axis-text">Counted in the training texts. The first one wins and becomes a token.</p>
    </div>
  );
}

function NumberFigure({ merges, design, done }: { merges: readonly TokenMerge[]; design: TokenizerDesign; done: number }) {
  return (
    <div className="viz-figure">
      <h2 className="viz-figure-title">How numbers are cut</h2>
      <ul className="tok-numbers">
        {NUMBERS.map((n) => (
          <li key={n}>
            <code>{n}</code>
            <span className="tok-text">
              {encodeText(` ${n}`, merges, design, done).map((id, i) => (
                <span key={i} data-odd={i % 2 ? "" : undefined}>
                  {show(id, merges).text}
                </span>
              ))}
            </span>
          </li>
        ))}
      </ul>
      <p className="viz-axis-text">2024, 2025 and 125000 are in the training texts of all three languages. The others are not.</p>
    </div>
  );
}

/* ── What every text costs ───────────────────────────────────────────── */

function CostChart({ merges, design, at }: { merges: readonly TokenMerge[]; design: TokenizerDesign; at: number }) {
  const tip = useTooltip();
  const [W, H] = [764, 230];
  const M = { left: 44, right: 78, top: 14, bottom: 40 };
  const most = Math.max(merges.length, 1);
  const lines = React.useMemo(() => {
    const stops = Array.from({ length: 41 }, (_, i) => Math.round((merges.length * i) / 40)).filter((v, i, a) => v !== a[i - 1]);
    return IDS.map((id) => ({ id, points: stops.map((s) => [s, cost(id, merges, design, s)] as const) }));
  }, [merges, design]);
  const x = (s: number) => M.left + (s / most) * (W - M.left - M.right);
  const y = (v: number) => H - M.bottom - (v / 350) * (H - M.top - M.bottom);
  const value = (points: readonly (readonly [number, number])[]) => {
    const after = points.findIndex(([s]) => s >= at);
    if (after <= 0) return points[after === 0 ? 0 : points.length - 1]![1];
    const [a, b] = [points[after - 1]!, points[after]!];
    return a[1] + ((b[1] - a[1]) * (at - a[0])) / (b[0] - a[0]);
  };
  // Names must not sit on top of each other.
  const names = lines.map((l) => ({ id: l.id, y: y(l.points.at(-1)![1]) })).sort((a, b) => a.y - b.y);
  names.forEach((n, i) => i && (n.y = Math.max(n.y, names[i - 1]!.y + 15)));
  const push = Math.max(0, names.at(-1)!.y - (H - M.bottom + 8));
  names.forEach((n) => (n.y -= push));
  names.forEach((_, i) => {
    const j = names.length - 2 - i;
    if (j >= 0) names[j]!.y = Math.min(names[j]!.y, names[j + 1]!.y - 15);
  });
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">What each text costs, in tokens</h2>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Tokens after training: ${lines.map((l) => `${NAMES[l.id]} ${l.points.at(-1)![1]}`).join(", ")}`}>
        {[0, 100, 200, 300].map((v) => (
          <g key={v}>
            <path className="chart-grid" d={`M${M.left} ${y(v)}H${W - M.right}`} />
            <text className="chart-tick" x={M.left - 7} y={y(v) + 4} textAnchor="end">
              {v}
            </text>
          </g>
        ))}
        {[0, 0.25, 0.5, 0.75, 1].map((f) => (
          <text key={f} className="chart-tick" x={x(f * most)} y={H - M.bottom + 18} textAnchor="middle">
            {merges.length ? Math.round(f * merges.length) : f === 0 ? 0 : ""}
          </text>
        ))}
        <text className="chart-tick" x={(M.left + W - M.right) / 2} y={H - 6} textAnchor="middle">
          merges
        </text>
        {lines.map(({ id, points }) => (
          <g key={id} className="tok-line" data-text={id} onPointerMove={tip.show(`${NAMES[id]}: ${Math.round(value(points))} tokens after ${Math.floor(at)} merges`)} onPointerLeave={tip.hide}>
            <path className="tok-later" d={points.map(([s, v], i) => `${i ? "L" : "M"}${x(s).toFixed(1)} ${y(v).toFixed(1)}`).join("")} />
            <path d={[...points.filter(([s]) => s <= at), [at, value(points)] as const].map(([s, v], i) => `${i ? "L" : "M"}${x(s).toFixed(1)} ${y(v).toFixed(1)}`).join("")} />
            <circle cx={x(at)} cy={y(value(points))} r={5} />
          </g>
        ))}
        {names.map((n) => (
          <text key={n.id} className="tok-name" data-text={n.id} x={W - M.right + 10} y={n.y + 4}>
            {NAMES[n.id]}
          </text>
        ))}
      </svg>
      <p className="viz-axis-text">The English, German and Hindi texts say the same thing. {design.texts.length < IDS.length ? `Trained on ${design.texts.map((t) => NAMES[t]).join(", ")} only.` : "Trained on all four."}</p>
      {tip.node}
    </div>
  );
}

/* ── Everything it has learned ───────────────────────────────────────── */

function VocabularyFigure({ merges, done, picked, onPick }: { merges: readonly TokenMerge[]; done: number; picked: number | null; onPick: (id: number) => void }) {
  const list = merges.slice(0, done);
  const chosen = list.find((m) => m.id === picked) ?? list.at(-1);
  const name = (id: number) => <code>{show(id, merges).text}</code>;
  return (
    <div className="viz-figure">
      <h2 className="viz-figure-title">Tokens it has learned, the newest first</h2>
      <div className="tok-vocabulary" role="group" aria-label="Learned tokens">
        {[...list].reverse().map((m) => {
          const { text, raw } = show(m.id, merges);
          return (
            <button key={m.id} type="button" data-raw={raw ? "" : undefined} aria-pressed={m === chosen} onClick={() => onPick(m.id)}>
              {text}
            </button>
          );
        })}
      </div>
      <p className="viz-axis-text tok-origin">
        {chosen ? (
          <>
            Token {chosen.id}: {name(chosen.id)} = {name(chosen.left)} + {name(chosen.right)}, joined because it was seen {chosen.count} times. Click a token to see how it was made.
          </>
        ) : (
          "Nothing yet: only the 256 bytes."
        )}
      </p>
    </div>
  );
}
