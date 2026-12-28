import * as React from "react";
import { choiceAt, judgeAnswer, ORDERS, schemaParts, schemaProgress, seededRandom, STRUCTURED_TOKENS, tallyAnswers, writeAnswer, type Allow, type OrderId, type StructuredDesign, type StructuredTally, type Verdict, type Working, type Written } from "@glassbox/inference-core";
import { Segmented, Slider } from "../components/controls";
import { Lesson, type LessonStep } from "../components/Lesson";
import { PlayerBar, useEased, usePlayer, type Player } from "../components/motion";
import { VisualizerPage } from "../components/VisualizerPage";
import { EXERCISES } from "../practice-files";
import { go } from "../study/route";
import { STRUCTURED_STAGE } from "../study/structured";
import "./viz.css";
import "./structured.css";

const IDS = Object.keys(ORDERS) as OrderId[];
const NAMES: Readonly<Record<OrderId, string>> = { shirts: "Shirts", nosize: "No size", boxes: "Boxes" };
const ALLOW: Readonly<Record<Allow, string>> = { anything: "Anything", json: "JSON", schema: "Schema" };
const VERDICTS: readonly (readonly [Verdict, string])[] = [
  ["right", "right"],
  ["wrong", "fits, but not true"],
  ["shape", "JSON, but does not fit"],
  ["broken", "not JSON"],
];
const RUNS = 200;
const OPEN: StructuredDesign = { allow: "anything", orNull: false, working: "none", temperature: 1, longest: 60, skip: false };
const SCHEMA: StructuredDesign = { ...OPEN, allow: "schema" };
const HONEST: StructuredDesign = { ...SCHEMA, orNull: true };
const CALM: StructuredDesign = { ...HONEST, working: "first", temperature: 0.4 };
const same = (a: StructuredDesign, b: StructuredDesign) => (Object.keys(a) as (keyof StructuredDesign)[]).every((k) => a[k] === b[k]);
const percent = (n: number) => `${Math.round((n / RUNS) * 100)}%`;
const visible = (token: number) => (token === 0 ? "end" : STRUCTURED_TOKENS[token]!.replaceAll(" ", "␣").replaceAll("\n", "↵"));

export function StructuredPage({ tab }: { tab: string | null }) {
  const player = usePlayer(12);
  const [design, setDesign] = React.useState<StructuredDesign>(OPEN);
  const [order, setOrder] = React.useState<OrderId>("shirts");
  const [seed, setSeed] = React.useState(3);
  const change = (patch: Partial<StructuredDesign>) => (player.finish(), setDesign((d) => ({ ...d, ...patch })));

  const written = React.useMemo(() => writeAnswer(order, design, seededRandom(seed)), [order, design, seed]);
  const at = player.t * written.tokens.length;
  // Each token takes one beat: first the choice, then the token.
  const count = player.t >= 1 ? written.tokens.length : Math.floor(at + 0.35);
  const shown = written.tokens
    .slice(0, count)
    .map((t) => STRUCTURED_TOKENS[t.token])
    .join("");
  const calls = written.tokens.slice(0, count).filter((t) => !t.forced).length;

  const free = design.allow === "anything"; // without rules, no text has only one way on
  const settled = React.useDeferredValue(design);
  const tallies = React.useMemo(() => (Object.keys(ALLOW) as Allow[]).map((allow) => ({ allow, tally: tallyAnswers(order, { ...settled, allow }, RUNS) })), [order, settled]);
  const every = React.useMemo(() => IDS.map((id) => tallyAnswers(id, settled, RUNS)), [settled]);
  const mine = tallies.find((t) => t.allow === settled.allow)!.tally;
  const fits = mine.right + mine.wrong;

  const preset = (label: string, d: StructuredDesign, id: OrderId, s = 3) => ({
    label,
    run: () => (setDesign(d), setOrder(id), setSeed(s), player.show(0, 1)),
    on: same(design, d) && order === id && seed === s,
  });

  const worstFit = Math.min(...every.map((t) => t.right + t.wrong));
  const worstRight = Math.min(...every.map((t) => t.right));
  const meanCalls = every.reduce((s, t) => s + t.calls, 0) / every.length;
  const goals = [
    { text: "every answer fits the schema", now: percent(worstFit), ok: worstFit === RUNS },
    { text: "at least 95% right, for each of the three orders", now: percent(worstRight), ok: worstRight >= RUNS * 0.95 },
    { text: "at most 15 model calls for an answer", now: meanCalls.toFixed(1), ok: meanCalls <= 15 },
    { text: "no answer can run past 40 tokens", now: String(design.longest), ok: design.longest <= 40 },
  ];

  const steps: LessonStep[] = [
    {
      title: "Almost JSON",
      body: (
        <>
          <p>A program should read this answer, so it must be exactly JSON with exactly these fields. The model learned from people, who add “Sure!”, forget a field or write “large”.</p>
          <p>Taking the likeliest token every time gives the same answer each time. It may be a good one, or always the same mistake.</p>
        </>
      ),
      tries: [preset("Ask nicely", OPEN, "shirts"), preset("Temperature 0", { ...OPEN, temperature: 0 }, "shirts"), preset("Same, other order", { ...OPEN, temperature: 0 }, "boxes")],
      watch: "Only 26% of the answers fit. At temperature 0 it is 100% for the shirts, but 0% for the boxes: there the likeliest answer says “small” instead of “S”.",
    },
    {
      title: "Allow only what fits",
      body: (
        <>
          <p>
            The schema becomes a <b>state machine</b>: after each symbol, it knows which ones may follow. Before each choice, tokens that do not fit get a chance of zero. The rest share it.
          </p>
          <p>The model is not changed, and it is not told. It simply cannot go wrong in this way any more.</p>
        </>
      ),
      tries: [preset("Any JSON", { ...OPEN, allow: "json" }, "shirts"), preset("The schema", SCHEMA, "shirts")],
      watch: "Any JSON always parses, but only 45% fit the schema. With the schema, all of them do, and 85% are right. Before, 21% were.",
    },
    {
      title: "Fits is not true",
      body: (
        <>
          <p>This customer never said a size. The model would like to write “null” or “unknown”, but the schema wants S, M or L.</p>
          <p>So all its doubt is thrown away and the rest is stretched to 100%. The program receives a perfect, invented size. Always give the model a way to say that it does not know.</p>
        </>
      ),
      tries: [preset("S, M or L", SCHEMA, "nosize"), preset("Or null", HONEST, "nosize")],
      watch: "Without null, 0% are right, and nothing looks broken. With it, 52% are. The rest is decided one token too early: once a quotation mark is written, null is out of reach.",
    },
    {
      title: "Room to think",
      body: (
        <>
          <p>4 boxes with 12 caps each: the total must be worked out. But a strict schema has no place for that, so the model has to guess the number at once.</p>
          <p>
            Give it a field for its steps, and put it <b>before</b> the answer. Text that comes after a number cannot help to find it.
          </p>
        </>
      ),
      tries: [preset("No steps", HONEST, "boxes"), preset("Steps last", { ...HONEST, working: "last" }, "boxes"), preset("Steps first", { ...HONEST, working: "first" }, "boxes")],
      watch: "Right answers: 27% without steps, 27% with steps at the end, 83% with steps first. It costs 10 more tokens.",
    },
    {
      title: "Skip what is certain",
      body: (
        <>
          <p>
            After the opening brace, only <code>&quot;steps&quot;: &quot;</code> can follow. Why ask a large model? Such text can be written without it, so the structure becomes almost free.
          </p>
          <p>One thing can still break the answer: a limit on its length. Cut in the middle, even perfect JSON is not JSON.</p>
        </>
      ),
      tries: [preset("Ask every time", CALM, "boxes"), preset("Skip", { ...CALM, skip: true }, "boxes"), preset("Limit of 20", { ...CALM, skip: true, longest: 20 }, "boxes")],
      watch: "The same answer takes 28 model calls, or 15 with skipping. With a limit of 20 tokens, 0% can be read. So always check why an answer ended.",
    },
  ];

  return (
    <VisualizerPage
      route="structured-output"
      tab={tab}
      name="Structured output"
      title="Only tokens that fit."
      lede="A program is waiting for JSON, and the model likes to chat. Block every token that breaks the schema, and find out what this cannot fix."
      code={{
        title: "Constrained decoding, in Python",
        body: (
          <>
            <code>Matcher</code> follows a template symbol by symbol, <code>allowed_tokens</code> turns its state into a mask, <code>masked</code> applies it to the chances, and <code>generate</code> writes an answer that always fits. This is the
            reference answer to the exercise in the Practice tab, so try that first if you want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.structuredOutput}
      questions={STRUCTURED_STAGE.questions}
      compute={STRUCTURED_STAGE.compute}
    >
      {(learning) => (
        <>
          <div className="lab" data-learning={learning ? "" : undefined}>
            <aside className="panel controls" aria-label="The rules">
              <Segmented label="Order" value={order} options={IDS.map((value) => ({ value, label: NAMES[value] }))} onChange={(id) => (player.finish(), setOrder(id))} />
              <Segmented label="Allow" value={design.allow} options={(Object.keys(ALLOW) as Allow[]).map((value) => ({ value, label: ALLOW[value], title: { anything: "The model writes what it wants", json: "Any valid JSON object", schema: "Exactly these fields and kinds of values" }[value] }))} onChange={(allow) => change({ allow })} />
              <Segmented label="Size" value={design.orNull ? "null" : "strict"} options={[{ value: "strict", label: "S, M or L" }, { value: "null", label: "or null" }]} onChange={(v) => change({ orNull: v === "null" })} />
              <Segmented label="A field for steps" value={design.working} options={(["none", "first", "last"] as Working[]).map((value) => ({ value, label: value }))} onChange={(working) => change({ working })} />
              <Segmented label="Text with one way on" value={design.skip ? "skip" : "ask"} options={[{ value: "ask", label: "Ask model", disabled: free }, { value: "skip", label: "Skip model", disabled: free }]} onChange={(v) => change({ skip: v === "skip" })} />
              <Slider label="Temperature" value={design.temperature} min={0} max={1.4} step={0.1} display={design.temperature.toFixed(1)} onChange={(temperature) => change({ temperature })} hint={design.temperature === 0 ? "Always the likeliest token." : undefined} />
              <Slider label="Longest answer, in tokens" value={design.longest} min={10} max={80} step={5} onChange={(longest) => change({ longest })} />
              <div className="tries">
                <button type="button" className="try" onClick={() => (setSeed((s) => s + 1), player.show(0, 1))}>
                  Another answer
                </button>
                <button type="button" className="try" onClick={() => (setDesign(OPEN), setOrder("shirts"), setSeed(3), player.show(0, 1))}>
                  Reset
                </button>
              </div>
            </aside>

            <section className="viz-main" aria-label="Writing the answer">
              <PlayerBar player={player} label="Writing">
                {count} tokens · <b>{calls} model calls</b>
              </PlayerBar>
              <WritingFigure order={order} design={design} written={written} count={count} shown={shown} player={player} />
              <div className="viz-pair">
                <ChoiceFigure order={order} design={design} written={written} at={player.t >= 1 ? null : Math.min(written.tokens.length - 1, Math.floor(at))} />
                <ResultFigure order={order} design={design} written={written} finished={player.t >= 1} />
              </div>
              <dl className="viz-stats">
                <div data-status={fits < RUNS ? "bad" : undefined}>
                  <dt>Fits the schema</dt>
                  <dd>
                    {percent(fits)}
                    <small>of {RUNS} answers to this order</small>
                  </dd>
                </div>
                <div data-status={mine.right < RUNS * 0.95 ? "bad" : undefined}>
                  <dt>Right</dt>
                  <dd>
                    {percent(mine.right)}
                    <small>every value is true</small>
                  </dd>
                </div>
                <div>
                  <dt>Model calls</dt>
                  <dd>
                    {mine.calls.toFixed(1)}
                    <small>for {mine.tokens.toFixed(1)} tokens</small>
                  </dd>
                </div>
                <div data-status={mine.right === 0 ? "bad" : undefined}>
                  <dt>Calls per right answer</dt>
                  <dd>
                    {mine.right ? ((mine.calls * RUNS) / mine.right).toFixed(0) : "none right"}
                    <small>if you ask until it is right</small>
                  </dd>
                </div>
              </dl>
              <LadderChart tallies={tallies} allow={settled.allow} order={order} />
            </section>

            {learning ? <Lesson label="Lesson: structured output" steps={steps} onClose={() => go("structured-output")} /> : null}
          </div>
          <div className="below">
            <section className="panel" aria-labelledby="so-goals">
              <h2 id="so-goals">
                Ready for the program: {goals.filter((g) => g.ok).length} of {goals.length} goals met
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
              <p className="viz-axis-text">Always tested on all three orders, {RUNS} answers each. The worst one counts.</p>
            </section>
            <section className="panel" aria-labelledby="so-paper">
              <h2 id="so-paper">
                On paper <span className="tag">calculated</span>
              </h2>
              <dl className="viz-facts">
                <dt>all correct</dt>
                <dd>
                  20 tokens, each fine with 99%: 0.99²⁰ = <b>{(0.99 ** 20 * 100).toFixed(0)}%</b> of the answers. Small slips add up
                </dd>
                <dt>the mask</dt>
                <dd>With 128,000 tokens, it takes 16 KB as one bit each. Keep one for every state, and it is only looked up</dd>
                <dt>nesting</dt>
                <dd>Lists in lists without end need a stack as well as states. This page allows two levels</dd>
                <dt>layout</dt>
                <dd>The schema here fixes the spaces and the order of fields. That is why so much can be skipped</dd>
                <dt>assumed</dt>
                <dd>The model is tiny: it looks 8 tokens back and learned from 400 made-up answers per order. Its bad habits are invented. The state machine and the masking are real</dd>
              </dl>
            </section>
          </div>
        </>
      )}
    </VisualizerPage>
  );
}

/* ── The answer, token by token ──────────────────────────────────────── */

function WritingFigure({ order, design, written, count, shown, player }: { order: OrderId; design: StructuredDesign; written: Written; count: number; shown: string; player: Player }) {
  const parts = schemaParts(design);
  const progress = schemaProgress(shown, design);
  let end = 0;
  return (
    <div className="viz-figure">
      <h2 className="viz-figure-title">From a message to JSON</h2>
      <p className="so-message">“{ORDERS[order].text}”</p>
      <p className="so-label">what the program expects{progress.left !== null ? <b> · the answer has left it</b> : null}</p>
      <div className="so-schema" data-left={progress.left !== null ? "" : undefined}>
        {parts.map((p, i) => (
          <code key={i} data-value={p.fixed ? undefined : ""} data-done={count > 0 && i < progress.part ? "" : undefined} data-now={count > 0 && i === progress.part ? "" : undefined}>
            {p.text}
          </code>
        ))}
      </div>
      <p className="so-label">what the model writes</p>
      <div className="so-text" role="group" aria-label={shown}>
        {written.tokens.slice(0, count).map((t, i) => {
          const start = end;
          end += STRUCTURED_TOKENS[t.token]!.length;
          const slip = progress.left !== null && progress.left >= start && progress.left < end;
          return (
            <button key={i} type="button" data-forced={t.forced ? "" : undefined} data-blocked={t.blocked ? "" : undefined} data-slip={slip ? "" : undefined} aria-label={`Token ${i + 1}: ${visible(t.token)}. Go to this choice`} onClick={() => player.seek((i + 0.4) / written.tokens.length)}>
              {visible(t.token)}
            </button>
          );
        })}
      </div>
      <ul className="viz-legend">
        <li data-so="own">the model chose</li>
        <li data-so="blocked">its favourite was blocked</li>
        <li data-so="forced">written without the model</li>
        <li data-so="slip">leaves the schema</li>
      </ul>
      <p className="viz-axis-text">␣ is a space, ↵ a new line. Click a token to see its choice below.</p>
    </div>
  );
}

/* ── One choice ──────────────────────────────────────────────────────── */

const ROWS = 7;

function ChoiceFigure({ order, design, written, at }: { order: OrderId; design: StructuredDesign; written: Written; at: number | null }) {
  // When finished, show the choice in which the rules changed the most, or else the most open one.
  const step = React.useMemo(() => {
    if (at !== null) return at;
    let best = written.tokens.findIndex((t) => !t.forced);
    written.tokens.forEach((t, i) => {
      if (!t.forced && t.lost > (written.tokens[best]?.lost ?? 0) + 1e-9) best = i;
    });
    return best;
  }, [at, written]);
  const choice = React.useMemo(() => choiceAt(order, design, written, step), [order, design, written, step]);
  const rows = choice ? Array.from(choice.before, (p, id) => ({ id, p })).sort((a, b) => b.p - a.p).slice(0, ROWS) : [];
  // The token that was taken must be in the list, however unlikely it was.
  const taken = written.tokens[step]?.token;
  if (choice && taken !== undefined && !rows.some((r) => r.id === taken)) rows[ROWS - 1] = { id: taken, p: choice.before[taken]! };
  return (
    <div className="viz-figure">
      <h2 className="viz-figure-title">
        {choice ? `The choice of token ${step + 1}` : `Token ${step + 1}: no choice`}
        {at === null && choice ? <span className="tag">{written.tokens[step]!.lost > 0 ? "most blocked" : "the first one"}</span> : null}
      </h2>
      <ul className="viz-legend">
        <li data-so="own">after the rules</li>
        <li data-so="before">before</li>
        <li data-so="gone">blocked</li>
      </ul>
      <ol className="so-choice">
        {rows.map(({ id, p }) => {
          const blocked = choice!.mask !== null && !choice!.mask[id];
          return (
            <li key={id} data-gone={blocked ? "" : undefined} data-taken={id === taken ? "" : undefined}>
              <code>{visible(id)}</code>
              <span className="prob-track">
                <span className="so-after" style={{ width: `${choice!.after[id]! * 100}%` }} />
                <span className="so-before" style={{ width: `${p * 100}%` }} />
              </span>
              <b>{blocked ? "blocked" : `${(choice!.after[id]! * 100).toFixed(choice!.after[id]! < 0.1 ? 1 : 0)}%`}</b>
            </li>
          );
        })}
        {choice ? null : <li className="so-only">Only one text can follow here, so the model is not asked.</li>}
      </ol>
      <p className="viz-axis-text">{choice && !choice.mask ? "Nothing is blocked. ▸ marks the token it took." : choice ? `The rules took away ${(written.tokens[step]!.lost * 100).toFixed(written.tokens[step]!.lost < 0.1 ? 1 : 0)}% of the model's chances here. ▸ marks the token it took.` : "The state machine writes it."}</p>
    </div>
  );
}

/* ── What the program gets ───────────────────────────────────────────── */

function ResultFigure({ order, design, written, finished }: { order: OrderId; design: StructuredDesign; written: Written; finished: boolean }) {
  const { verdict, value } = judgeAnswer(order, written.text, design);
  const want = ORDERS[order].answer;
  const checks = [
    { text: "it can be read as JSON", ok: verdict !== "broken" },
    { text: "it fits the schema", ok: verdict === "right" || verdict === "wrong" },
    { text: "every value is true", ok: verdict === "right" },
  ];
  const say = (v: unknown) => (v === undefined ? "–" : JSON.stringify(v));
  return (
    <div className="viz-figure">
      <h2 className="viz-figure-title">What the program gets</h2>
      <div data-waiting={finished ? undefined : ""} className="so-result">
        <ul className="so-checks">
          {checks.map((c) => (
            <li key={c.text} data-bad={finished && !c.ok ? "" : undefined}>
              <span aria-hidden="true">{finished ? (c.ok ? "✓" : "✗") : "·"}</span>
              {c.text}
            </li>
          ))}
        </ul>
        <table>
          <thead>
            <tr>
              <th scope="col">field</th>
              <th scope="col">answer</th>
              <th scope="col">true</th>
            </tr>
          </thead>
          <tbody>
            {(Object.keys(want) as (keyof typeof want)[]).map((k) => (
              <tr key={k} data-bad={finished && value?.[k] !== want[k] ? "" : undefined}>
                <th scope="row">{k}</th>
                <td>{finished ? say(value?.[k]) : "…"}</td>
                <td>{say(want[k])}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="viz-axis-text">{finished ? (written.ended ? "The model ended the answer itself." : `Cut off at ${written.tokens.length} tokens.`) : "Checked when the answer is complete."}</p>
    </div>
  );
}

/* ── 200 answers under each rule ─────────────────────────────────────── */

function LadderChart({ tallies, allow, order }: { tallies: readonly { readonly allow: Allow; readonly tally: StructuredTally }[]; allow: Allow; order: OrderId }) {
  const [W, H] = [764, 168];
  const LEFT = 92;
  const flat = useEased(tallies.flatMap(({ tally }) => VERDICTS.map(([v]) => tally[v])));
  const x = (n: number) => LEFT + (n / RUNS) * (W - LEFT - 8);
  return (
    <div className="viz-figure">
      <h2 className="viz-figure-title">
        {RUNS} answers under each rule <span className="tag">simulated</span>
      </h2>
      <ul className="viz-legend">
        {VERDICTS.map(([v, label]) => (
          <li key={v} data-so={`v-${v}`}>
            {label}
          </li>
        ))}
      </ul>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={tallies.map(({ allow: a, tally }) => `${ALLOW[a]}: ${VERDICTS.map(([v, label]) => `${percent(tally[v])} ${label}`).join(", ")}`).join(". ")}>
        {tallies.map(({ allow: a, tally }, row) => {
          const y = 6 + row * 44;
          let from = 0;
          return (
            <g key={a} className="so-row" data-on={a === allow ? "" : undefined}>
              <text x={LEFT - 12} y={y + 21} textAnchor="end">
                {ALLOW[a]}
              </text>
              {VERDICTS.map(([v], i) => {
                const n = Math.max(0, flat[row * VERDICTS.length + i] ?? 0);
                const start = from;
                from += n;
                const width = x(from) - x(start) - 2;
                return width > 0 ? (
                  <g key={v}>
                    <rect className="so-bar" data-v={v} x={x(start)} y={y} width={width} height={32} />
                    {width > 40 ? (
                      <text className="so-share" data-v={v} x={x(start) + 8} y={y + 21}>
                        {percent(tally[v])}
                      </text>
                    ) : null}
                  </g>
                ) : null;
              })}
            </g>
          );
        })}
        {[0, 0.25, 0.5, 0.75, 1].map((f) => (
          <text key={f} className="chart-tick" x={x(f * RUNS)} y={H - 8} textAnchor={f === 0 ? "start" : f === 1 ? "end" : "middle"}>
            {f * 100}%
          </text>
        ))}
      </svg>
      <p className="viz-axis-text">The order “{NAMES[order]}”, with your other settings. The bright row is the rule in use.</p>
    </div>
  );
}
