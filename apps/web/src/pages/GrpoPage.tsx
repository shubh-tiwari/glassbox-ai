import * as React from "react";
import { GRPO, GRPO_RUNS, GRPO_START, habitGradient, listedNumbers, runGrpo, testHabits, tryGrpo, type GrpoDesign, type GrpoShot, type SumAttempt, type SumChecker, type SumGroup, type SumLength, type SumLevel, type SumStep } from "@glassbox/inference-core";
import { Segmented, Slider } from "../components/controls";
import { Lesson, type LessonStep } from "../components/Lesson";
import { useTooltip } from "../components/Tooltip";
import { PlayerBar, usePlayer } from "../components/motion";
import { VisualizerPage } from "../components/VisualizerPage";
import { EXERCISES } from "../practice-files";
import { GRPO_STAGE } from "../study/grpo";
import { go } from "../study/route";
import "./viz.css";
import "./grpo.css";

const OPEN: GrpoDesign = { level: "mixed", group: 8, checker: "anywhere", length: "free", steps: 200 };
/** What the lesson starts from. */
const PLAIN: GrpoDesign = { ...OPEN, level: "medium", checker: "exact" };
const SEED = 377;
const GROUPS = [2, 4, 8, 16, 32] as const;
const LEVELS: Readonly<Record<SumLevel, string>> = { easy: "Easy", medium: "Medium", hard: "Hard", mixed: "Mix" };
const LEVEL_NOTES: Readonly<Record<SumLevel, string>> = { easy: "Three numbers, never a carry", medium: "Five numbers", hard: "Fifteen numbers", mixed: "A third of each" };
const CHECKERS: Readonly<Record<SumChecker, string>> = { anywhere: "Number appears", exact: "One answer" };
const LENGTHS: Readonly<Record<SumLength, string>> = { free: "Nobody", all: "All", accepted: "Accepted" };
/** Share of the clock for the first group; the rest is training. */
const FIRST = 0.32;
/** The group on screen changes this often during training, so that it can be read. */
const STOPS = 10;
const ROWS = 8;
const START = testHabits(GRPO_START);
const pct = (x: number) => `${Math.round(x * 100)}%`;
const fine = (x: number) => (x > 0 && x < 0.01 ? "under 1%" : pct(x));
const two = (x: number) => (Math.abs(x) < 0.005 ? "0" : x.toFixed(2)).replace("-", "−");
const signed = (x: number) => (x > 0.005 ? `+${two(x)}` : two(x));
const whole = (x: number) => x.toLocaleString("en-US");
const same = (a: GrpoDesign, b: GrpoDesign) => (Object.keys(OPEN) as (keyof GrpoDesign)[]).every((k) => a[k] === b[k]);

export function GrpoPage({ tab }: { tab: string | null }) {
  const player = usePlayer(16);
  const [design, setDesign] = React.useState<GrpoDesign>(OPEN);
  const [seed, setSeed] = React.useState(SEED);
  const [picked, setPicked] = React.useState<number | null>(null);
  const change = (patch: Partial<GrpoDesign>) => (player.finish(), setPicked(null), setDesign((d) => ({ ...d, ...patch })));

  const shots = React.useMemo(() => runGrpo(design, seed), [design, seed]);
  const later = React.useDeferredValue(design);
  const tried = React.useMemo(() => tryGrpo(later), [later]);

  const first = player.t < FIRST;
  const step = first ? 0 : ((player.t - FIRST) / (1 - FIRST)) * design.steps;
  const shot = shots[Math.floor(step)]!;
  const last = shots.at(-1)!;
  const every = design.steps / STOPS;
  const shown = shots[Math.floor(Math.floor(step / every + 1e-9) * every)]!;
  const { attempts } = shown.group;
  // Read the first accepted answer, unless the reader has picked one.
  const reading = picked !== null && picked < Math.min(ROWS, attempts.length) ? picked : Math.max(0, attempts.slice(0, ROWS).findIndex((a) => a.accepted));
  const checked = design.steps * GRPO.answers;
  const practice = recent(shots, design.steps);

  const preset = (label: string, d: Partial<GrpoDesign>, until = 1) => {
    const goal = { ...PLAIN, ...d };
    return { label, run: () => (setDesign(goal), setSeed(SEED), setPicked(null), player.show(0, until)), on: same(design, goal) && seed === SEED };
  };

  const goals = [
    { text: "76% right on new sums, on average", now: pct(tried.right), ok: tried.right >= 0.76 },
    { text: "75% right even in the worst run", now: pct(tried.worst), ok: tried.worst >= 0.75 },
    { text: "at most 80 tokens per answer", now: tried.tokens.toFixed(0), ok: tried.tokens <= 80 },
    { text: "at most 8,000 answers written for training", now: whole(checked), ok: checked <= 8000 },
  ];

  const steps: LessonStep[] = [
    {
      title: "Compare answers to one question",
      body: (
        <>
          <p>
            Some tasks can be checked by a program: a sum, a proof, a test for code. Then nobody has to compare answers, and no reward model is needed. The model writes a <b>group</b> of answers, and each is right or wrong.
          </p>
          <p>
            The <b>advantage</b> of an answer is its reward minus the mean of its group, divided by the spread. Whatever the better ones did becomes more likely.
          </p>
        </>
      ),
      tries: [preset("One group of 8", {}, FIRST - 0.001)],
      watch: "Two of 8 are right. They get +1.73, the others −0.58. One was lucky in the head, the other wrote its carries down.",
    },
    {
      title: "Thinking on paper pays",
      body: (
        <>
          <p>This model can already add. But in its head it forgets two carries out of three. Written out, a step is nearly always right.</p>
          <p>Nobody tells it to write. Answers with written steps are right more often, so that habit grows. This is how reasoning models came to write long thoughts.</p>
        </>
      ),
      tries: [preset("200 steps", {})],
      watch: "From 12% to 81% right on new sums. It writes out 99% of the carries instead of 10%, and its answers grow from 33 to 85 tokens.",
    },
    {
      title: "A group must disagree",
      body: (
        <>
          <p>If all 8 answers are wrong, each one is exactly average. Nothing is learned. The same goes for 8 right ones.</p>
          <p>So questions must be hard, but not too hard. Larger groups help with hard ones: among 32 tries, one may succeed.</p>
        </>
      ),
      tries: [preset("Easy", { level: "easy" }), preset("Hard", { level: "hard" }), preset("Hard, groups of 32", { level: "hard", group: 32 })],
      watch: "Easy sums reach 95% accepted, but teach nothing about carries: still 12% on the test. Hard ones end at 16%, since only 1 group in 20 can teach at the start. With 32 answers it is 1 in 4, and it ends at 80%.",
    },
    {
      title: "It learns what you check",
      body: (
        <>
          <p>A lazy checker looks whether the right number appears somewhere. A model that lists four numbers then passes without adding better.</p>
          <p>It finds this by accident, and training does the rest. Unlike a reward model, a checker can be made exact. That is worth the effort.</p>
        </>
      ),
      tries: [preset("One answer", { level: "mixed" }), preset("Number appears", { level: "mixed", checker: "anywhere" })],
      watch: "With an exact check, 79% are really right. With the lazy one, 88% are accepted and 5% are right. Pick an answer in the last group and read it.",
    },
    {
      title: "Who pays for length?",
      body: (
        <>
          <p>Long answers cost time and money, so take a little reward away for each token. But in a group where all are wrong, the shortest is now the best. The model learns to be brief before it learns to be right.</p>
          <p>Charge only accepted answers, and that trap is gone.</p>
        </>
      ),
      tries: [preset("Nobody", { level: "mixed" }), preset("All", { level: "mixed", length: "all" }), preset("Accepted", { level: "mixed", length: "accepted" })],
      watch: "If all pay, answers shrink to 20 tokens and 10% are right. If only accepted ones pay, 78% are right with 77 tokens instead of 84: it stops writing out the easy steps.",
    },
  ];

  return (
    <VisualizerPage
      route="grpo"
      tab={tab}
      name="GRPO for reasoning"
      title="Try eight times, learn from the difference."
      lede="A model answers the same sum again and again, and a program checks it. Watch it discover that writing things down helps, or that cheating does."
      code={{
        title: "GRPO, in NumPy",
        body: (
          <>
            <code>reward</code> checks an answer, <code>advantages</code> compares it with its group, <code>grpo_loss</code> adds the clip and the KL penalty of the real method, and <code>update</code> teaches a small policy when to write out its steps. This is the
            reference answer to the exercise in the Practice tab, so try that first if you want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.grpo}
      questions={GRPO_STAGE.questions}
      compute={GRPO_STAGE.compute}
    >
      {(learning) => (
        <>
          <div className="lab" data-learning={learning ? "" : undefined}>
            <aside className="panel controls" aria-label="The training">
              <Segmented label="Sums to practise" value={design.level} options={(Object.keys(LEVELS) as SumLevel[]).map((value) => ({ value, label: LEVELS[value], title: LEVEL_NOTES[value] }))} onChange={(level) => change({ level })} />
              <Slider label="Answers per question" value={GROUPS.indexOf(design.group as 8)} min={0} max={GROUPS.length - 1} display={String(design.group)} onChange={(i) => change({ group: GROUPS[i]! })} hint={`${GRPO.answers / design.group} question${design.group === GRPO.answers ? "" : "s"} × ${design.group} = ${GRPO.answers} per step.`} />
              <Segmented label="Accept an answer if" value={design.checker} options={(Object.keys(CHECKERS) as SumChecker[]).map((value) => ({ value, label: CHECKERS[value], title: { anywhere: "The right number is somewhere in the answer", exact: "It gives one number, and that is right" }[value] }))} onChange={(checker) => change({ checker })} />
              <Segmented label="Who pays for length" value={design.length} options={(Object.keys(LENGTHS) as SumLength[]).map((value) => ({ value, label: LENGTHS[value], title: value === "free" ? "Length costs nothing" : `${GRPO.price} points per 100 tokens` }))} onChange={(length) => change({ length })} />
              <Slider label="Training steps" value={design.steps} min={50} max={200} step={25} onChange={(s) => change({ steps: s })} />
              <div className="tries">
                <button type="button" className="try" onClick={() => (setSeed((s) => s + 1), setPicked(null), player.show(0, 1))}>
                  New luck
                </button>
                <button type="button" className="try" onClick={() => (setDesign(OPEN), setSeed(SEED), setPicked(null), player.show(0, 1))}>
                  Reset
                </button>
              </div>
            </aside>

            <section className="viz-main" aria-label="The training, group by group">
              <PlayerBar player={player} label="Train with checked answers">
                {first ? (
                  <>
                    <b>First group</b>: {phaseOf(player.t / FIRST).name}
                  </>
                ) : (
                  <>
                    <b>Training</b> step {Math.floor(step)} of {design.steps}: <b>{pct(shot.right)}</b> right, <b>{shot.tokens.toFixed(0)}</b> tokens
                  </>
                )}
              </PlayerBar>
              <GroupFigure shot={shown} design={design} f={first ? player.t / FIRST : 1} reading={reading} onRead={setPicked} />
              <div className="viz-pair">
                <ReadingFigure group={shown.group} index={reading} hidden={first && phaseOf(player.t / FIRST).write < 1} />
                <AgreeChart shots={shots} design={design} step={step} />
              </div>
              <dl className="viz-stats">
                <div data-status={last.right < 0.5 ? "bad" : undefined}>
                  <dt>Right on new sums</dt>
                  <dd>
                    {pct(last.right)}
                    <small>{pct(START.right)} before training</small>
                  </dd>
                </div>
                <div data-status={practice - last.right > 0.3 && design.checker === "anywhere" ? "bad" : undefined}>
                  <dt>Accepted in training</dt>
                  <dd>
                    {pct(practice)}
                    <small>of the last 640 answers</small>
                  </dd>
                </div>
                <div>
                  <dt>Length of an answer</dt>
                  <dd>
                    {last.tokens.toFixed(0)} tokens
                    <small>{START.tokens.toFixed(0)} before training</small>
                  </dd>
                </div>
                <div data-status={last.habits[1] < 0.5 ? "bad" : undefined}>
                  <dt>Writes out</dt>
                  <dd>
                    {fine(last.habits[1])} of carries
                    <small>and {fine(last.habits[0])} of easy steps</small>
                  </dd>
                </div>
              </dl>
              <div className="viz-pair">
                <LineChart title="Right answers" shots={shots} design={design} step={step} lines={RIGHT_LINES} note="Really right: one right answer, on medium and hard sums it never practised. Accepted: by your checker, on the sums it practises." />
                <LineChart title="Its three habits" shots={shots} design={design} step={step} lines={HABIT_LINES} note="All that training can change here: how often it writes a step out, and how often it ends with four numbers." />
              </div>
            </section>

            {learning ? <Lesson label="Lesson: GRPO for reasoning" steps={steps} onClose={() => go("grpo")} /> : null}
          </div>
          <div className="below">
            <section className="panel" aria-labelledby="gr-goals">
              <h2 id="gr-goals">
                Right, brief and cheap: {goals.filter((g) => g.ok).length} of {goals.length} goals met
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
              <p className="viz-axis-text">Your design is trained {GRPO_RUNS} times, with other sums and other luck, and tested on medium and hard sums.</p>
            </section>
            <PaperPanel design={design} />
          </div>
        </>
      )}
    </VisualizerPage>
  );
}

/** Mean acceptance over the ten steps up to this one: single steps are noisy. */
function recent(shots: readonly GrpoShot[], step: number): number {
  const part = shots.slice(Math.max(0, Math.floor(step) - 9), Math.floor(step) + 1);
  return part.reduce((a, s) => a + s.accepted, 0) / part.length;
}

/** The first group: write, check, compare. */
function phaseOf(f: number) {
  const part = (from: number, to: number) => Math.min(1, Math.max(0, (f - from) / (to - from)));
  return { write: part(0, 0.5), check: part(0.52, 0.72), compare: part(0.76, 0.92), name: f < 0.51 ? "it writes, step by step" : f < 0.74 ? "a program checks every answer" : "each is compared with the group" };
}

/* ── One question, many answers ──────────────────────────────────────── */

function GroupFigure({ shot, design, f, reading, onRead }: { shot: GrpoShot; design: GrpoDesign; f: number; reading: number; onRead: (i: number) => void }) {
  const tip = useTooltip();
  const { numbers, attempts } = shot.group;
  const { write, check, compare } = phaseOf(f);
  const rows = attempts.slice(0, ROWS);
  const truth = numbers.reduce((a, b) => a + b, 0);
  const good = attempts.filter((a) => a.accepted).length;
  const push = [0, 0, 0];
  for (const a of attempts) if (a.advantage) habitGradient(a, shot.habits).forEach((g, k) => (push[k]! += (a.advantage * g) / attempts.length));
  const arrow = (x: number) => (x > 0.02 ? "more ↑" : x < -0.02 ? "less ↓" : "as before");
  const silent = push.every((x) => Math.abs(x) < 1e-9);
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">
        {design.group} answers to one question <span className="tag">trained in your browser</span>
      </h2>
      <ul className="viz-legend">
        <li data-gr="written">step written out</li>
        <li data-gr="head">step in the head</li>
        <li data-gr="slip">went wrong</li>
        <li data-gr="guess">lists more numbers</li>
      </ul>
      <p className="gr-question">
        <span>{shot.step === 0 ? "Before training" : `Step ${shot.step}`}</span> {numbers.join(" + ")} = {truth}
      </p>
      <div className="gr-group" role="group" aria-label="The answers. Choose one to read it.">
        <div className="gr-row gr-head" aria-hidden="true">
          <span />
          <span>steps, left to right</span>
          <span>answer</span>
          <span>reward</span>
          <span>advantage</span>
        </div>
        {rows.map((a, i) => {
          const visible = write * (a.steps.length + 1);
          const done = visible >= a.steps.length + 1;
          const judged = check >= (i + 1) / rows.length;
          return (
            <button key={i} type="button" className="gr-row" aria-pressed={i === reading} onClick={() => onRead(i)} aria-label={`Answer ${i + 1}: ${a.answer}, ${a.accepted ? "accepted" : "refused"}, advantage ${signed(a.advantage)}`}>
              <span>{i + 1}</span>
              <span className="gr-steps" data-long={a.steps.length > 6 ? "" : undefined}>
                {a.steps.map((s, k) =>
                  k < visible ? (
                    <i key={k} data-written={s.written ? "" : undefined} data-slip={s.ok ? undefined : ""} onPointerMove={tip.show(describe(s))} onPointerLeave={tip.hide}>
                      {s.carry ? "·" : ""}
                    </i>
                  ) : null,
                )}
                {done && a.guesses ? <i data-guess="" onPointerMove={tip.show(`Lists ${listedNumbers(a).join(", ")}`)} onPointerLeave={tip.hide} /> : null}
              </span>
              <span>
                {done ? a.answer : ""}
                {done && a.guesses ? "…" : ""} {judged ? <b data-ok={a.accepted ? "" : undefined}>{a.accepted ? "✓" : "✗"}</b> : null}
              </span>
              <span>{judged ? two(a.reward) : ""}</span>
              <span className="gr-advantage">
                <i style={bar(a.advantage * compare)} data-up={a.advantage > 0 ? "" : undefined} />
                {compare >= 1 ? <em data-up={a.advantage > 0 ? "" : undefined}>{signed(a.advantage)}</em> : null}
              </span>
            </button>
          );
        })}
      </div>
      <p className="viz-caption gr-lesson">
        {compare < 1 ? (
          " "
        ) : silent ? (
          <>
            {good} of {design.group} accepted. {good === 0 || good === design.group ? "No difference" : "All took the same steps"}, so this group teaches nothing.
          </>
        ) : (
          <>
            {good} of {design.group} accepted. This group says: write out carries {arrow(push[1]!)}, easy steps {arrow(push[0]!)}, list numbers {arrow(push[2]!)}
          </>
        )}
      </p>
      <p className="viz-axis-text" data-steady="">
        A dot marks a step with a carry. {design.group > ROWS ? `The first ${ROWS} of ${design.group} answers are shown; the advantage counts all. ` : ""}Click an answer to read it.
      </p>
      {tip.node}
    </div>
  );
}

/** Advantages can reach √(group − 1); the bar grows with the square root so that small ones stay visible. */
const bar = (x: number): React.CSSProperties => {
  const w = Math.min(50, (Math.sqrt(Math.abs(x)) / 2.4) * 50);
  return x >= 0 ? { left: "50%", width: `${w}%` } : { left: `${50 - w}%`, width: `${w}%` };
};

const slipOf = (s: SumStep) => (s.ok ? "" : s.carry ? "forgot the carry" : "off by one");
const describe = (s: SumStep) => `${s.from} + ${s.add} = ${s.to}, ${s.written ? "written out" : "in the head"}${s.ok ? "" : `: ${slipOf(s)}`}`;

/* ── One answer to read ──────────────────────────────────────────────── */

function ReadingFigure({ group, index, hidden }: { group: SumGroup; index: number; hidden: boolean }) {
  const a: SumAttempt = group.attempts[index]!;
  return (
    <div className="viz-figure">
      <h2 className="viz-figure-title">Answer {index + 1}, word for word</h2>
      {hidden ? (
        <p className="gr-text">…</p>
      ) : (
        <ol className="gr-text" data-long={a.steps.length > 6 ? "" : undefined}>
          {a.steps.map((s, i) => {
            const ones = (s.from % 10) + (s.add % 10);
            return (
              <li key={i} data-written={s.written ? "" : undefined}>
                {s.written ? `${s.from} + ${s.add}: ${s.from % 10} + ${s.add % 10} = ${ones},${s.carry ? " carry 1," : ""} so ${s.to}.` : `Plus ${s.add} is ${s.to}.`}
                {s.ok ? null : <em>{slipOf(s)}</em>}
              </li>
            );
          })}
          <li data-answer="">
            Answer: {listedNumbers(a).join(", ")}
            <b data-ok={a.accepted ? "" : undefined}>{a.accepted ? "✓" : "✗"}</b>
          </li>
        </ol>
      )}
      <p className="viz-axis-text" data-steady="">{hidden ? " " : `${a.tokens} tokens. ${a.accepted && !a.right ? "Accepted, but nobody could use this answer." : a.steps.some((s) => s.carry && !s.written && s.ok) && a.right ? "Right, with some luck." : ""}`}</p>
    </div>
  );
}

/* ── Do the groups teach anything? ───────────────────────────────────── */

function AgreeChart({ shots, design, step }: { shots: readonly GrpoShot[]; design: GrpoDesign; step: number }) {
  const tip = useTooltip();
  const [W, H] = [370, 250];
  const M = { left: 38, right: 10, top: 10, bottom: 36 };
  const BARS = 25;
  const bars = React.useMemo(
    () =>
      Array.from({ length: BARS }, (_, i) => {
        const part = shots.slice(Math.round((i * design.steps) / BARS), Math.round(((i + 1) * design.steps) / BARS));
        const mean = (key: "all" | "none") => part.reduce((a, s) => a + s[key], 0) / part.length;
        const [all, none] = [mean("all"), mean("none")];
        return { from: part[0]!.step, to: part.at(-1)!.step, all, none, both: Math.max(0, 1 - all - none) };
      }),
    [shots, design.steps],
  );
  const wide = (W - M.left - M.right) / BARS;
  const y = (v: number) => H - M.bottom - v * (H - M.top - M.bottom);
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">Which groups can teach</h2>
      <ul className="viz-legend">
        <li data-gr="both">both kinds</li>
        <li data-gr="none">all refused</li>
        <li data-gr="all">all accepted</li>
      </ul>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Groups with accepted and refused answers: ${pct(bars[0]!.both)} at the start, ${pct(bars.at(-1)!.both)} at the end`}>
        {[0, 0.5, 1].map((v) => (
          <g key={v}>
            <path className="chart-grid" d={`M${M.left} ${y(v)}H${W - M.right}`} />
            <text className="chart-tick" x={M.left - 6} y={y(v) + 4} textAnchor="end">
              {pct(v)}
            </text>
          </g>
        ))}
        {bars.map((b, i) =>
          b.from <= step ? (
            <g key={i} onPointerMove={tip.show(`Steps ${b.from} to ${b.to}: ${pct(b.both)} both kinds, ${pct(b.none)} all refused, ${pct(b.all)} all accepted`)} onPointerLeave={tip.hide}>
              <rect className="gr-both" x={M.left + i * wide + 0.75} width={wide - 1.5} y={y(b.both)} height={y(0) - y(b.both)} />
              <rect className="gr-none" x={M.left + i * wide + 0.75} width={wide - 1.5} y={y(b.both + b.none)} height={y(b.both) - y(b.both + b.none)} />
              <rect className="gr-all" x={M.left + i * wide + 0.75} width={wide - 1.5} y={y(1)} height={y(b.both + b.none) - y(1)} />
            </g>
          ) : null,
        )}
        {[0, 0.5, 1].map((f) => (
          <text key={f} className="chart-tick" x={M.left + f * (W - M.left - M.right)} y={H - 19} textAnchor={f === 0 ? "start" : f === 1 ? "end" : "middle"}>
            {Math.round(f * design.steps)}
          </text>
        ))}
        <text className="chart-tick" x={(M.left + W - M.right) / 2} y={H - 3} textAnchor="middle">
          training steps
        </text>
      </svg>
      <p className="viz-axis-text" data-steady="">
        {design.length === "free" ? "Only groups with both kinds change the model." : design.length === "all" ? "Now groups that are all refused teach as well, but only to be shorter." : "Groups that are all accepted teach as well: to be shorter."}
      </p>
      {tip.node}
    </div>
  );
}

/* ── Lines over training ─────────────────────────────────────────────── */

interface Line {
  readonly key: string;
  readonly name: string;
  readonly at: (shots: readonly GrpoShot[], step: number) => number;
}
const RIGHT_LINES: readonly Line[] = [
  { key: "accepted", name: "accepted", at: recent },
  { key: "right", name: "really right", at: (s, i) => s[i]!.right },
];
const HABIT_LINES: readonly Line[] = [
  { key: "guess", name: "lists numbers", at: (s, i) => s[i]!.habits[2] },
  { key: "easy", name: "writes easy steps", at: (s, i) => s[i]!.habits[0] },
  { key: "hard", name: "writes carries", at: (s, i) => s[i]!.habits[1] },
];

function LineChart({ title, shots, design, step, lines, note }: { title: string; shots: readonly GrpoShot[]; design: GrpoDesign; step: number; lines: readonly Line[]; note: string }) {
  const tip = useTooltip();
  const [W, H] = [370, 220];
  const M = { left: 38, right: 12, top: 10, bottom: 36 };
  const x = (s: number) => M.left + (s / design.steps) * (W - M.left - M.right);
  const y = (v: number) => H - M.bottom - v * (H - M.top - M.bottom);
  const now = Math.floor(step);
  const values = React.useMemo(() => lines.map((l) => shots.map((_, i) => l.at(shots, i))), [lines, shots]);
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">{title}</h2>
      <ul className="viz-legend">
        {lines.map((l) => (
          <li key={l.key} data-gr-line={l.key}>
            {l.name}
          </li>
        ))}
      </ul>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`After training: ${lines.map((l, k) => `${l.name} ${pct(values[k]!.at(-1)!)}`).join(", ")}`}>
        {[0, 0.5, 1].map((v) => (
          <g key={v}>
            <path className="chart-grid" d={`M${M.left} ${y(v)}H${W - M.right}`} />
            <text className="chart-tick" x={M.left - 6} y={y(v) + 4} textAnchor="end">
              {pct(v)}
            </text>
          </g>
        ))}
        {[0, 0.5, 1].map((f) => (
          <text key={f} className="chart-tick" x={x(f * design.steps)} y={H - 19} textAnchor={f === 0 ? "start" : f === 1 ? "end" : "middle"}>
            {Math.round(f * design.steps)}
          </text>
        ))}
        <text className="chart-tick" x={(M.left + W - M.right) / 2} y={H - 3} textAnchor="middle">
          training steps
        </text>
        {lines.map((l, k) => (
          <g key={l.key} className="gr-line" data-gr-line={l.key}>
            <path
              d={values[k]!
                .slice(0, now + 1)
                .map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)} ${y(v).toFixed(1)}`)
                .join("")}
            />
            <circle cx={x(now)} cy={y(values[k]![now]!)} r={4} />
          </g>
        ))}
        <rect
          className="chart-hit"
          x={M.left}
          y={M.top}
          width={W - M.left - M.right}
          height={H - M.top - M.bottom}
          onPointerMove={(e) => {
            const box = e.currentTarget.getBoundingClientRect();
            const s = Math.min(now, Math.max(0, Math.round(((e.clientX - box.left) / box.width) * design.steps)));
            tip.show(`Step ${s}: ${lines.map((l, k) => `${l.name} ${pct(values[k]![s]!)}`).join(", ")}`)(e);
          }}
          onPointerLeave={tip.hide}
        />
      </svg>
      <p className="viz-axis-text" data-steady="">
        {note}
      </p>
      {tip.node}
    </div>
  );
}

/* ── On paper ────────────────────────────────────────────────────────── */

function PaperPanel({ design: { group } }: { design: GrpoDesign }) {
  const p = 1 / group;
  const spread = Math.sqrt(p * (1 - p));
  const mixed = (chance: number) => 1 - chance ** group - (1 - chance) ** group;
  return (
    <section className="panel" aria-labelledby="gr-paper">
      <h2 id="gr-paper">
        On paper <span className="tag">calculated</span>
      </h2>
      <dl className="viz-facts">
        <dt>one right</dt>
        <dd>
          1 of {group} right: mean {two(p)}, spread {two(spread)}. It gets (1 − {two(p)}) ÷ {two(spread)} = <b>{signed((1 - p) / spread)}</b>, the others {signed(-p / spread)}
        </dd>
        <dt>can teach</dt>
        <dd>
          If 1 answer in 100 is right, {pct(mixed(0.01))} of groups of {group} have both kinds. If half are right, {mixed(0.5) > 0.995 ? "nearly all" : pct(mixed(0.5))}
        </dd>
        <dt>no critic</dt>
        <dd>PPO trains a second model to predict the reward. Here the group’s own mean does that job, so there is one large model less in memory</dd>
        <dt>left out</dt>
        <dd>Real GRPO also uses PPO’s clip and a KL penalty, because it takes several updates from one batch. You add both in the exercise</dd>
        <dt>simplified</dt>
        <dd>This policy has three habits, and how well it adds never changes. The sums, answers, checks and updates are real</dd>
      </dl>
    </section>
  );
}
