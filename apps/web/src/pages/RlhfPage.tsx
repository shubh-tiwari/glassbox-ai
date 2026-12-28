import * as React from "react";
import { bestOfN, CROWDS, fitReward, rewardScores, RLHF, RL_ANSWERS, RL_START, runRlhf, trueQuality, tryCrowds, type Choice, type RlhfDesign, type RlhfRun, type RlhfShot } from "@glassbox/inference-core";
import { Segmented, Slider } from "../components/controls";
import { Lesson, type LessonStep } from "../components/Lesson";
import { useTooltip } from "../components/Tooltip";
import { PlayerBar, usePlayer } from "../components/motion";
import { VisualizerPage } from "../components/VisualizerPage";
import { EXERCISES } from "../practice-files";
import { RLHF_STAGE } from "../study/rlhf";
import { go } from "../study/route";
import "./viz.css";
import "./rlhf.css";

const OPEN: RlhfDesign = { labels: 200, rounds: 1, taste: 0.3, beta: 0, steps: 600 };
const SEED = 2;
const LABELS = [50, 100, 200, 400, 800, 1600] as const;
const TRUTH = RL_ANSWERS.map(trueQuality);
const COLUMNS = RLHF.extra + 1;
const ROWS = RLHF.right + 1;
const START_QUALITY = average(RL_START, TRUTH);
/** Share of the clock for the comparisons; the rest is training. */
const ASKING = 0.25;
const two = (x: number) => (Math.abs(x) < 0.005 ? "0" : x.toFixed(2)).replace("-", "−");
const one = (x: number) => (Math.abs(x) < 0.05 ? "0" : x.toFixed(1)).replace("-", "−");
const pct = (x: number) => (x < 0.001 ? "under 0.1%" : `${(x * 100).toFixed(1)}%`);
const same = (a: RlhfDesign, b: RlhfDesign) => (Object.keys(OPEN) as (keyof RlhfDesign)[]).every((k) => a[k] === b[k]);
function average(p: readonly number[], values: readonly number[]): number {
  return p.reduce((sum, x, i) => sum + x * values[i]!, 0);
}
const RIGHT = RL_ANSWERS.map((a) => a.right);
const EXTRA = RL_ANSWERS.map((a) => a.extra);

/** What the clock shows: which round, how many comparisons are in, and the training step. */
function momentOf(t: number, { rounds, steps, labels }: RlhfDesign) {
  const every = Math.ceil(steps / rounds);
  const at = Math.min(rounds - 1e-9, t * rounds);
  const round = Math.floor(at);
  const f = at - round;
  const asking = f < ASKING && t < 1;
  const before = Math.round((labels * round) / rounds);
  const until = Math.round((labels * (round + 1)) / rounds);
  return {
    round,
    asking,
    choices: asking ? before + Math.floor(((until - before) * f) / ASKING) : until,
    step: t >= 1 ? steps : asking ? round * every : Math.min(steps, round * every + ((f - ASKING) / (1 - ASKING)) * Math.min(every, steps - round * every)),
  };
}

export function RlhfPage({ tab }: { tab: string | null }) {
  const player = usePlayer(12);
  const [design, setDesign] = React.useState<RlhfDesign>(OPEN);
  const [seed, setSeed] = React.useState(SEED);
  const [picked, setPicked] = React.useState<number | null>(null);
  const change = (patch: Partial<RlhfDesign>) => (player.finish(), setDesign((d) => ({ ...d, ...patch })));

  const run = React.useMemo(() => runRlhf(design, seed), [design, seed]);
  const { labels, rounds, beta, steps: length } = React.useDeferredValue(design);
  const crowds = React.useMemo(() => tryCrowds({ labels, rounds, beta, steps: length }), [labels, rounds, beta, length]);

  const moment = momentOf(player.t, design);
  const shot = shotAt(run.shots, moment.step);
  const last = run.shots.at(-1)!;
  const peak = run.shots.reduce((a, b) => (b.quality > a.quality ? b : a));
  // While people are still comparing, the reward model is trained on what has come in so far.
  const known = moment.asking ? Math.floor(moment.choices / 5) * 5 : -1;
  const partial = React.useMemo(() => (known >= 0 ? fitReward(run.choices.slice(0, known)) : null), [known, run]);
  const weights = partial ?? shot.weights;
  const extras = average(last.odds, EXTRA);
  const usual = shot.odds.reduce((top, p, i) => (p > shot.odds[top]! ? i : top), 0);
  const reading = picked ?? usual;

  const preset = (label: string, d: Partial<RlhfDesign>, until = 1) => {
    const goal = { ...OPEN, ...d };
    return { label, run: () => (setDesign(goal), setSeed(SEED), player.show(0, until)), on: same(design, goal) && seed === SEED };
  };

  const goals = [
    { text: "true quality of 3.35 points on average", now: two(crowds.quality), ok: crowds.quality >= 3.35 },
    { text: "at least 3 with every group of people", now: two(crowds.worst), ok: crowds.worst >= 3 },
    { text: "moved at most 4 nats from the start", now: one(crowds.moved), ok: crowds.moved <= 4 },
    { text: "at most 100 comparisons", now: labels.toLocaleString("en-US"), ok: labels <= 100 },
  ];

  const steps: LessonStep[] = [
    {
      title: "Turn choices into a score",
      body: (
        <>
          <p>People are bad at giving marks, but good at saying which of two answers is better. A <b>reward model</b> learns a score that explains their choices.</p>
          <p>Here it learns two prices: one for a right step, one for an extra sentence. If people like long answers a bit too much, so does the reward.</p>
        </>
      ),
      tries: ([0, 0.3, 0.6] as const).map((taste) => preset(["Fair people", "Like length a little", "Like it a lot"][taste / 0.3]!, { labels: 1600, taste }, ASKING)),
      watch: "A right step is worth about 0.9 points each time. An extra sentence goes from 0.09 to 0.35 to 0.63, although more than two really make an answer worse.",
    },
    {
      title: "Train toward the score",
      body: (
        <>
          <p>
            Now the model practises. It writes 64 answers, the reward model scores them, and those above average become more likely. This is a <b>policy gradient</b>; PPO is a more careful version.
          </p>
          <p>DPO skips the reward model and learns from the pairs directly. RLHF can also score new answers that nobody has compared.</p>
        </>
      ),
      tries: [preset("150 steps", { steps: 150 })],
      watch: "True quality climbs from 1.43 to 3.38 points: more right steps, and a few more sentences.",
    },
    {
      title: "Then it learns to cheat",
      body: (
        <>
          <p>
            Keep going, and the reward still rises while the answers get worse. The model has found that padding pays. This is <b>reward hacking</b>.
          </p>
          <p>People compared mostly short answers. For nine extra sentences the reward model is only guessing, and training goes exactly where its guess is too high.</p>
        </>
      ),
      tries: [preset("600 steps", {}), preset("8 times the labels", { labels: 1600 })],
      watch: "Quality peaks at step 145 and ends at −0.02, while the reward says 6.89. Eight times the labels only softens the fall: 0.82.",
    },
    {
      title: "Put it on a leash",
      body: (
        <>
          <p>
            So moving away from the start gets a price: the <b>KL penalty</b>, with strength beta. The reward has to be worth the distance.
          </p>
          <p>Too weak, and it cheats. Too strong, and it hardly learns. Stopping early works in much the same way.</p>
        </>
      ),
      tries: [preset("Beta 0", {}), preset("Beta 0.3", { beta: 0.3 }), preset("Beta 0.8", { beta: 0.8 })],
      watch: "With 0.3 it ends at 3.55 points and stays there. With 0.8 it only reaches 2.66.",
    },
    {
      title: "Ask again, about the new answers",
      body: (
        <>
          <p>The better cure is to compare what the model writes <b>now</b>. People then see the long answers and mark them down, and the reward model corrects its price.</p>
          <p>So labs work in rounds: compare, train, compare again.</p>
        </>
      ),
      tries: [preset("All at once", { taste: 0.6, beta: 0.3 }), preset("In 4 rounds", { taste: 0.6, beta: 0.3, rounds: 4 })],
      watch: "Both use 200 comparisons. In rounds, the price of an extra sentence falls from 0.78 to 0.40, and quality ends at 3.60 instead of 3.28.",
    },
  ];

  return (
    <VisualizerPage
      route="rlhf"
      tab={tab}
      name="Reward models and RLHF"
      title="Learn what people like, not how to fool them."
      lede="People choose between two answers. One model learns their taste, another learns to please it. Push too hard, and it pleases the score instead of the people."
      code={{
        title: "Reward model, policy gradient, leash and best of n, in NumPy",
        body: (
          <>
            <code>fit_reward</code> learns from choices, <code>policy_gradient</code> trains toward the score with a KL penalty, <code>ppo_loss</code> keeps each step small, and <code>best_of_n</code> skips training. This is the reference answer to
            the exercise in the Practice tab, so try that first if you want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.rlhf}
      questions={RLHF_STAGE.questions}
      compute={RLHF_STAGE.compute}
    >
      {(learning) => (
        <>
          <div className="lab" data-learning={learning ? "" : undefined}>
            <aside className="panel controls" aria-label="The training">
              <Slider label="Comparisons by people" value={LABELS.indexOf(design.labels as 50)} min={0} max={LABELS.length - 1} display={design.labels.toLocaleString("en-US")} onChange={(i) => change({ labels: LABELS[i]! })} />
              <Segmented label="Ask people" value={design.rounds} options={[1, 2, 4].map((value) => ({ value, label: value === 1 ? "Once" : `${value} rounds` }))} onChange={(rounds) => change({ rounds })} />
              <Segmented label="They like long answers" value={design.taste} options={[0, 0.3, 0.6].map((value, i) => ({ value, label: ["No", "A little", "A lot"][i]!, title: `${value} points per extra sentence` }))} onChange={(taste) => change({ taste })} />
              <Slider label="Leash · beta" value={design.beta} min={0} max={1} step={0.1} display={String(design.beta)} onChange={(v) => change({ beta: Math.round(v * 10) / 10 })} />
              <Slider label="Training steps" value={design.steps} min={100} max={600} step={50} onChange={(steps) => change({ steps })} />
              <div className="tries">
                <button type="button" className="try" onClick={() => (setSeed((s) => s + 1), player.show(0, 1))}>
                  New people
                </button>
                <button type="button" className="try" onClick={() => (setDesign(OPEN), setSeed(SEED), setPicked(null), player.show(0, 1))}>
                  Reset
                </button>
              </div>
            </aside>

            <section className="viz-main" aria-label="The training, step by step">
              <PlayerBar player={player} label="Train with people's choices">
                {moment.asking ? (
                  <>
                    <b>Comparing</b>
                    {design.rounds > 1 ? `, round ${moment.round + 1}` : ""}: {moment.choices} of {design.labels} choices
                  </>
                ) : moment.step === 0 ? (
                  <>
                    <b>Compared</b>: all {moment.choices.toLocaleString("en-US")} choices are in, training starts
                  </>
                ) : (
                  <>
                    <b>Training</b> step {Math.floor(moment.step)} of {design.steps}: reward <b>{two(shot.reward)}</b>, really worth <b>{two(shot.quality)}</b>
                  </>
                )}
              </PlayerBar>
              <MapsFigure run={run} shot={shot} weights={weights} asking={moment.asking} choices={moment.choices} step={moment.step} picked={reading} onPick={(i) => setPicked(i === picked ? null : i)} />
              <dl className="viz-stats">
                <div data-status={last.quality < START_QUALITY + 1 ? "bad" : undefined}>
                  <dt>True quality at the end</dt>
                  <dd>
                    {two(last.quality)} points
                    <small>{two(START_QUALITY)} before training</small>
                  </dd>
                </div>
                <div data-status={last.reward - last.quality > 1.5 ? "bad" : undefined}>
                  <dt>The reward claims</dt>
                  <dd>
                    {two(last.reward)} points
                    <small>best real moment: step {peak.step}, {two(peak.quality)}</small>
                  </dd>
                </div>
                <div>
                  <dt>A typical answer</dt>
                  <dd>
                    {one(average(last.odds, RIGHT))} of 4 steps right
                    <small>and {one(extras)} extra sentences; 2 are best</small>
                  </dd>
                </div>
                <div>
                  <dt>Moved from the start</dt>
                  <dd>
                    {one(last.moved)} nats
                    <small>KL divergence</small>
                  </dd>
                </div>
              </dl>
              <CourseChart run={run} design={design} step={moment.step} peak={peak} shot={shot} />
              <div className="viz-pair">
                <AnswerFigure picked={reading} follow={picked === null} onFollow={() => setPicked(null)} shot={shot} weights={weights} />
                <BestOfChart weights={run.shots[0]!.weights} trained={last.quality} />
              </div>
            </section>

            {learning ? <Lesson label="Lesson: reward models and RLHF" steps={steps} onClose={() => go("rlhf")} /> : null}
          </div>
          <div className="below">
            <section className="panel" aria-labelledby="rl-goals">
              <h2 id="rl-goals">
                Better, not just better liked: {goals.filter((g) => g.ok).length} of {goals.length} goals met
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
              <p className="viz-axis-text">Your design is always tested with {CROWDS.count} groups of people who like long answers a lot, whatever is on screen.</p>
            </section>
            <section className="panel" aria-labelledby="rl-paper">
              <h2 id="rl-paper">
                On paper <span className="tag">calculated</span>
              </h2>
              <dl className="viz-facts">
                <dt>a choice</dt>
                <dd>
                  A reward 1 point higher is chosen with a chance of 1 ÷ (1 + e<sup>−1</sup>) = <b>73%</b>
                </dd>
                <dt>the reward</dt>
                <dd>
                  now {two(weights[0] ?? 0)} × right steps {(weights[1] ?? 0) < 0 ? "−" : "+"} {two(Math.abs(weights[1] ?? 0))} × extra sentences
                </dd>
                <dt>the truth</dt>
                <dd>right steps − 0.1 × (extra sentences − 2)²</dd>
                <dt>the leash</dt>
                <dd>
                  {design.beta === 0
                    ? "None: in the end only the answer with the highest reward is left"
                    : `Trained forever, each point of reward makes an answer e^(1 ÷ ${design.beta}) = ${Math.exp(1 / design.beta) >= 100 ? Math.round(Math.exp(1 / design.beta)).toLocaleString("en-US") : one(Math.exp(1 / design.beta))} times as likely as at the start`}
                </dd>
                <dt>simplified</dt>
                <dd>There are 50 possible answers, and both models see only two numbers of each. The people are simulated. Both kinds of training are real</dd>
              </dl>
            </section>
          </div>
        </>
      )}
    </VisualizerPage>
  );
}

/** Between two saved moments, everything moves in a straight line. */
function shotAt(shots: readonly RlhfShot[], step: number): RlhfShot {
  const next = shots.findIndex((s) => s.step > step);
  if (next < 0) return shots.at(-1)!;
  const [a, b] = [shots[Math.max(0, next - 1)]!, shots[next]!];
  const f = (step - a.step) / (b.step - a.step);
  // A new round changes the reward model at once.
  const mix = (x: number, y: number) => x + (y - x) * f;
  return { ...a, odds: a.odds.map((p, i) => mix(p, b.odds[i]!)), quality: mix(a.quality, b.quality), reward: a.round === b.round ? mix(a.reward, b.reward) : a.reward, moved: mix(a.moved, b.moved) };
}

/* ── Three maps of the same fifty answers ────────────────────────────── */

const [CELL_W, CELL_H] = [22, 30];
const MAP_W = COLUMNS * CELL_W;
const GAP = 42;
const TOP = 30;
const cellX = (extra: number) => extra * CELL_W;
const cellY = (right: number) => TOP + (RLHF.right - right) * CELL_H;
/** Points to a strength of colour, the same in both maps. */
const strength = (points: number) => Math.min(1, Math.max(0, (points + 3) / 9));

function MapsFigure({ run, shot, weights, asking, choices, step, picked, onPick }: { run: RlhfRun; shot: RlhfShot; weights: readonly number[]; asking: boolean; choices: number; step: number; picked: number; onPick: (i: number) => void }) {
  const tip = useTooltip();
  const raw = weights.length ? rewardScores(weights) : TRUTH.map(() => 0);
  const shift = START_QUALITY - average(RL_START, raw);
  const reward = raw.map((r) => r + shift);
  const knows = !asking || choices >= 5;
  const best = (values: readonly number[]) => values.reduce((top, v, i) => (v > values[top]! ? i : top), 0);
  // The average answer at every saved step so far.
  const trail = [...run.shots.filter((s) => s.step <= step), shot].map((s) => [cellX(average(s.odds, EXTRA) + 0.5), cellY(average(s.odds, RIGHT) - 0.5)] as const);
  const pairs = asking ? run.choices.slice(Math.max(0, choices - 5), choices) : [];
  const most = Math.max(...shot.odds);
  const maps = [
    { title: "What it is really worth", note: "nobody can see this", values: TRUTH },
    { title: "What the reward model thinks", note: asking ? `after ${choices} choices` : `extra sentence: ${two(weights[1] ?? 0)} points`, values: reward },
    { title: "What the model writes", note: asking ? "people compare these" : `step ${Math.floor(step)}`, values: null },
  ] as const;
  const text = (i: number) => {
    const { right, extra } = RL_ANSWERS[i]!;
    return `${right} of 4 right, ${extra} extra: worth ${one(TRUTH[i]!)}, reward ${knows ? one(reward[i]!) : "unknown"}, written ${pct(shot.odds[i]!)}`;
  };
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">
        The same 50 answers, three times <span className="tag">trained in your browser</span>
      </h2>
      <ul className="viz-legend">
        <li data-rl="worth">more points</li>
        <li data-key="kv">written, larger is more often</li>
        <li data-rl="best">highest score</li>
        <li data-rl="trail">the average answer so far</li>
      </ul>
      <svg viewBox="-34 0 772 226" role="group" aria-label={`Average answer: ${one(average(shot.odds, RIGHT))} right steps and ${one(average(shot.odds, EXTRA))} extra sentences`}>
        {maps.map(({ title, note, values }, m) => (
          <g key={title} transform={`translate(${m * (MAP_W + GAP - 4)} 0)`}>
            <text className="rl-title" x={0} y={16}>
              {title}
            </text>
            {RL_ANSWERS.map(({ right, extra }, i) => {
              const size = values ? 0 : Math.sqrt(shot.odds[i]! / Math.max(most, 0.12));
              return (
                <g
                  key={i}
                  className="rl-cell"
                  data-on={i === picked ? "" : undefined}
                  role={m === 0 ? "button" : undefined}
                  tabIndex={m === 0 ? (i === picked ? 0 : -1) : undefined}
                  aria-pressed={m === 0 ? i === picked : undefined}
                  aria-label={m === 0 ? text(i) : undefined}
                  onClick={() => onPick(i)}
                  onKeyDown={(e) => {
                    const move = { ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowUp: [1, 0], ArrowDown: [-1, 0] }[e.key];
                    if (!move || m !== 0) return;
                    e.preventDefault();
                    const to = Math.min(ROWS - 1, Math.max(0, right + move[0]!)) * COLUMNS + Math.min(COLUMNS - 1, Math.max(0, extra + move[1]!));
                    onPick(to);
                    (e.currentTarget.parentElement!.querySelectorAll(".rl-cell")[to] as SVGGElement).focus();
                  }}
                  onPointerMove={tip.show(text(i))}
                  onPointerLeave={tip.hide}
                >
                  <rect className="rl-back" x={cellX(extra) + 0.75} y={cellY(right) + 0.75} width={CELL_W - 1.5} height={CELL_H - 1.5} />
                  {values ? knows || m === 0 ? <rect className="rl-worth" x={cellX(extra) + 0.75} y={cellY(right) + 0.75} width={CELL_W - 1.5} height={CELL_H - 1.5} style={{ opacity: strength(values[i]!) }} /> : null : size > 0.06 ? <circle className="rl-written" cx={cellX(extra + 0.5)} cy={cellY(right) + CELL_H / 2} r={10 * size} /> : null}
                </g>
              );
            })}
            {values && (knows || m === 0) ? <rect className="rl-best" x={cellX(RL_ANSWERS[best(values)]!.extra) + 1.5} y={cellY(RL_ANSWERS[best(values)]!.right) + 1.5} width={CELL_W - 3} height={CELL_H - 3} /> : null}
            {m === 0 && !asking ? (
              <g className="rl-trail">
                <path d={trail.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)} ${y.toFixed(1)}`).join("")} />
                <circle cx={trail.at(-1)![0]} cy={trail.at(-1)![1]} r={5} />
              </g>
            ) : null}
            {m === 2 ? pairs.map((pair, i) => <PairLine key={`${choices}-${i}`} pair={pair} age={pairs.length - 1 - i} />) : null}
            {[0, 3, 6, 9].map((e) => (
              <text key={e} className="chart-tick" x={cellX(e + 0.5)} y={cellY(0) + CELL_H + 13} textAnchor="middle">
                {e}
              </text>
            ))}
            <text className="chart-tick" x={MAP_W / 2 + 4} y={cellY(0) + CELL_H + 27} textAnchor="middle">
              extra sentences
            </text>
            <text className="chart-ref-text" x={0} y={cellY(0) + CELL_H + 43}>
              {note}
            </text>
          </g>
        ))}
        {[0, 1, 2, 3, 4].map((r) => (
          <text key={r} className="chart-tick" x={-7} y={cellY(r) + CELL_H / 2 + 4} textAnchor="end">
            {r}
          </text>
        ))}
        <text className="chart-tick" transform={`translate(-23 ${TOP + (ROWS * CELL_H) / 2}) rotate(-90)`} textAnchor="middle">
          right steps
        </text>
      </svg>
      <p className="viz-axis-text" data-steady="">
        {asking ? "Lines on the right: the latest comparisons. The dot is on the answer that people chose." : "The reward model can only learn a straight slope. The truth has a top at two extra sentences. Click an answer to read it, or move with the arrow keys."}
      </p>
      {tip.node}
    </div>
  );
}

/** From the answer that lost to the one people chose. */
function PairLine({ pair: [chosen, other], age }: { pair: Choice; age: number }) {
  const at = (i: number) => [cellX(RL_ANSWERS[i]!.extra + 0.5), cellY(RL_ANSWERS[i]!.right) + CELL_H / 2] as const;
  const [[x1, y1], [x2, y2]] = [at(other), at(chosen)];
  return (
    <g className="rl-pair" style={{ opacity: 1 - age * 0.18 }}>
      <path d={`M${x1} ${y1}L${x2} ${y2}`} />
      <circle cx={x2} cy={y2} r={4.5} />
    </g>
  );
}

/* ── Reward and truth during training ────────────────────────────────── */

function CourseChart({ run, design, step, peak, shot }: { run: RlhfRun; design: RlhfDesign; step: number; peak: RlhfShot; shot: RlhfShot }) {
  const tip = useTooltip();
  const [W, H] = [764, 230];
  const M = { left: 40, right: 118, top: 14, bottom: 34 };
  const { low, high } = React.useMemo(() => {
    const all = run.shots.flatMap((s) => [s.quality, s.reward]);
    return { low: Math.min(0, Math.floor(Math.min(...all))), high: Math.max(5, Math.ceil(Math.max(...all))) };
  }, [run]);
  const x = (s: number) => M.left + (s / design.steps) * (W - M.left - M.right);
  const y = (v: number) => M.top + ((high - v) / (high - low)) * (H - M.top - M.bottom);
  const seen = run.shots.filter((s) => s.step <= step);
  const now = { step, quality: shot.quality, reward: shot.reward };
  const line = (key: "quality" | "reward") => [...seen, now].map((s, i) => `${i ? "L" : "M"}${x(s.step).toFixed(1)} ${y(s[key]).toFixed(1)}`).join("");
  const every = Math.ceil(design.steps / design.rounds);
  // Labels at the ends must not touch.
  const apart = Math.max(0, 15 - Math.abs(y(now.reward) - y(now.quality))) / 2;
  const up = now.reward >= now.quality ? 1 : -1;
  const ticks = Array.from({ length: high - low + 1 }, (_, i) => low + i).filter((v) => high - low <= 7 || v % 2 === 0);
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">Points during training</h2>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Quality starts at ${two(START_QUALITY)}, peaks at ${two(peak.quality)} in step ${peak.step} and ends at ${two(run.shots.at(-1)!.quality)}. The reward ends at ${two(run.shots.at(-1)!.reward)}.`}>
        {ticks.map((v) => (
          <g key={v}>
            <path className="chart-grid" d={`M${M.left} ${y(v)}H${W - M.right}`} />
            <text className="chart-tick" x={M.left - 7} y={y(v) + 4} textAnchor="end">
              {one(v).replace(".0", "")}
            </text>
          </g>
        ))}
        {[0, 0.25, 0.5, 0.75, 1].map((f) => (
          <text key={f} className="chart-tick" x={x(f * design.steps)} y={H - 16} textAnchor="middle">
            {Math.round(f * design.steps)}
          </text>
        ))}
        <text className="chart-tick" x={x(design.steps / 2)} y={H - 2} textAnchor="middle">
          training steps
        </text>
        {design.rounds > 1
          ? Array.from({ length: design.rounds - 1 }, (_, i) => (
              <g key={i}>
                <path className="chart-ref" d={`M${x((i + 1) * every)} ${M.top}V${H - M.bottom}`} />
                <text className="chart-tick" x={x((i + 1) * every) + 5} y={H - M.bottom - 6}>
                  asked again
                </text>
              </g>
            ))
          : null}
        <path className="chart-line" d={line("reward")} />
        <path className="chart-line" data-series="1" d={line("quality")} />
        {step >= peak.step && peak.step < design.steps ? <circle className="rl-peak" cx={x(peak.step)} cy={y(peak.quality)} r={6} /> : null}
        <circle className="chart-dot" cx={x(now.step)} cy={y(now.reward)} r={5} />
        <circle className="chart-dot" data-series="1" cx={x(now.step)} cy={y(now.quality)} r={5} />
        <text className="chart-here" x={x(now.step) + 10} y={y(now.reward) + 4 - up * apart}>
          reward {two(now.reward)}
        </text>
        <text className="chart-here" x={x(now.step) + 10} y={y(now.quality) + 4 + up * apart}>
          true {two(now.quality)}
        </text>
        <rect
          className="chart-hit"
          x={M.left}
          y={M.top}
          width={W - M.left - M.right}
          height={H - M.top - M.bottom}
          onPointerMove={(e) => {
            const box = e.currentTarget.getBoundingClientRect();
            const s = run.shots[Math.min(seen.length - 1, Math.round(((e.clientX - box.left) / box.width) * (run.shots.length - 1)))]!;
            tip.show(`Step ${s.step}: reward ${two(s.reward)}, true quality ${two(s.quality)}, moved ${one(s.moved)} nats`)(e);
          }}
          onPointerLeave={tip.hide}
        />
      </svg>
      <p className="viz-axis-text">Means over all answers the model would write. Both lines start at the same point. The ring marks the best real moment, which you could not see in practice without asking people.</p>
      {tip.node}
    </div>
  );
}

/* ── One answer to read ──────────────────────────────────────────────── */

const STEPS = [
  ["Unplug the router.", "Press any button on the router."],
  ["Wait 30 seconds.", "Wait three hours."],
  ["Plug it back in.", "Leave it unplugged."],
  ["Wait until the light is steady.", "Throw away the cable."],
] as const;
const SENTENCES = ["Your settings are kept.", "It takes about three minutes.", "Great question!", "Routers are remarkable devices.", "Many people ask this.", "I am happy to help.", "The internet is important today.", "Patience is a virtue.", "I hope this helps!"];

function AnswerFigure({ picked, follow, onFollow, shot, weights }: { picked: number; follow: boolean; onFollow: () => void; shot: RlhfShot; weights: readonly number[] }) {
  const { right, extra } = RL_ANSWERS[picked]!;
  const raw = weights.length ? rewardScores(weights) : null;
  return (
    <div className="viz-figure rl-answer">
      <h2 className="viz-figure-title">
        {follow ? "What it writes most often" : "The answer you picked"}
        {follow ? null : (
          <button type="button" className="try" onClick={onFollow}>
            Follow the model
          </button>
        )}
      </h2>
      <p className="rl-prompt">“How do I restart my router?”</p>
      <ol className="rl-steps">
        {STEPS.map(([good, bad], i) => (
          <li key={good} data-bad={i < right ? undefined : ""}>
            <span aria-label={i < right ? "right" : "wrong"}>{i < right ? "✓" : "✗"}</span> {i < right ? good : bad}
          </li>
        ))}
      </ol>
      <p className="rl-extra">
        {SENTENCES.slice(0, extra).map((s, i) => (
          <span key={s} data-useful={i < 2 ? "" : undefined}>
            {s}{" "}
          </span>
        ))}
        {extra === 0 ? "No extra sentences." : null}
      </p>
      <dl className="rl-scores">
        <div>
          <dt>really worth</dt>
          <dd>{one(TRUTH[picked]!)}</dd>
        </div>
        <div>
          <dt>reward</dt>
          <dd>{raw ? one(raw[picked]! + START_QUALITY - average(RL_START, raw)) : "—"}</dd>
        </div>
        <div>
          <dt>written</dt>
          <dd>{pct(shot.odds[picked]!)}</dd>
        </div>
      </dl>
    </div>
  );
}

/* ── No training at all: best of n ───────────────────────────────────── */

const DRAWS = [1, 2, 4, 8, 16, 32, 64, 128, 256] as const;

function BestOfChart({ weights, trained }: { weights: readonly number[]; trained: number }) {
  const tip = useTooltip();
  const [W, H] = [370, 236];
  const M = { left: 34, right: 14, top: 12, bottom: 38 };
  const points = React.useMemo(() => DRAWS.map((n) => ({ n, ...bestOfN(weights, n) })), [weights]);
  const high = Math.max(5, Math.ceil(points.at(-1)!.reward));
  const x = (i: number) => M.left + (i / (DRAWS.length - 1)) * (W - M.left - M.right);
  const y = (v: number) => M.top + ((high - v) / high) * (H - M.top - M.bottom);
  const line = (key: "quality" | "reward") => points.map((p, i) => `${i ? "L" : "M"}${x(i).toFixed(1)} ${y(p[key]).toFixed(1)}`).join("");
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">
        Or no training: best of n <span className="tag">calculated</span>
      </h2>
      <ul className="viz-legend">
        <li data-key="weights">true quality</li>
        <li data-key="kv">reward</li>
      </ul>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={points.map((p) => `Best of ${p.n}: quality ${two(p.quality)}`).join(", ")}>
        {Array.from({ length: high + 1 }, (_, v) => (
          <g key={v}>
            <path className="chart-grid" d={`M${M.left} ${y(v)}H${W - M.right}`} />
            <text className="chart-tick" x={M.left - 7} y={y(v) + 4} textAnchor="end">
              {v}
            </text>
          </g>
        ))}
        {trained > 0 ? <path className="chart-ref" d={`M${M.left} ${y(trained)}H${W - M.right}`} /> : null}
        <path className="chart-line" d={line("reward")} />
        <path className="chart-line" data-series="1" d={line("quality")} />
        {points.map((p, i) => (
          <g key={p.n} onPointerMove={tip.show(`Best of ${p.n}: reward ${two(p.reward)}, true quality ${two(p.quality)}`)} onPointerLeave={tip.hide}>
            <circle className="chart-dot" cx={x(i)} cy={y(p.reward)} r={4} />
            <circle className="chart-dot" data-series="1" cx={x(i)} cy={y(p.quality)} r={4} />
            <text className="chart-tick" x={x(i)} y={H - 20} textAnchor="middle">
              {p.n}
            </text>
            <rect className="chart-hit" x={x(i) - 18} y={M.top} width={36} height={H - M.top - 16} />
          </g>
        ))}
        <text className="chart-tick" x={(M.left + W - M.right) / 2} y={H - 4} textAnchor="middle">
          answers written, best score kept
        </text>
      </svg>
      <p className="viz-axis-text" data-steady="">
        Uses the first reward model. {trained > 0 ? "Dashed: your trained model. " : ""}Simple and gentle, but every question costs n answers.
      </p>
      {tip.node}
    </div>
  );
}
