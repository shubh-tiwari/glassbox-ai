import * as React from "react";
import { dpoStep, klNats, sftStep, softmax, type Pair } from "@glassbox/inference-core";
import { Segmented, Slider } from "../components/controls";
import { Lesson, type LessonStep } from "../components/Lesson";
import { useTooltip } from "../components/Tooltip";
import { PlayerBar, usePlayer } from "../components/motion";
import { VisualizerPage } from "../components/VisualizerPage";
import { EXERCISES } from "../practice-files";
import { trainingStage } from "../study/training";
import { go } from "../study/route";
import "./viz.css";

const STAGE = trainingStage("sft-vs-dpo");
const ANSWERS = [
  { name: "Correct, with steps", short: "with steps" },
  { name: "Correct but curt", short: "curt" },
  { name: "Vague", short: "vague" },
  { name: "Long and padded", short: "padded" },
  { name: "Confident and wrong", short: "wrong" },
  { name: "Refuses", short: "refuses" },
] as const;
const START = [0.1, 0.22, 0.3, 0.18, 0.15, 0.05];
const START_SCORES = START.map(Math.log);
const DEMOS = { careful: { label: "Careful", mix: [0.7, 0.2, 0, 0.1, 0, 0] }, sloppy: { label: "Sloppy", mix: [0.3, 0.2, 0.2, 0.2, 0.1, 0] } } as const;
const PAIRS: readonly Pair[] = [
  [0, 3],
  [0, 4],
  [1, 2],
  [0, 1],
];
const PHASE = 200;
const RATE = 1;
type Method = "sft" | "dpo" | "both";
const METHODS: readonly { value: Method; label: string }[] = [
  { value: "sft", label: "SFT" },
  { value: "dpo", label: "DPO" },
  { value: "both", label: "Both" },
];
const pct = (x: number) => (x > 0 && x < 0.005 ? "<1%" : `${(x * 100).toFixed(0)}%`);

interface State {
  method: Method;
  demos: keyof typeof DEMOS;
  /** Which entries of PAIRS are used. */
  pairs: readonly boolean[];
  agreement: number;
  beta: number;
}

const BASE: State = { method: "sft", demos: "careful", pairs: [true, true, true, false], agreement: 90, beta: 0.5 };

// Most of the change happens early, so the first 40 steps of a phase play one at a time and the rest five at a time.
const SLOW = 40;
const TICKS = SLOW + (PHASE - SLOW) / 5;
/** The training step at a moment of the clock, and the other way round. */
function stepAt(t: number, phases: number): number {
  const phase = Math.min(phases - 1, Math.floor(t * phases));
  const tick = (t * phases - phase) * TICKS;
  return phase * PHASE + Math.round(tick <= SLOW ? tick : SLOW + (tick - SLOW) * 5);
}
function timeOf(step: number, phases: number): number {
  const phase = Math.min(phases - 1, Math.floor(step / PHASE));
  const rest = step - phase * PHASE;
  return (phase + (rest <= SLOW ? rest : SLOW + (rest - SLOW) / 5) / TICKS) / phases;
}

export function SftDpoPage({ tab }: { tab: string | null }) {
  const [s, setS] = React.useState<State>(BASE);
  const phases = s.method === "both" ? 2 : 1;
  const player = usePlayer(6 * phases);
  const step = stepAt(player.t, phases);
  /** A changed setting shows the trained result at once; an example is trained from the start. */
  const set = (patch: Partial<State>) => {
    setS((prev) => ({ ...prev, ...patch }));
    player.finish();
  };
  const preset = (label: string, patch: Partial<State>) => {
    const goal = { ...BASE, ...patch };
    return { label, run: () => (setS(goal), player.show(0, 1)), on: JSON.stringify(s) === JSON.stringify(goal) };
  };

  const history = React.useMemo(() => {
    const mix = DEMOS[s.demos].mix;
    const pairs = PAIRS.filter((_, i) => s.pairs[i]);
    const out: { p: number[]; loss: number; phase: "SFT" | "DPO" }[] = [];
    let scores: readonly number[] = START_SCORES;
    const run = (phase: "SFT" | "DPO", advance: (z: readonly number[]) => { scores: readonly number[]; loss: number }) => {
      for (let i = 0; i <= PHASE; i++) {
        const next = advance(scores);
        // The first point of a second phase repeats the last of the first, so it is not recorded twice.
        if (i > 0 || out.length === 0) out.push({ p: softmax(scores), loss: next.loss, phase });
        if (i < PHASE) scores = next.scores;
      }
    };
    if (s.method !== "dpo") run("SFT", (z) => sftStep(z, mix, RATE));
    if (s.method !== "sft") {
      const options = { reference: scores, pairs, agreement: s.agreement / 100, beta: s.beta };
      run("DPO", (z) => dpoStep(z, options, RATE));
    }
    return out;
  }, [s.method, s.demos, s.pairs, s.agreement, s.beta]);
  const now = history[step]!;

  const steps: LessonStep[] = [
    {
      title: "SFT: copy these examples",
      body: (
        <>
          <p>
            <b>Supervised fine-tuning</b> shows the model finished answers and raises their probability. The orange marks show what share of the examples each kind of answer has.
          </p>
          <p>Given enough steps, the model gives each kind of answer exactly as often as the examples do. It cannot tell a good example from a bad one.</p>
        </>
      ),
      tries: [preset("Careful examples", {}), preset("Sloppy examples", { demos: "sloppy" })],
      watch: "Every bar ends up at its orange mark, including the padded answers. With sloppy examples it learns the wrong answers too.",
    },
    {
      title: "DPO: this one is better than that one",
      body: (
        <>
          <p>
            <b>Direct preference optimization</b> learns from pairs. Someone reads two answers and picks the better one. The model widens the gap between the two.
          </p>
          <p>So it can learn what <b>not</b> to do, which SFT has no way to say. But it learns only what you compare.</p>
        </>
      ),
      tries: [preset("Three pairs", { method: "dpo" }), preset("Add “with steps” over “curt”", { method: "dpo", pairs: [true, true, true, true] })],
      watch: "With three pairs the curt answer does as well as the best one, because nobody compared them. One more pair settles it.",
    },
    {
      title: "Beta is a leash",
      body: (
        <>
          <p>Pushed too hard, a model gets good at pleasing the labellers and worse at everything else. So DPO measures every change against a frozen copy of the model it started from.</p>
          <p>
            <b>Beta</b> sets how much that copy counts. When a pair is trained to the end, its gap has grown by:
          </p>
          <p className="sum">ln(agree ÷ disagree) ÷ beta</p>
        </>
      ),
      tries: [0.5, 1, 2].map((beta) => preset(`Beta ${beta}`, { method: "dpo", beta })),
      watch: "“Moved from the start” shrinks as beta grows, and more of the bad answers stay.",
    },
    {
      title: "People have to agree",
      body: (
        <>
          <p>Labellers disagree, and the model learns how sure they are together. If 90% pick the same answer, the gap grows a lot. If they split evenly, there is nothing to learn.</p>
          <p>That is why clear instructions for labellers matter as much as the number of pairs.</p>
        </>
      ),
      tries: [50, 70, 90].map((agreement) => preset(`${agreement}% agree`, { method: "dpo", agreement })),
      watch: "At 50% the model does not move at all, whatever the other settings.",
    },
    {
      title: "In practice: both",
      body: (
        <>
          <p>The two are usually combined. SFT first gets the model to give good answers at all. DPO then pushes down the flaws it picked up along the way.</p>
          <p>The leash now ties the model to the SFT version, not to the original one.</p>
        </>
      ),
      tries: [preset("SFT only", {}), preset("DPO only", { method: "dpo" }), preset("Both", { method: "both" })],
      watch: "The best answer: SFT gives it 70% of the time, DPO alone 48%, both together 88%.",
    },
  ];

  return (
    <VisualizerPage
      route="sft-vs-dpo"
      tab={tab}
      name="SFT vs. DPO"
      title="Show it good answers, or tell it which is better."
      lede="One prompt, “How do I reset my password?”, and six kinds of answer. Tune the model with examples, with comparisons, or with both, and see what each can and cannot teach."
      code={{
        title: "Both losses and their gradients, in NumPy",
        body: (
          <>
            <code>sft_step</code> copies examples, <code>dpo_step</code> learns from pairs. This is the reference answer to the exercise in the Practice tab, so try that first if you want to write it
            yourself.
          </>
        ),
      }}
      exercise={EXERCISES.sftVsDpo}
      questions={STAGE.questions}
      compute={STAGE.compute}
    >
      {(learning) => (
        <>
          <div className="lab" data-learning={learning ? "" : undefined}>
            <aside className="panel controls" aria-label="Tuning settings">
              <Segmented label="Method" value={s.method} options={METHODS} onChange={(method) => set({ method })} />
              {s.method !== "dpo" ? <Segmented label="Examples (SFT)" value={s.demos} options={(["careful", "sloppy"] as const).map((d) => ({ value: d, label: DEMOS[d].label }))} onChange={(demos) => set({ demos })} /> : null}
              {s.method !== "sft" ? (
                <>
                  <div className="ctl" role="group" aria-label="Pairs">
                    <div className="ctl-head">
                      <span>Pairs (DPO): better over worse</span>
                    </div>
                    <div className="tries" data-stack="">
                      {PAIRS.map(([w, l], i) => (
                        <button key={i} type="button" className="try" aria-pressed={s.pairs[i]!} onClick={() => set({ pairs: s.pairs.map((on, j) => (j === i ? !on : on)) })}>
                          {ANSWERS[w]!.short} &gt; {ANSWERS[l]!.short}
                        </button>
                      ))}
                    </div>
                  </div>
                  <Slider label="Labellers who agree" value={s.agreement} min={50} max={95} step={5} display={`${s.agreement}%`} onChange={(agreement) => set({ agreement })} />
                  <Segmented label="Beta" value={s.beta} options={[0.5, 1, 2].map((b) => ({ value: b, label: `${b}` }))} onChange={(beta) => set({ beta })} />
                </>
              ) : null}
            </aside>

            <section className="viz-main" aria-label="Tuning result">
              <PlayerBar player={player} label="Tune the model">
                {now.phase} step <b>{now.phase === "DPO" && phases === 2 ? step - PHASE : step}</b> of {PHASE} · best answer <b>{pct(now.p[0]!)}</b> · vague or wrong <b>{pct(now.p[2]! + now.p[4]!)}</b>
              </PlayerBar>
              <div className="viz-figure">
                <h2 className="viz-figure-title">
                  How often the model gives each answer <span className="tag">exact gradients</span>
                </h2>
                <ul className="viz-legend">
                  <li data-key="now">now</li>
                  <li data-key="before">before tuning</li>
                  {s.method !== "dpo" ? <li data-key="seen">share of the examples</li> : null}
                </ul>
                <ol className="prob-bars tune-bars">
                  {ANSWERS.map((a, i) => (
                    <li key={a.name}>
                      <span className="prob-name">{a.name}</span>
                      <span className="prob-track">
                        <span className="prob-before" style={{ width: `${START[i]! * 100}%` }} />
                        <span className="prob-after" style={{ width: `${now.p[i]! * 100}%` }} />
                        {s.method !== "dpo" ? <span className="prob-seen" style={{ left: `${DEMOS[s.demos].mix[i]! * 100}%` }} /> : null}
                      </span>
                      <span className="prob-value">
                        {pct(START[i]!)} → <b>{pct(now.p[i]!)}</b>
                      </span>
                    </li>
                  ))}
                </ol>
              </div>
              <dl className="viz-stats">
                <div>
                  <dt>Best answer</dt>
                  <dd>
                    {pct(now.p[0]!)}
                    <small>correct, with steps; was {pct(START[0]!)}</small>
                  </dd>
                </div>
                <div>
                  <dt>Vague or wrong</dt>
                  <dd>
                    {pct(now.p[2]! + now.p[4]!)}
                    <small>was {pct(START[2]! + START[4]!)}</small>
                  </dd>
                </div>
                <div>
                  <dt>Moved from the start</dt>
                  <dd>
                    {klNats(now.p, START).toFixed(2)}
                    <small>KL divergence, in nats</small>
                  </dd>
                </div>
                <div>
                  <dt>{now.phase} loss</dt>
                  <dd>
                    {now.phase === "DPO" && !s.pairs.some(Boolean) ? "–" : now.loss.toFixed(2)}
                    <small>{now.phase === "DPO" ? "starts at ln 2 = 0.69" : "lowest possible: " + (-DEMOS[s.demos].mix.reduce<number>((sum, e) => (e > 0 ? sum + e * Math.log(e) : sum), 0)).toFixed(2)}</small>
                  </dd>
                </div>
              </dl>
              <TuneChart history={history} step={step} both={s.method === "both"} onPick={(v) => player.seek(timeOf(v, phases))} />
            </section>

            {learning ? <Lesson label="Lesson: SFT and DPO" steps={steps} onClose={() => go("sft-vs-dpo")} /> : null}
          </div>
          <div className="below">
            <section className="panel" aria-labelledby="sd-table">
              <h2 id="sd-table">Side by side</h2>
              <table className="viz-table" data-plain="">
                <thead>
                  <tr>
                    <th />
                    <th scope="col">SFT</th>
                    <th scope="col">DPO</th>
                  </tr>
                </thead>
                <tbody>
                  {[
                    ["Data", "prompt, good answer", "prompt, better, worse"],
                    ["Teaches", "“answer like this”", "“this, not that”"],
                    ["Ends at", "a copy of the examples", "a set distance away"],
                    ["Needs", "one model", "plus a frozen copy"],
                  ].map(([k, a, b]) => (
                    <tr key={k}>
                      <th scope="row">{k}</th>
                      <td>{a}</td>
                      <td>{b}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </section>
            <section className="panel" aria-labelledby="sd-real">
              <h2 id="sd-real">How this differs from a real model</h2>
              <dl className="viz-facts">
                <dt>answers</dt>
                <dd>Six fixed ones here. A real model scores every possible text, token by token.</dd>
                <dt>spill-over</dt>
                <dd>Here, training one answer changes others only by taking their share. In a real network they share weights, so teaching one thing can change unrelated ones.</dd>
                <dt>beta</dt>
                <dd>Often set near 0.1 in practice, on real log-probabilities. The values here suit this small model.</dd>
              </dl>
            </section>
          </div>
        </>
      )}
    </VisualizerPage>
  );
}

/* ── The good and the bad share, over training ───────────────────────── */

function TuneChart({ history, step, both, onPick }: { history: readonly { p: readonly number[] }[]; step: number; both: boolean; onPick: (step: number) => void }) {
  const tip = useTooltip();
  const W = 720;
  const H = 200;
  const M = { left: 44, right: 118, top: 20, bottom: 38 };
  const last = history.length - 1;
  const x = (i: number) => M.left + (i / last) * (W - M.left - M.right);
  const y = (v: number) => H - M.bottom - v * (H - M.top - M.bottom);
  const good = (i: number) => history[i]!.p[0]!;
  const bad = (i: number) => history[i]!.p[2]! + history[i]!.p[4]!;
  const line = (f: (i: number) => number) => history.slice(0, step + 1).map((_, i) => `${i ? "L" : "M"}${x(i).toFixed(1)} ${y(f(i)).toFixed(1)}`).join(" ");
  const index = (event: React.PointerEvent<SVGRectElement> | React.MouseEvent<SVGRectElement>) => {
    const box = event.currentTarget.getBoundingClientRect();
    return Math.round(Math.min(1, Math.max(0, (event.clientX - box.left) / box.width)) * last);
  };
  // Labels sit at the right edge; keep them apart when the lines meet.
  const [g, b] = [y(good(step)), y(bad(step))];
  const push = Math.abs(g - b) < 15 ? (15 - Math.abs(g - b)) / 2 : 0;
  const up = g <= b ? 1 : -1;
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">During training</h2>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`After ${step} steps: best answer ${pct(good(step))}, vague or wrong ${pct(bad(step))}.`}>
        {[0, 0.25, 0.5, 0.75, 1].map((v) => (
          <g key={v}>
            <path className="chart-grid" d={`M${M.left} ${y(v)} H${W - M.right}`} />
            <text className="chart-tick" x={M.left - 8} y={y(v) + 4} textAnchor="end">
              {v * 100}%
            </text>
          </g>
        ))}
        {[0, 0.25, 0.5, 0.75, 1].map((f) => (
          <text key={f} className="chart-tick" x={x(f * last)} y={H - M.bottom + 17} textAnchor="middle">
            {f * last}
          </text>
        ))}
        <text className="viz-axis-label" x={M.left} y={H - 4}>
          TRAINING STEPS
        </text>
        {both ? (
          <g>
            <path className="chart-ref" d={`M${x(PHASE)} ${M.top - 6} V${H - M.bottom}`} />
            <text className="chart-ref-text" x={x(PHASE) - 8} y={M.top - 8} textAnchor="end">
              SFT
            </text>
            <text className="chart-ref-text" x={x(PHASE) + 8} y={M.top - 8}>
              DPO
            </text>
          </g>
        ) : null}
        <path className="chart-line" data-series="1" d={line(good)} />
        <path className="chart-line" d={line(bad)} />
        <circle className="chart-dot" data-series="1" cx={x(step)} cy={g} r={5} />
        <circle className="chart-dot" cx={x(step)} cy={b} r={5} />
        <text className="chart-here" x={x(step) + 10} y={g + 4 - up * push}>
          best answer
        </text>
        <text className="chart-here" x={x(step) + 10} y={b + 4 + up * push}>
          vague or wrong
        </text>
        <rect className="chart-hit" style={{ cursor: "pointer" }} x={M.left} y={M.top} width={W - M.left - M.right} height={H - M.top - M.bottom} onClick={(e) => onPick(index(e))} onPointerMove={(e) => tip.show(`Step ${index(e)}: best ${pct(good(index(e)))}, vague or wrong ${pct(bad(index(e)))}`)(e)} onPointerLeave={tip.hide} />
      </svg>
      {tip.node}
    </div>
  );
}
