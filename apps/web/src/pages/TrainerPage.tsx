import * as React from "react";
import { bigramData, bigramProbs, entropyFloor, sampleIndex, seededRandom, trainBigram } from "@glassbox/inference-core";
import expected from "../../../../practice/08-next-token-trainer/expected.json";
import { Slider } from "../components/controls";
import { Lesson, type LessonStep } from "../components/Lesson";
import { useTooltip } from "../components/Tooltip";
import { VisualizerPage } from "../components/VisualizerPage";
import { EXERCISES } from "../practice-files";
import { trainingStage } from "../study/training";
import { go } from "../study/route";
import "./viz.css";

const STAGE = trainingStage("next-token-trainer");
const TRAIN = bigramData(expected.train.split(" "));
const HELD_OUT = bigramData(expected.held_out.split(" "), TRAIN.vocab);
const FLOOR = entropyFloor(TRAIN);
const VOCAB = TRAIN.vocab;
const STEPS = 100;
const RATES = [0.5, 1, 2, 5, 10, 20, 40, 60, 100];
const pct = (x: number, digits = 0) => `${(x * 100).toFixed(digits)}%`;

interface State {
  rate: number;
  step: number;
  /** The current token whose row is being read. */
  at: number;
  seed: number;
}

export function TrainerPage({ tab }: { tab: string | null }) {
  const [s, setS] = React.useState<State>({ rate: 5, step: 0, at: 0, seed: 1 });
  const [playing, setPlaying] = React.useState(false);
  const set = (patch: Partial<State>) => setS((prev) => ({ ...prev, ...patch }));
  const run = React.useMemo(() => trainBigram(TRAIN, HELD_OUT, s.rate, STEPS), [s.rate]);
  const probs = bigramProbs(run.logits[s.step]!);
  const best = run.heldOutLoss.indexOf(Math.min(...run.heldOutLoss));

  React.useEffect(() => {
    if (!playing) return;
    if (s.step >= STEPS) {
      setPlaying(false);
      return;
    }
    const timer = window.setTimeout(() => setS((prev) => ({ ...prev, step: prev.step + 1 })), 70);
    return () => window.clearTimeout(timer);
  }, [playing, s.step]);

  const to = (patch: Partial<State>) => {
    setPlaying(false);
    set(patch);
  };
  const train = (patch: Partial<State> = {}) => {
    set({ step: 0, ...patch });
    setPlaying(true);
  };

  const sample = React.useMemo(() => {
    const random = seededRandom(s.seed);
    let token = 0;
    const out = [VOCAB[token]!];
    for (let i = 0; i < 17; i++) {
      token = sampleIndex(probs[token]!, random());
      out.push(VOCAB[token]!);
    }
    return out.join(" ");
  }, [probs, s.seed]);

  const row = TRAIN.counts[s.at]!;
  const seen = row.reduce((a, b) => a + b, 0);

  const steps: LessonStep[] = [
    {
      title: "Text is its own answer key",
      body: (
        <>
          <p>
            A language model learns to guess the next token. The training text already contains every answer, so nobody has to label anything.
          </p>
          <p>This one is as small as they get: it looks only at the current word. The grid is the whole model, one row per word, showing how likely each next word is.</p>
        </>
      ),
      tries: [
        { label: "Untrained", run: () => to({ rate: 5, step: 0, at: 0 }), on: s.step === 0 },
        { label: "Train it", run: () => train({ rate: 5, at: 0 }) },
      ],
      watch: "Every cell starts at 11%, one in nine. As it trains, a few cells light up and the generated text starts to look like sentences.",
    },
    {
      title: "Loss measures surprise",
      body: (
        <>
          <p>
            For each pair in the text, take the probability the model gave to the word that really came next. The <b>loss</b> is the average of −ln of that: 0 for perfect certainty, larger for surprise.
          </p>
          <p className="sum">untrained loss = ln({VOCAB.length}) = {Math.log(VOCAB.length).toFixed(3)}</p>
          <p>It cannot reach 0 here. After “the” come four different words, and no model can know which. The best possible is the floor, {FLOOR.toFixed(3)}.</p>
        </>
      ),
      tries: [0, 10, 50].map((step) => ({ label: `Step ${step}`, run: () => to({ rate: 5, step }), on: s.step === step })),
      watch: "The blue line approaching the dashed floor.",
    },
    {
      title: "Learning is “predicted minus actual”",
      body: (
        <>
          <p>
            The <b>gradient</b> says which way to move each score. For this loss it is simple: the predicted probability minus how often the word really came next.
          </p>
          <p>Scores for words predicted too often go down, and too rarely go up. When the two match, the gradient is zero and learning stops.</p>
        </>
      ),
      tries: [
        { label: "“the”, step 0", run: () => to({ rate: 5, step: 0, at: 0 }), on: s.step === 0 && s.at === 0 },
        { label: "“the”, step 5", run: () => to({ rate: 5, step: 5, at: 0 }), on: s.step === 5 && s.at === 0 },
        { label: "“the”, step 100", run: () => to({ rate: 5, step: 100, at: 0 }), on: s.step === 100 && s.at === 0 },
      ],
      watch: "The table for “the”: the difference column shrinks toward zero.",
    },
    {
      title: "The learning rate sets the stride",
      body: (
        <>
          <p>
            Each step moves the scores by the gradient times the <b>learning rate</b>. Too small and training crawls. Too large and it steps over the answer and lands further away.
          </p>
        </>
      ),
      tries: [1, 10, 60].map((rate) => ({ label: `Rate ${rate}`, run: () => to({ rate, step: 100 }), on: s.rate === rate })),
      watch: "At 1 the training loss is still 0.16 above the floor after 100 steps. At 60 it jumps up and down and never settles.",
    },
    {
      title: "Stop before it memorises",
      body: (
        <>
          <p>
            The orange line is the loss on <b>held-out</b> text the model never trains on. It falls at first, then turns up while the training loss keeps falling.
          </p>
          <p>
            That is <b>overfitting</b>. In the training text, “mat” is always followed by a full stop, so the model becomes certain of it. The held-out text says “the mat saw the cat”.
          </p>
        </>
      ),
      tries: [
        { label: "Best point", run: () => to({ rate: 20, step: 11 }), on: s.rate === 20 && s.step === 11 },
        { label: "Too long", run: () => to({ rate: 20, step: 100 }), on: s.rate === 20 && s.step === 100 },
      ],
      watch: "Held-out loss goes from 0.98 up to 1.06, while training loss goes from 0.72 down to 0.67.",
    },
  ];

  return (
    <VisualizerPage
      route="next-token-trainer"
      tab={tab}
      name="Next-token trainer"
      eyebrow="Training · Visualizer"
      title="Watch a language model learn from four sentences."
      lede="This model is a table: one row per word, holding a score for every possible next word. It is trained live in your browser with the same loss and gradient large models use."
      code={{
        title: "Loss, gradient and training loop in about 60 lines",
        body: (
          <>
            <code>loss</code> is cross-entropy, <code>gradient</code> is “predicted minus actual”, and <code>train</code> is the loop. This is the reference answer to the exercise in the Practice tab, so
            try that first if you want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.trainer}
      questions={STAGE.questions}
      compute={STAGE.compute}
    >
      {(learning) => (
        <>
          <div className="lab" data-learning={learning ? "" : undefined}>
            <aside className="panel controls" aria-label="Training settings">
              <Slider label="Learning rate" value={RATES.indexOf(s.rate)} min={0} max={RATES.length - 1} display={`${s.rate}`} hint="Large by usual standards, because the gradient is averaged over so little text." onChange={(i) => set({ rate: RATES[i]! })} />
              <Slider label="Training step" value={s.step} min={0} max={STEPS} onChange={(step) => to({ step })} />
              <div className="tries">
                <button type="button" className="try" onClick={() => (playing ? setPlaying(false) : s.step >= STEPS ? train() : setPlaying(true))}>
                  {playing ? "Pause" : s.step >= STEPS ? "Train again" : "Train"}
                </button>
                <button type="button" className="try" onClick={() => to({ step: Math.min(STEPS, s.step + 1) })} disabled={s.step >= STEPS}>
                  + 1 step
                </button>
                <button type="button" className="try" onClick={() => to({ step: 0 })} disabled={s.step === 0}>
                  Reset
                </button>
              </div>
              <div className="ctl">
                <div className="ctl-head">
                  <span>Training text</span>
                </div>
                <p className="corpus">{expected.train}</p>
                <div className="ctl-head">
                  <span>Held-out text</span>
                </div>
                <p className="corpus">{expected.held_out}</p>
              </div>
            </aside>

            <section className="viz-main" aria-label="Training run">
              <LossChart train={run.trainLoss} heldOut={run.heldOutLoss} step={s.step} onPick={(step) => to({ step })} />
              <dl className="viz-stats">
                <div>
                  <dt>Training loss</dt>
                  <dd>{run.trainLoss[s.step]!.toFixed(3)}</dd>
                </div>
                <div>
                  <dt>Held-out loss</dt>
                  <dd>
                    {run.heldOutLoss[s.step]!.toFixed(3)}
                    <small>best {run.heldOutLoss[best]!.toFixed(3)} at step {best}</small>
                  </dd>
                </div>
                <div>
                  <dt>Perplexity</dt>
                  <dd>
                    {Math.exp(run.trainLoss[s.step]!).toFixed(2)}
                    <small>like guessing among this many</small>
                  </dd>
                </div>
                <div>
                  <dt>Floor</dt>
                  <dd>
                    {FLOOR.toFixed(3)}
                    <small>best possible on this text</small>
                  </dd>
                </div>
              </dl>
              <ProbGrid probs={probs} at={s.at} step={s.step} onPick={(at) => set({ at })} />
            </section>

            {learning ? <Lesson label="Lesson: training a language model" steps={steps} onClose={() => go("next-token-trainer")} /> : null}
          </div>

          <div className="below">
            <section className="panel" aria-labelledby="tr-row">
              <h2 id="tr-row">
                After “{VOCAB[s.at]}”: predicted minus actual <span className="tag">calculated</span>
              </h2>
              <table className="viz-table" data-plain="">
                <thead>
                  <tr>
                    <th scope="col">Next word</th>
                    <th scope="col">Predicted</th>
                    <th scope="col">Actual</th>
                    <th scope="col">Difference</th>
                  </tr>
                </thead>
                <tbody>
                  {VOCAB.map((word, j) => {
                    const actual = row[j]! / seen;
                    const diff = probs[s.at]![j]! - actual;
                    return (
                      <tr key={word} data-hidden={actual === 0 ? "" : undefined}>
                        <th scope="row">{word}</th>
                        <td>{pct(probs[s.at]![j]!, 1)}</td>
                        <td>{pct(actual, 1)}</td>
                        <td>
                          {Math.abs(diff) < 0.0005 ? "0.0" : `${diff > 0 ? "+" : "−"}${Math.abs(diff * 100).toFixed(1)}`} {Math.abs(diff) < 0.0005 ? "" : diff > 0 ? "↓ lower it" : "↑ raise it"}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </section>
            <section className="panel" aria-labelledby="tr-gen">
              <h2 id="tr-gen">What it writes at step {s.step}</h2>
              <p className="prompt-box">{sample}</p>
              <div className="tries" style={{ marginTop: 12 }}>
                <button type="button" className="try" onClick={() => set({ seed: s.seed + 1 })}>
                  Write another
                </button>
              </div>
              <p className="note">
                Each word is drawn from the row of the word before it. The model remembers nothing further back, so even a fully trained one wanders. That is the problem attention solves.
              </p>
            </section>
          </div>
        </>
      )}
    </VisualizerPage>
  );
}

/* ── Both losses over training ───────────────────────────────────────── */

function LossChart({ train, heldOut, step, onPick }: { train: readonly number[]; heldOut: readonly number[]; step: number; onPick: (step: number) => void }) {
  const tip = useTooltip();
  const W = 720;
  const H = 236;
  const M = { left: 44, right: 84, top: 14, bottom: 38 };
  const yMax = Math.max(2.5, Math.ceil(Math.max(...train, ...heldOut) * 2) / 2);
  const x = (t: number) => M.left + (t / STEPS) * (W - M.left - M.right);
  const y = (v: number) => H - M.bottom - (v / yMax) * (H - M.top - M.bottom);
  const path = (list: readonly number[]) => list.slice(0, step + 1).map((v, t) => `${t ? "L" : "M"}${x(t).toFixed(1)} ${y(v).toFixed(1)}`).join(" ");
  const at = (event: React.PointerEvent<SVGRectElement> | React.MouseEvent<SVGRectElement>) => {
    const box = event.currentTarget.getBoundingClientRect();
    return Math.round(Math.min(1, Math.max(0, (event.clientX - box.left) / box.width)) * STEPS);
  };
  const tick = yMax > 4 ? 1 : 0.5;
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">
        Loss after each step <span className="tag">trained in your browser</span>
      </h2>
      <ul className="viz-legend">
        <li data-key="weights">Training text</li>
        <li data-key="kv">Held-out text</li>
      </ul>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`At step ${step}, training loss ${train[step]!.toFixed(3)}, held-out loss ${heldOut[step]!.toFixed(3)}.`}>
        {Array.from({ length: Math.round(yMax / tick) + 1 }, (_, i) => i * tick).map((t) => (
          <g key={t}>
            <path className="chart-grid" d={`M${M.left} ${y(t)} H${W - M.right}`} />
            <text className="chart-tick" x={M.left - 8} y={y(t) + 4} textAnchor="end">
              {t.toFixed(1)}
            </text>
          </g>
        ))}
        {[0, 20, 40, 60, 80, 100].map((t) => (
          <text key={t} className="chart-tick" x={x(t)} y={H - M.bottom + 17} textAnchor="middle">
            {t}
          </text>
        ))}
        <text className="viz-axis-label" x={M.left} y={H - 4}>
          TRAINING STEP
        </text>
        <path className="chart-ref" d={`M${M.left} ${y(FLOOR)} H${W - M.right}`} />
        <text className="chart-ref-text" x={W - M.right + 8} y={y(FLOOR) + 4}>
          floor {FLOOR.toFixed(2)}
        </text>
        <path className="chart-line" d={path(heldOut)} />
        <path className="chart-line" data-series="1" d={path(train)} />
        <circle className="chart-dot" cx={x(step)} cy={y(heldOut[step]!)} r={5} />
        <circle className="chart-dot" data-series="1" cx={x(step)} cy={y(train[step]!)} r={5} />
        <rect
          className="chart-hit"
          style={{ cursor: "pointer" }}
          x={M.left}
          y={M.top}
          width={W - M.left - M.right}
          height={H - M.top - M.bottom}
          onClick={(e) => onPick(at(e))}
          onPointerMove={(e) => {
            const t = at(e);
            tip.show(`Step ${t} · training ${train[t]!.toFixed(3)} · held-out ${heldOut[t]!.toFixed(3)}`)(e);
          }}
          onPointerLeave={tip.hide}
        />
      </svg>
      {tip.node}
    </div>
  );
}

/* ── The model itself: p(next | current) ─────────────────────────────── */

function ProbGrid({ probs, at, step, onPick }: { probs: readonly (readonly number[])[]; at: number; step: number; onPick: (at: number) => void }) {
  const tip = useTooltip();
  const COL = 68;
  const ROW = 32;
  const X0 = 90;
  const Y0 = 30;
  const N = VOCAB.length;
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">The whole model at step {step}: chance of each next word</h2>
      <svg viewBox={`0 0 ${X0 + N * COL + 8} ${Y0 + N * ROW + 26}`} role="group" aria-label={`Next-word probabilities. The row for “${VOCAB[at]}” is selected.`}>
        {VOCAB.map((word, j) => (
          <text key={word} className="viz-row-label" x={X0 + j * COL + COL / 2 - 1} y={19} textAnchor="middle">
            {word}
          </text>
        ))}
        {VOCAB.map((word, i) => (
          <g key={word} className="grid-row" role="button" tabIndex={0} aria-label={`Show the row for ${word}`} onClick={() => onPick(i)} onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && (e.preventDefault(), onPick(i))}>
            <text className="viz-row-label" data-on={i === at ? "" : undefined} x={X0 - 12} y={Y0 + i * ROW + 20} textAnchor="end">
              {word}
            </text>
            {VOCAB.map((next, j) => {
              const p = probs[i]![j]!;
              return (
                <g key={next} onPointerMove={tip.show(`After “${word}”, “${next}”: ${pct(p, 1)} · seen ${TRAIN.counts[i]![j]}× in training, ${HELD_OUT.counts[i]![j]}× in held-out`)} onPointerLeave={tip.hide}>
                  <rect className="viz-cell" x={X0 + j * COL} y={Y0 + i * ROW} width={COL - 3} height={ROW - 3} rx={2} style={{ fill: `color-mix(in srgb, var(--anatomy-strong) ${(p * 92).toFixed(1)}%, transparent)` }} />
                  <text className="viz-cell-text" data-inverse={p > 0.5 ? "" : undefined} x={X0 + j * COL + COL / 2 - 1.5} y={Y0 + i * ROW + 19} textAnchor="middle">
                    {p < 0.005 ? "0" : pct(p)}
                  </text>
                </g>
              );
            })}
          </g>
        ))}
        <rect className="viz-row-ring" x={X0 - 3} y={Y0 + at * ROW - 3} width={N * COL + 3} height={ROW + 3} rx={3} />
        <text className="viz-axis-note" x={X0} y={Y0 + N * ROW + 18}>
          Rows: the current word. Columns: the next word. Click a row to see its numbers.
        </text>
      </svg>
      {tip.node}
    </div>
  );
}
