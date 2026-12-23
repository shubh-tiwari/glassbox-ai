import * as React from "react";
import { entropyBits, sampleIndex, seededRandom, softmax, topK, topP } from "@glassbox/inference-core";
import expected from "../../../../practice/03-sampling/expected.json";
import { Segmented, Slider } from "../components/controls";
import { Lesson, type LessonStep } from "../components/Lesson";
import { useTooltip } from "../components/Tooltip";
import { PlayerBar, usePlayer } from "../components/motion";
import { VisualizerPage } from "../components/VisualizerPage";
import { EXERCISES } from "../practice-files";
import { resolveCompute } from "../study/StageView";
import { go } from "../study/route";
import { TEXT_TRACK, defaultTextCtx } from "../study/text";
import "./viz.css";

/** Ten candidate tokens and their scores for three prompts. Written by hand; the first set is the one the exercise uses. */
const PROMPTS = {
  sure: { label: "Confident", prompt: "The capital of France is", tokens: expected.tokens, logits: expected.logits },
  open: { label: "Open", prompt: "My favourite food is", tokens: ["pizza", "pasta", "sushi", "chocolate", "rice", "curry", "anything", "a", "definitely", "cheese"], logits: [3.0, 2.8, 2.7, 2.5, 2.3, 2.2, 2.0, 1.9, 1.6, 1.5] },
  certain: { label: "Near-certain", prompt: "2 + 2 =", tokens: ["4", "four", "5", "22", "3", "?", "2", "0", "the", "a"], logits: [9.5, 4.0, 3.2, 2.8, 2.5, 1.5, 1.2, 1.0, 0.5, 0.3] },
} as const;
type PromptId = keyof typeof PROMPTS;

const STAGE = TEXT_TRACK.stages.find((stage) => stage.id === "sample")!;
const COMPUTE = (STAGE.compute ?? []).map((q) => resolveCompute(q, defaultTextCtx()));
const pct = (x: number, digits = 1) => `${(x * 100).toFixed(digits)}%`;

interface State {
  prompt: PromptId;
  temperature: number;
  k: number;
  p: number;
  /** How many random numbers have been drawn. The numbers themselves depend only on the seed. */
  draws: number;
  /** Draws made before the last press: the player shows the ones after it. */
  from: number;
  seed: number;
}

export function SamplingPage({ tab }: { tab: string | null }) {
  const [s, setS] = React.useState<State>({ prompt: "sure", temperature: 1, k: 10, p: 1, draws: 100, from: 0, seed: 1 });
  const added = s.draws - s.from;
  const player = usePlayer(added <= 1 ? 1.2 : 10);
  /** New draws are played. Any other change recomputes every draw at once. */
  const set = (patch: Partial<State>) => {
    const next = { ...s, ...patch };
    const plays = next.draws > 0 && (next.seed !== s.seed || next.draws > s.draws);
    setS({ ...next, from: next.seed !== s.seed ? 0 : plays ? s.draws : Math.min(s.from, next.draws) });
    if (plays) player.show(0, 1);
    else player.finish();
  };
  // Slow at first, so single draws can be followed, then faster.
  const drawn = player.t >= 1 ? s.draws : s.from + added * (added > 1 ? player.t ** 2 : player.t);
  const shown = Math.floor(drawn);
  const { prompt, tokens, logits } = PROMPTS[s.prompt];

  const before = softmax(logits, s.temperature);
  const probs = topP(topK(before, s.k), s.p);
  const kept = probs.filter((x) => x > 0).length;
  const entropy = entropyBits(probs);

  // The same random numbers are reused when a setting changes, so the only thing that moves is the distribution.
  const all = React.useMemo(() => {
    const random = seededRandom(s.seed);
    return Array.from({ length: s.draws }, () => random());
  }, [s.seed, s.draws]);
  const us = all.slice(0, shown);
  const falling = shown < s.draws ? { u: all[shown]!, f: drawn - shown } : null;
  const picks = us.map((u) => sampleIndex(probs, u));
  const counts = tokens.map((_, i) => picks.filter((x) => x === i).length);
  const lastU = us.length ? us[us.length - 1]! : null;
  const lastPick = picks.length ? picks[picks.length - 1]! : null;

  const steps: LessonStep[] = [
    {
      title: "The model gives scores, not a word",
      body: (
        <>
          <p>
            At each step a model outputs one score, a <b>logit</b>, for every token it knows. A softmax turns the scores into probabilities. Choosing one token from them is called <b>sampling</b>.
          </p>
          <p>A real vocabulary has tens of thousands of tokens. This page shows ten so you can see each one.</p>
        </>
      ),
      tries: (Object.keys(PROMPTS) as PromptId[]).map((id) => ({ label: `“${PROMPTS[id].prompt}”`, run: () => set({ prompt: id, temperature: 1, k: 10, p: 1 }), on: s.prompt === id })),
      watch: "How the shape differs: one clear winner for a fact, a near-tie for an open question.",
    },
    {
      title: "Temperature reshapes the odds",
      body: (
        <>
          <p>
            Before the softmax, every logit is divided by the <b>temperature</b>.
          </p>
          <p className="sum">p = softmax(logits ÷ T)</p>
          <p>Below 1, gaps between scores grow and the favourite takes more. Above 1, they shrink and unlikely tokens get a real chance. It never changes the order.</p>
        </>
      ),
      tries: [0.3, 1, 1.8].map((temperature) => ({ label: `T = ${temperature}`, run: () => set({ prompt: "sure", temperature, k: 10, p: 1 }), on: s.temperature === temperature })),
      watch: "The “equally likely choices” figure: about 1 at T = 0.3, and several at T = 1.8.",
    },
    {
      title: "Top-k keeps a fixed number",
      body: (
        <>
          <p>
            Even a tiny probability gets picked sometimes, and one bad token can derail a whole answer. <b>Top-k</b> removes all but the k most likely tokens and rescales the rest to sum to 1.
          </p>
          <p>Its weakness: k is the same whether the model is sure or unsure.</p>
        </>
      ),
      tries: [3, 10].map((k) => ({ label: `Top-k ${k}`, run: () => set({ k, p: 1, temperature: 1 }), on: s.k === k })),
      watch: "The faint bars are before the cut, the solid bars after. Removed tokens say “removed”.",
    },
    {
      title: "Top-p adapts to confidence",
      body: (
        <>
          <p>
            <b>Top-p</b> keeps the smallest set of tokens whose probability adds up to p. When the model is sure, that is one or two tokens. When it is unsure, it is many.
          </p>
          <p>That is why top-p is the more common default.</p>
        </>
      ),
      tries: [
        { label: "p = 0.9, confident prompt", run: () => set({ prompt: "sure", p: 0.9, k: 10, temperature: 1 }), on: s.prompt === "sure" && s.p === 0.9 },
        { label: "p = 0.9, open prompt", run: () => set({ prompt: "open", p: 0.9, k: 10, temperature: 1 }), on: s.prompt === "open" && s.p === 0.9 },
      ],
      watch: "The count of tokens that can be picked: 4 for the confident prompt, 8 for the open one, at the same p.",
    },
    {
      title: "One random number picks the token",
      body: (
        <>
          <p>
            Lay the surviving tokens end to end on a line from 0 to 1, each as wide as its probability. Draw one random number <b>u</b>. The token it lands on is the answer.
          </p>
          <p>This is the only random step in generation. With the same seed, the same u values come out, so the same settings give the same text.</p>
        </>
      ),
      tries: [
        { label: "Draw 1", run: () => set({ draws: s.draws + 1 }) },
        { label: "Draw 100", run: () => set({ draws: s.draws + 100 }) },
        { label: "T = 0.3", run: () => set({ temperature: 0.3 }), on: s.temperature === 0.3 },
        { label: "T = 1.8", run: () => set({ temperature: 1.8 }), on: s.temperature === 1.8 },
      ],
      watch: "After drawing, change the temperature. The marks on the line stay put; the tokens under them change.",
    },
  ];

  return (
    <VisualizerPage
      route="sampling"
      tab={tab}
      name="Sampling"
      title="A model scores every token. Sampling picks one."
      lede="Temperature reshapes the probabilities, top-k and top-p cut off the unlikely tail, and a single random number makes the choice. Change each setting and draw tokens to see what it does to the output."
      code={{
        title: "The whole sampler in about 60 lines",
        body: (
          <>
            <code>softmax</code>, <code>top_k</code>, <code>top_p</code> and <code>sample</code>, applied in that order by <code>next_token_probs</code>. This is the reference answer to the exercise in
            the Practice tab, so try that first if you want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.sampling}
      questions={STAGE.questions}
      compute={COMPUTE}
    >
      {(learning) => (
        <>
          <div className="lab" data-learning={learning ? "" : undefined}>
            <aside className="panel controls" aria-label="Sampling settings">
              <Segmented label="Prompt" value={s.prompt} options={(Object.keys(PROMPTS) as PromptId[]).map((id) => ({ value: id, label: PROMPTS[id].label }))} onChange={(id) => set({ prompt: id })} />
              <p className="ctl-hint">“{prompt} …” The ten scores are written by hand, not taken from a model.</p>
              <Slider label="Temperature" value={s.temperature} min={0.1} max={2} step={0.05} display={s.temperature.toFixed(2)} onChange={(temperature) => set({ temperature })} />
              <Slider label="Top-k" value={s.k} min={1} max={10} hint="Keep this many of the most likely tokens." onChange={(k) => set({ k })} />
              <Slider label="Top-p" value={s.p} min={0.05} max={1} step={0.05} display={s.p.toFixed(2)} hint="Keep the smallest set that adds up to this." onChange={(p) => set({ p })} />
              <div className="ctl">
                <div className="ctl-head">
                  <span>Draw tokens</span>
                  <output>seed {s.seed}</output>
                </div>
                <div className="tries">
                  <button type="button" className="try" onClick={() => set({ draws: s.draws + 1 })}>
                    Draw 1
                  </button>
                  <button type="button" className="try" onClick={() => set({ draws: s.draws + 100 })}>
                    Draw 100
                  </button>
                  <button type="button" className="try" onClick={() => set({ draws: 0 })} disabled={s.draws === 0}>
                    Clear
                  </button>
                  <button type="button" className="try" onClick={() => set({ seed: s.seed + 1 })}>
                    New seed
                  </button>
                </div>
              </div>
            </aside>

            <section className="viz-main" aria-label="Next-token probabilities">
              <PlayerBar player={player} label="Draw tokens" disabled={s.draws === 0}>
                {s.draws === 0 ? (
                  "Press “Draw 1” or “Draw 100” to pick tokens."
                ) : (
                  <>
                    <b>{shown.toLocaleString("en-US")}</b> of {s.draws.toLocaleString("en-US")} tokens drawn. The more you draw, the closer the marks get to the bars.
                  </>
                )}
              </PlayerBar>
              <div className="viz-figure">
                <h2 className="viz-figure-title">
                  Next token after “{prompt}” <span className="tag">calculated</span>
                </h2>
                <ul className="viz-legend">
                  <li data-key="after">after top-k and top-p</li>
                  <li data-key="before">before the cut</li>
                  {s.draws ? <li data-key="seen">share of the draws so far</li> : null}
                </ul>
                <ol className="prob-bars">
                  {tokens.map((token, i) => (
                    <li key={token} data-removed={probs[i] === 0 ? "" : undefined} data-picked={lastPick === i ? "" : undefined} title={`“${token}”: logit ${logits[i]}, ${pct(before[i]!, 2)} before the cut, ${probs[i] === 0 ? "removed" : pct(probs[i]!, 2) + " after"}`}>
                      <span className="prob-name">{token}</span>
                      <span className="prob-logit">{logits[i]!.toFixed(1)}</span>
                      <span className="prob-track">
                        <span className="prob-before" style={{ width: pct(before[i]!, 2) }} />
                        <span className="prob-after" style={{ width: pct(probs[i]!, 2) }} />
                        {s.draws ? <span className="prob-seen" style={{ left: pct(counts[i]! / Math.max(1, shown), 2) }} /> : null}
                      </span>
                      <span className="prob-value">{probs[i] === 0 ? "removed" : pct(probs[i]!)}</span>
                      {s.draws ? <span className="prob-count">{counts[i]}×</span> : null}
                    </li>
                  ))}
                </ol>
                <p className="viz-axis-text">Columns: token, logit, probability{s.draws ? ", times drawn" : ""}. Bars run from 0 to 100%.</p>
              </div>

              <DrawLine tokens={tokens} probs={probs} us={us} lastU={lastU} lastPick={lastPick} falling={falling} />

              <dl className="viz-stats">
                <div>
                  <dt>Can be picked</dt>
                  <dd>
                    {kept} of {tokens.length}
                  </dd>
                </div>
                <div>
                  <dt>Most likely</dt>
                  <dd>
                    “{tokens[probs.indexOf(Math.max(...probs))]}” {pct(Math.max(...probs))}
                  </dd>
                </div>
                <div>
                  <dt>Entropy</dt>
                  <dd>{entropy.toFixed(2)} bits</dd>
                </div>
                <div>
                  <dt>Like choosing among</dt>
                  <dd>{(2 ** entropy).toFixed(1)} equally likely</dd>
                </div>
              </dl>
            </section>

            {learning ? <Lesson label="Lesson: how sampling works" steps={steps} onClose={() => go("sampling")} /> : null}
          </div>

          <div className="below">
            <section className="panel" aria-labelledby="sampling-order">
              <h2 id="sampling-order">The order of operations</h2>
              <dl className="viz-facts">
                <dt>1 · temperature</dt>
                <dd>
                  Divide every logit by T = {s.temperature.toFixed(2)}, then softmax. Top token before the cut: <b>{pct(before[0]!)}</b>.
                </dd>
                <dt>2 · top-k</dt>
                <dd>{s.k >= tokens.length ? "Off: k covers all ten." : `Keep the ${s.k} most likely, remove ${tokens.length - s.k}.`}</dd>
                <dt>3 · top-p</dt>
                <dd>{s.p >= 1 ? "Off: p = 1 keeps everything." : `Keep tokens until their probability reaches ${s.p.toFixed(2)}.`}</dd>
                <dt>4 · renormalize</dt>
                <dd>
                  Divide what is left by its sum, so the {kept} survivor{kept === 1 ? "" : "s"} add up to 100%.
                </dd>
                <dt>5 · draw</dt>
                <dd>One random number in [0, 1) picks the token.</dd>
              </dl>
            </section>
            <section className="panel" aria-labelledby="sampling-seq">
              <h2 id="sampling-seq">What was drawn</h2>
              {s.draws ? (
                <>
                  <p className="drawn">
                    {picks.slice(-40).map((i, n) => (
                      <span key={n} data-rare={probs[i]! < 0.05 ? "" : undefined}>
                        {tokens[i]}
                      </span>
                    ))}
                  </p>
                  <p className="note">
                    {s.draws > 40 ? "The last 40 draws. " : ""}Each is an independent pick for the same position, not a sentence. Outlined: tokens with under
                    5% probability. Change a setting and these are recomputed from the same random numbers.
                  </p>
                </>
              ) : (
                <p className="note">Nothing drawn yet. Press “Draw 1” to pick a token, or “Draw 100” to see how often each one comes up.</p>
              )}
            </section>
          </div>
        </>
      )}
    </VisualizerPage>
  );
}

/* ── The draw: probabilities laid end to end from 0 to 1 ──────────────── */

function DrawLine({ tokens, probs, us, lastU, lastPick, falling }: { tokens: readonly string[]; probs: readonly number[]; us: readonly number[]; lastU: number | null; lastPick: number | null; falling: { u: number; f: number } | null }) {
  const tip = useTooltip();
  const W = 720;
  const X = 10;
  const span = W - 2 * X;
  let start = 0;
  const segments = probs.flatMap((p, i) => {
    if (p <= 0) return [];
    const from = start;
    start += p;
    return [{ i, from, to: start, p }];
  });
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">The draw: one random number from 0 to 1</h2>
      <svg viewBox={`0 0 ${W} 96`} role="group" aria-label={`The tokens that can be picked, laid end to end by probability.${lastU === null ? "" : ` The last random number was ${lastU.toFixed(3)}, which picked ${tokens[lastPick!]}.`}`}>
        {segments.map((seg, n) => {
          const x = X + seg.from * span;
          const w = Math.max(0.5, (seg.to - seg.from) * span - 2);
          return (
            <g key={seg.i} onPointerMove={tip.show(`“${tokens[seg.i]}” · ${pct(seg.p)} · u from ${seg.from.toFixed(3)} to ${seg.to.toFixed(3)}`)} onPointerLeave={tip.hide}>
              <rect className="draw-seg" data-alt={n % 2 ? "" : undefined} data-picked={seg.i === lastPick ? "" : undefined} x={x} y={34} width={w} height={30} />
              {w > 46 ? (
                <text className="draw-seg-text" data-picked={seg.i === lastPick ? "" : undefined} x={x + w / 2} y={53} textAnchor="middle">
                  {tokens[seg.i]}
                </text>
              ) : null}
            </g>
          );
        })}
        {us.slice(-200, -1).map((u, n) => (
          <path key={n} className="draw-tick" d={`M${X + u * span} 66 v7`} />
        ))}
        {lastU !== null ? (
          <g>
            <path className="draw-mark" d={`M${X + lastU * span} 24 V74`} />
            <text className="draw-mark-text" x={Math.min(Math.max(X + lastU * span, 90), W - 90)} y={16} textAnchor="middle">
              u = {lastU.toFixed(3)} → “{tokens[lastPick!]}”
            </text>
          </g>
        ) : null}
        {falling ? <circle className="draw-ball" cx={X + falling.u * span} cy={-4 + 38 * falling.f ** 2} r={5} /> : null}
        {[0, 0.25, 0.5, 0.75, 1].map((t) => (
          <text key={t} className="viz-axis-note" x={X + t * span} y={90} textAnchor={t === 0 ? "start" : t === 1 ? "end" : "middle"}>
            {t}
          </text>
        ))}
      </svg>
      {tip.node}
    </div>
  );
}
