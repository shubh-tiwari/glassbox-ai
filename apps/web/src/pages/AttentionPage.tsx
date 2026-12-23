import * as React from "react";
import { attend, handBuiltHead, type HeadKind } from "@glassbox/inference-core";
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

const SENTENCES = {
  cat: { label: "the cat sat…", words: ["the", "cat", "sat", "on", "the", "mat"], ids: [0, 1, 2, 3, 0, 4] },
  be: { label: "to be or not…", words: ["to", "be", "or", "not", "to", "be"], ids: [0, 1, 2, 3, 0, 1] },
} as const;
type SentenceId = keyof typeof SENTENCES;

const HEADS: Record<HeadKind, { label: string; says: string }> = {
  previous: { label: "Previous", says: "Each token asks: “what came just before me?”" },
  first: { label: "First", says: "Each token asks: “how did this start?”" },
  same: { label: "Same word", says: "Each token asks: “where else does my own word appear?”" },
  uniform: { label: "Average", says: "Each token asks nothing. Every score is 0, so it averages whatever it can see." },
};

const DIM = 8;
const STAGE = TEXT_TRACK.stages.find((stage) => stage.id === "attention")!;
const COMPUTE = (STAGE.compute ?? []).map((q) => resolveCompute(q, defaultTextCtx()));
const pct = (x: number, digits = 0) => `${(x * 100).toFixed(digits)}%`;

interface State {
  sentence: SentenceId;
  head: HeadKind;
  strength: number;
  causal: boolean;
  /** The token whose row is being read. */
  at: number;
}

export function AttentionPage({ tab }: { tab: string | null }) {
  const [s, setS] = React.useState<State>({ sentence: "cat", head: "previous", strength: 6, causal: true, at: 5 });
  const { words, ids } = SENTENCES[s.sentence];
  const T = words.length;
  const player = usePlayer(T * 1.5);
  const set = (patch: Partial<State>) => {
    setS((prev) => ({ ...prev, ...patch }));
    player.finish();
  };
  // While it plays, every token takes its turn to read; afterwards the chosen one is shown.
  const touring = player.t < 1;
  const at = touring ? Math.floor(player.t * T) : s.at;

  const result = React.useMemo(() => {
    const { q, k } = handBuiltHead(s.head, ids, s.strength, DIM);
    const identity = ids.map((_, i) => ids.map((_, j) => (i === j ? 1 : 0)));
    return { ...attend(q, k, identity, s.causal), q, k };
  }, [s.head, s.strength, s.causal, ids]);
  const row = result.weights[at]!;
  const mix = row
    .map((w, j) => ({ w, j }))
    .filter((x) => x.w >= 0.005)
    .sort((a, b) => b.w - a.w);

  const steps: LessonStep[] = [
    {
      title: "A token reads the tokens before it",
      body: (
        <>
          <p>
            On its own, a token knows only itself. <b>Attention</b> lets it pull in information from other tokens. Each token gets a <b>query</b> (what am I looking for?) and a <b>key</b> (what do I
            contain?).
          </p>
          <p>
            The arcs show where the selected token is reading from. A thicker arc means more weight. Click any word to read its row instead.
          </p>
        </>
      ),
      tries: [
        { label: "Read “mat”", run: () => set({ sentence: "cat", head: "previous", strength: 6, causal: true, at: 5 }), on: s.sentence === "cat" && s.at === 5 },
        { label: "Read “sat”", run: () => set({ sentence: "cat", at: 2 }), on: s.sentence === "cat" && s.at === 2 },
      ],
      watch: "The arcs move to the new word, and its row in the grid is outlined.",
    },
    {
      title: "Scores become weights that sum to 1",
      body: (
        <>
          <p>
            The <b>score</b> between two tokens is the dot product of one's query and the other's key, divided by √D. A <b>softmax</b> turns each row of scores into weights that add up to 1.
          </p>
          <p className="sum">weights = softmax(q · kᵀ ÷ √D)</p>
          <p>Bigger scores win more of the weight. The sharpness slider multiplies the query, so it makes the same pattern more or less decisive.</p>
        </>
      ),
      tries: [1, 6, 12].map((strength) => ({ label: `Sharpness ${strength}`, run: () => set({ head: "previous", strength }), on: s.head === "previous" && s.strength === strength })),
      watch: "The table on the right: the scores change, and the weight on the previous token goes from a slight edge to nearly everything.",
    },
    {
      title: "The mask hides the future",
      body: (
        <>
          <p>
            A text model predicts the next token, so a token must not see what comes after it. The <b>causal mask</b> sets those scores to −∞ before the softmax, which gives them a weight of exactly 0.
          </p>
          <p>That is the hatched triangle in the grid. It is also why earlier tokens' keys and values never change, which is what makes the KV cache possible.</p>
        </>
      ),
      tries: [
        { label: "Mask on", run: () => set({ head: "uniform", causal: true, at: 2 }), on: s.causal },
        { label: "Mask off", run: () => set({ head: "uniform", causal: false, at: 2 }), on: !s.causal },
      ],
      watch: "With the mask off, “sat” spreads its weight over all six tokens, including three it should not have seen yet.",
    },
    {
      title: "Different heads look for different things",
      body: (
        <>
          <p>
            A layer runs many heads side by side, each with its own queries and keys. These four are written by hand so you can see exactly why each one behaves as it does. A trained model learns its
            own, and many are harder to name.
          </p>
          <p>The “same word” head is the start of how a model copies: it finds the earlier place where the current word appeared.</p>
        </>
      ),
      tries: [
        { label: "First token", run: () => set({ head: "first", causal: true, strength: 6 }), on: s.head === "first" },
        { label: "Same word", run: () => set({ sentence: "be", head: "same", causal: true, strength: 8, at: 5 }), on: s.head === "same" },
        { label: "Average", run: () => set({ head: "uniform", causal: true }), on: s.head === "uniform" },
      ],
      watch: "With “same word” on “to be or not to be”, the last “be” splits its weight between itself and the first “be”.",
    },
    {
      title: "The output is a blend",
      body: (
        <>
          <p>
            Each token also has a <b>value</b> vector: what it hands over when read. The output for a token is the weighted sum of the values it attended to.
          </p>
          <p className="sum">output = weights · v</p>
          <p>
            Here each value is simply the token itself, so the line under the grid reads as a recipe. In a real model the result is added to the token's own vector and passed to the next layer.
          </p>
        </>
      ),
      tries: [{ label: "Back to the start", run: () => set({ sentence: "cat", head: "previous", strength: 6, causal: true, at: 5 }) }],
    },
  ];

  return (
    <VisualizerPage
      route="attention"
      tab={tab}
      name="Attention"
      title="Attention is how a token reads the tokens before it."
      lede="Every token scores every earlier token, turns the scores into weights that sum to 1, and takes a weighted mix of what those tokens offer. Pick a head, change how sharp it is, and switch the mask off to see what it was hiding."
      code={{
        title: "Attention in about 40 lines of NumPy",
        body: (
          <>
            <code>attention</code> is the whole operation: scores, mask, softmax, mix. <code>previous_token_head</code> writes the queries and keys for the “Previous” head on this page by hand. This is
            the reference answer to the exercise in the Practice tab, so try that first if you want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.attention}
      questions={STAGE.questions}
      compute={COMPUTE}
    >
      {(learning) => (
        <>
          <div className="lab" data-learning={learning ? "" : undefined}>
            <aside className="panel controls" aria-label="Attention settings">
              <Segmented label="Sentence" value={s.sentence} options={(Object.keys(SENTENCES) as SentenceId[]).map((id) => ({ value: id, label: SENTENCES[id].label }))} onChange={(sentence) => set({ sentence })} />
              <Segmented label="Head" value={s.head} options={(Object.keys(HEADS) as HeadKind[]).map((id) => ({ value: id, label: HEADS[id].label }))} onChange={(head) => set({ head })} />
              <p className="ctl-hint">{HEADS[s.head].says}</p>
              <Slider label="Sharpness" value={s.strength} min={0} max={12} step={0.5} display={s.strength.toFixed(1)} hint="Multiplies every query. 0 means no preference at all." onChange={(strength) => set({ strength })} />
              <Segmented label="Causal mask" value={s.causal ? "on" : "off"} options={[{ value: "on", label: "On" }, { value: "off", label: "Off" }]} onChange={(v) => set({ causal: v === "on" })} />
              <p className="ctl-hint">These four heads are written by hand, not taken from a trained model. D = {DIM}.</p>
            </aside>

            <section className="viz-main" aria-label="Attention pattern">
              <PlayerBar player={player} label="Read the sentence">
                Token <b>{at + 1}</b> of {T}, “{words[at]}”, reads. {touring ? "Each one gets its own row in the grid." : "Click any token to see what it reads."}
              </PlayerBar>
              <AttentionFigure words={words} weights={result.weights} scores={result.scores} at={at} touring={touring} causal={s.causal} onPick={(at) => set({ at })} />
              <p className="viz-caption" data-tall="" aria-live={player.playing ? "off" : "polite"}>
                Output for “{words[at]}” (token {at + 1}) = {mix.map((x, n) => `${n ? " + " : ""}${pct(x.w)} “${words[x.j]}”${words.filter((w) => w === words[x.j]).length > 1 ? ` (token ${x.j + 1})` : ""}`).join("")}
              </p>
            </section>

            {learning ? <Lesson label="Lesson: how attention works" steps={steps} onClose={() => go("attention")} /> : null}
          </div>

          <div className="below">
            <section className="panel" aria-labelledby="row-title">
              <h2 id="row-title">
                How the row for “{words[at]}” is computed <span className="tag">calculated</span>
              </h2>
              <table className="viz-table">
                <thead>
                  <tr>
                    <th scope="col">Looks at</th>
                    <th scope="col">q · k</th>
                    <th scope="col">÷ √{DIM}</th>
                    <th scope="col">Weight</th>
                  </tr>
                </thead>
                <tbody>
                  {words.map((word, j) => {
                    const hidden = s.causal && j > at;
                    const dot = result.q[at]!.reduce((sum, x, d) => sum + x * result.k[j]![d]!, 0);
                    return (
                      <tr key={j} data-hidden={hidden ? "" : undefined}>
                        <th scope="row">
                          {j + 1} · {word}
                        </th>
                        <td>{dot.toFixed(1)}</td>
                        <td>{hidden ? "−∞ (masked)" : (dot / Math.sqrt(DIM)).toFixed(2)}</td>
                        <td>
                          <span className="viz-meter">
                            <span style={{ width: pct(row[j]!, 1) }} />
                          </span>
                          {pct(row[j]!, 1)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </section>
            <section className="panel" aria-labelledby="attn-formula">
              <h2 id="attn-formula">weights = softmax(q · kᵀ ÷ √D + mask)</h2>
              <dl className="viz-facts">
                <dt>q · k</dt>
                <dd>How well this token's query matches that token's key. Here it is {s.strength.toFixed(1)} where the head wants to look and 0 elsewhere.</dd>
                <dt>÷ √D</dt>
                <dd>Keeps scores from growing with the vector width, so the softmax does not saturate. D = {DIM}, so every score is divided by {Math.sqrt(DIM).toFixed(2)}.</dd>
                <dt>mask</dt>
                <dd>{s.causal ? `On: the ${(T * (T - 1)) / 2} pairs where a token would look ahead are set to −∞.` : "Off: every token can see the whole sentence. A text generator never runs this way."}</dd>
                <dt>softmax</dt>
                <dd>Turns each row of scores into weights that are positive and sum to 1.</dd>
              </dl>
            </section>
          </div>
        </>
      )}
    </VisualizerPage>
  );
}

/* ── The figure: arcs for one token, and the full weight grid ─────────── */

const COL = 92;
const X0 = 158;
const ROW = 44;
const TOKENS_Y = 88;
const GRID_Y = 160;

function AttentionFigure({ words, weights, scores, at, touring, causal, onPick }: { words: readonly string[]; weights: number[][]; scores: number[][]; at: number; touring: boolean; causal: boolean; onPick: (i: number) => void }) {
  const T = words.length;
  const tip = useTooltip();
  const cx = (j: number) => X0 + j * COL;
  const width = X0 + (T - 1) * COL + 56;
  const height = GRID_Y + T * ROW + 30;
  const row = weights[at]!;
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <svg viewBox={`0 0 ${width} ${height}`} role="group" aria-label={`Attention weights for ${T} tokens. The row for “${words[at]}” is selected.`}>
        <defs>
          <pattern id="attn-hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <path className="viz-hatch" d="M0 0 V6" />
          </pattern>
        </defs>
        <text className="viz-axis-label" x={14} y={22}>
          “{words[at]}” READS FROM
        </text>
        {/* arcs from the selected token to each token it reads */}
        <g key={`${at} ${words.join(" ")} ${row.map((w) => w.toFixed(1)).join(" ")}`}>
        {row.map((w, j) => {
          if (w < 0.005) return null;
          const style = { strokeWidth: 1 + w * 7, opacity: 0.3 + 0.7 * w };
          if (j === at) return <circle key={j} className="viz-arc" cx={cx(j)} cy={TOKENS_Y - 13} r={11} style={style} />;
          const lift = 26 + Math.abs(at - j) * 11;
          const curve = (from: number, to: number) => `M${cx(from)} ${TOKENS_Y - 2} Q ${(cx(at) + cx(j)) / 2} ${TOKENS_Y - 2 - lift} ${cx(to)} ${TOKENS_Y - 2}`;
          return (
            <React.Fragment key={j}>
              <path className="viz-arc" data-grow="" pathLength={1} d={curve(at, j)} style={style} />
              {/* what is read flows back to the reader */}
              <circle className="viz-flow" r={2.5 + 4 * w} style={{ offsetPath: `path("${curve(j, at)}")` }} />
            </React.Fragment>
          );
        })}
        </g>
        {/* the sentence; these boxes are also the grid's column headings */}
        {words.map((word, j) => (
          <g key={j} className="viz-token" data-on={j === at ? "" : undefined} data-dim={row[j]! < 0.005 && j !== at ? "" : undefined} role="button" tabIndex={0} aria-label={`Read the row for ${word}, token ${j + 1}`} onClick={() => onPick(j)} onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && (e.preventDefault(), onPick(j))}>
            <rect x={cx(j) - 41} y={TOKENS_Y} width={82} height={42} rx={2} />
            <text x={cx(j)} y={TOKENS_Y + 18} textAnchor="middle">
              {word}
            </text>
            <text className="viz-token-weight" x={cx(j)} y={TOKENS_Y + 34} textAnchor="middle">
              {row[j]! < 0.005 ? (causal && j > at ? "hidden" : "0%") : `${(row[j]! * 100).toFixed(0)}%`}
            </text>
          </g>
        ))}
        <text className="viz-axis-label" x={14} y={GRID_Y - 10}>
          EVERY TOKEN'S ROW
        </text>
        {words.map((word, i) => (
          <g key={i} className="viz-row" data-ahead={touring && i > at ? "" : undefined}>
            <text className="viz-row-label" data-on={i === at ? "" : undefined} x={X0 - 56} y={GRID_Y + i * ROW + 25} textAnchor="end">
              {word}
            </text>
            {words.map((key, j) => {
              const w = weights[i]![j]!;
              const hidden = causal && j > i;
              const label = hidden ? `“${word}” cannot see “${key}”: it comes later` : `“${word}” takes ${(w * 100).toFixed(1)}% from “${key}” · score ${scores[i]![j]!.toFixed(2)}`;
              return (
                <g key={j} onPointerMove={tip.show(label)} onPointerLeave={tip.hide} onClick={() => onPick(i)}>
                  <rect className="viz-cell" x={cx(j) - 43} y={GRID_Y + i * ROW} width={86} height={ROW - 4} rx={2} style={hidden ? { fill: "url(#attn-hatch)" } : { fill: `color-mix(in srgb, var(--anatomy-strong) ${(w * 92).toFixed(1)}%, transparent)` }} />
                  {hidden ? null : (
                    <text className="viz-cell-text" data-inverse={w > 0.5 ? "" : undefined} x={cx(j)} y={GRID_Y + i * ROW + 25} textAnchor="middle">
                      {w < 0.005 ? "0" : w.toFixed(2)}
                    </text>
                  )}
                </g>
              );
            })}
          </g>
        ))}
        <rect className="viz-row-ring" x={cx(0) - 46} y={GRID_Y + at * ROW - 3} width={(T - 1) * COL + 92} height={ROW + 2} rx={3} />
        <text className="viz-axis-note" x={X0 - 43} y={height - 8}>
          Rows: the token reading. Columns: the token being read.{causal ? " Hatched: hidden by the mask." : ""}
        </text>
      </svg>
      {tip.node}
    </div>
  );
}
