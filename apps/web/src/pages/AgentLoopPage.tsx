import * as React from "react";
import { simulateAgent, type AgentRunInput, type AgentTurn } from "@glassbox/inference-core";
import { Segmented, Slider } from "../components/controls";
import { Lesson, type LessonStep } from "../components/Lesson";
import { useTooltip } from "../components/Tooltip";
import { PlayerBar, usePlayer } from "../components/motion";
import { VisualizerPage } from "../components/VisualizerPage";
import { EXERCISES } from "../practice-files";
import { PRICES, agentStage } from "../study/agents";
import { go } from "../study/route";
import "./viz.css";

const STAGE = agentStage("agent-loop");
const WINDOWS = [32_000, 64_000, 128_000, 200_000] as const;
const SUMMARY = 2000;
const n = (x: number) => Math.round(x).toLocaleString("en-US");
const k = (x: number) => (x >= 1e6 ? `${(x / 1e6).toFixed(2)}M` : x >= 1000 ? `${(x / 1000).toFixed(x < 10_000 ? 1 : 0)}k` : `${Math.round(x)}`);

interface State {
  fixed: number;
  output: number;
  result: number;
  turns: number;
  window: number;
  caching: boolean;
  compact: boolean;
}
const START: State = { fixed: 6000, output: 500, result: 3000, turns: 25, window: 128_000, caching: false, compact: false };

const inputOf = (s: State): AgentRunInput => ({
  fixedTokens: s.fixed,
  outputPerTurn: s.output,
  resultPerTurn: s.result,
  turns: s.turns,
  window: s.window,
  caching: s.caching,
  compactAt: s.compact ? 0.8 : null,
  summaryTokens: SUMMARY,
  prices: PRICES,
});

export function AgentLoopPage({ tab }: { tab: string | null }) {
  const [s, setS] = React.useState<State>(START);
  const run = simulateAgent(inputOf(s));
  const other = simulateAgent(inputOf({ ...s, caching: !s.caching }));
  const last = run.turns.at(-1);
  const count = run.turns.length;
  const player = usePlayer(3 + 0.45 * count);
  // One unit of the clock is one turn: the whole part is the turn, the rest is how far it has got.
  const clock = player.t * Math.max(0, count - 1) + 1 + 1e-6;
  const at = Math.floor(clock);
  const within = at < count ? Math.max(0, clock - at - 1e-5) : 0;
  /** A changed setting shows its result at once; an example is played. */
  const set = (patch: Partial<State>) => {
    setS((prev) => ({ ...prev, ...patch }));
    player.finish();
  };
  const example = (patch: Partial<State>) => {
    setS({ ...START, ...patch });
    player.show(0, 1);
  };
  const turn = run.turns[at - 1];

  const pick = (turn: number) => player.seek((turn - 1) / Math.max(1, count - 1));

  const steps: LessonStep[] = [
    {
      title: "An agent is a loop",
      body: (
        <>
          <p>
            A model only writes text. An <b>agent</b> is a program around it: send the messages so far, and if the model asks for a tool, run it, append the result and go round again.
          </p>
          <p>The model remembers nothing between calls. On every turn it is sent the whole conversation. That is its context.</p>
        </>
      ),
      tries: [
        { label: "Turn 1", run: () => (setS(START), pick(1)), on: at === 1 },
        { label: "Turn 2", run: () => pick(2), on: at === 2 },
        { label: "Turn 3", run: () => pick(3), on: at === 3 },
        { label: "Play the run", run: () => example({}) },
      ],
      watch: "The strip “What the model is sent”: each turn adds what the model wrote and what the tool returned.",
    },
    {
      title: "You pay for the past again every turn",
      body: (
        <>
          <p>Because the whole context is resent, the total input is far larger than the context ever gets.</p>
          <p className="sum">total = N·F + d·N(N − 1)/2</p>
          <p>F is the fixed prompt, d is what each turn adds, and N is the number of turns. Doubling the turns makes the second part about four times larger.</p>
        </>
      ),
      tries: [10, 20, 40].map((turns) => ({ label: `${turns} turns`, run: () => example({ window: 200_000, turns }), on: s.turns === turns })),
      watch: "“Total input sent” against “Largest context”.",
    },
    {
      title: "Caching makes the past cheap",
      body: (
        <>
          <p>
            With <b>prompt caching</b>, tokens that were already sent last turn are read from a cache at about a tenth of the price. Only the new part is charged in full, plus a small fee to store it.
          </p>
          <p>It works only if the start of the prompt is exactly the same as before. Change one early token and everything after it is new again.</p>
        </>
      ),
      tries: [
        { label: "Caching off", run: () => example({}), on: !s.caching },
        { label: "Caching on", run: () => example({ caching: true }), on: s.caching },
      ],
      watch: "The bars turn mostly blue, and the cost of the run falls by 77%. The number of tokens does not change.",
    },
    {
      title: "The window runs out",
      body: (
        <>
          <p>
            A model can read only so much at once: its <b>context window</b>. Long runs and large tool results reach it, and then the next call simply fails.
          </p>
          <p>The first fix is usually smaller tool results. Return the ten lines that matter, not the whole file.</p>
        </>
      ),
      tries: [
        { label: "64k window", run: () => example({ window: 64_000, caching: true }), on: s.window === 64_000 && s.result === 3000 },
        { label: "Same, 1,000-token results", run: () => example({ window: 64_000, caching: true, result: 1000 }), on: s.window === 64_000 && s.result === 1000 },
      ],
      watch: "The run stops at turn 18 in the first case, and finishes all 25 turns in the second.",
    },
    {
      title: "Compaction trades detail for room",
      body: (
        <>
          <p>
            <b>Compaction</b> replaces the history with a short summary when the context passes a limit, here 80% of the window. The run can continue.
          </p>
          <p>It has two costs. Anything the summary leaves out is gone, and the summary is new text, so the cached history can no longer be used.</p>
        </>
      ),
      tries: [
        { label: "Without", run: () => example({ window: 64_000, caching: true }), on: !s.compact },
        { label: "With compaction", run: () => example({ window: 64_000, caching: true, compact: true }), on: s.compact },
      ],
      watch: "Turn 14: the bar drops to 8,000 tokens and the run finishes.",
    },
  ];

  return (
    <VisualizerPage
      route="agent-loop"
      tab={tab}
      name="Agent loop and context"
      title="An agent resends its whole history on every turn."
      lede="The model decides, the harness runs the tool, the result goes into the context, and the loop repeats. Step through a run to see the context grow, what each turn costs, and what caching and compaction change."
      code={{
        title: "The loop, and its bill",
        body: (
          <>
            <code>run_agent</code> is a complete agent loop with tool errors and a turn limit. <code>simulate</code> is the token accounting this page draws. This is the reference answer to the exercise in
            the Practice tab, so try that first if you want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.agentLoop}
      questions={STAGE.questions}
      compute={STAGE.compute}
    >
      {(learning) => (
        <>
          <div className="lab" data-learning={learning ? "" : undefined}>
            <aside className="panel controls" aria-label="Agent run settings">
              <Slider label="Turns" value={s.turns} min={2} max={60} onChange={(turns) => set({ turns })} />
              <Slider label="Fixed prompt" value={s.fixed} min={1000} max={30_000} step={1000} display={`${n(s.fixed)} tok`} hint="System prompt, tool definitions and the task." onChange={(fixed) => set({ fixed })} />
              <Slider label="Model output per turn" value={s.output} min={100} max={3000} step={100} display={`${n(s.output)} tok`} onChange={(output) => set({ output })} />
              <Slider label="Tool result per turn" value={s.result} min={0} max={10_000} step={250} display={`${n(s.result)} tok`} onChange={(result) => set({ result })} />
              <Segmented label="Context window" value={s.window} options={WINDOWS.map((w) => ({ value: w as number, label: `${w / 1000}k` }))} onChange={(window) => set({ window })} />
              <Segmented label="Prompt caching" value={s.caching ? "on" : "off"} options={[{ value: "off", label: "Off" }, { value: "on", label: "On" }]} onChange={(v) => set({ caching: v === "on" })} />
              <Segmented label="Compaction" value={s.compact ? "on" : "off"} options={[{ value: "off", label: "Off" }, { value: "on", label: "At 80%" }]} onChange={(v) => set({ compact: v === "on" })} />
              <p className="ctl-hint">Every turn is the same size here. Real turns vary.</p>
            </aside>

            <section className="viz-main" aria-label="Agent run">
              {turn && last ? (
                <>
                  <PlayerBar player={player} label="Run the agent">
                    Turn <b>{at}</b> of {count} · <b>{k(turn.cumulativeInput)}</b> tokens sent in total
                    {within > 0 ? (within < 0.5 ? " · the model is writing" : " · the tool is running") : ""}
                  </PlayerBar>
                  <ContextStrip s={s} turns={run.turns} turn={turn} within={within} />
                  <div className="stepper">
                    <button type="button" className="try" onClick={() => pick(at - 1)} disabled={at <= 1}>
                      ← Turn
                    </button>
                    <button type="button" className="try" onClick={() => pick(at + 1)} disabled={at >= run.turns.length}>
                      Turn →
                    </button>
                    <span>
                      Turn {at} of {run.turns.length}
                      {turn.compacted ? " · compacted before this turn" : ""}
                    </span>
                  </div>
                  <TurnBars s={s} turns={run.turns} failedAt={run.failedAt} at={at} onPick={pick} />
                  <dl className="viz-stats">
                    <div data-status={run.failedAt ? "bad" : undefined}>
                      <dt>Run</dt>
                      <dd>{run.failedAt ? `✕ Stops at turn ${run.failedAt}` : `✓ All ${s.turns} turns`}</dd>
                    </div>
                    <div>
                      <dt>Largest context</dt>
                      <dd>{n(Math.max(...run.turns.map((t) => t.input)))}</dd>
                    </div>
                    <div>
                      <dt>Total input sent</dt>
                      <dd>{n(last.cumulativeInput)}</dd>
                    </div>
                    <div>
                      <dt>Cost of the run</dt>
                      <dd>
                        {k(last.cumulativeCost)} units
                        <small>
                          {k(other.turns.at(-1)!.cumulativeCost)} with caching {s.caching ? "off" : "on"}
                        </small>
                      </dd>
                    </div>
                  </dl>
                </>
              ) : (
                <div className="viz-figure">
                  <p className="note">The fixed prompt does not fit in the window, so the first call fails.</p>
                </div>
              )}
            </section>

            {learning ? <Lesson label="Lesson: the agent loop" steps={steps} onClose={() => go("agent-loop")} /> : null}
          </div>

          {turn ? (
            <div className="below">
              <section className="panel" aria-labelledby="turn-cost">
                <h2 id="turn-cost">
                  What turn {at} costs <span className="tag">calculated</span>
                </h2>
                <table className="viz-table" data-plain="">
                  <thead>
                    <tr>
                      <th scope="col">Tokens</th>
                      <th scope="col">Count</th>
                      <th scope="col">Price each</th>
                      <th scope="col">Cost</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(s.caching
                      ? [
                          ["Read from cache", turn.cacheRead, PRICES.cacheRead],
                          ["New, written to cache", turn.cacheWrite, PRICES.cacheWrite],
                          ["Output", turn.output, PRICES.output],
                        ]
                      : [
                          ["Input", turn.input, PRICES.input],
                          ["Output", turn.output, PRICES.output],
                        ]
                    ).map(([label, count, price]) => (
                      <tr key={label}>
                        <th scope="row">{label}</th>
                        <td>{n(count as number)}</td>
                        <td>× {price}</td>
                        <td>{n((count as number) * (price as number))}</td>
                      </tr>
                    ))}
                    <tr>
                      <th scope="row">Turn {at}</th>
                      <td />
                      <td />
                      <td>
                        <b>{n(turn.cost)}</b>
                      </td>
                    </tr>
                  </tbody>
                </table>
              </section>
              <section className="panel" aria-labelledby="loop-notes">
                <h2 id="loop-notes">How to read the numbers</h2>
                <dl className="viz-facts">
                  <dt>unit</dt>
                  <dd>One unit is the price of one uncached input token.</dd>
                  <dt>prices</dt>
                  <dd>
                    Cached input {PRICES.cacheRead}, cache write {PRICES.cacheWrite}, output {PRICES.output}. These are typical ratios, not any provider's price list.
                  </dd>
                  <dt>compaction</dt>
                  <dd>The summary is {n(SUMMARY)} tokens. The extra model call that writes it is not counted.</dd>
                  <dt>cache lifetime</dt>
                  <dd>Real caches expire after minutes without use. This run assumes every turn arrives in time.</dd>
                </dl>
              </section>
            </div>
          ) : null}
        </>
      )}
    </VisualizerPage>
  );
}

/* ── One turn's context, block by block ──────────────────────────────── */

function ContextStrip({ s, turns, turn, within }: { s: State; turns: readonly AgentTurn[]; turn: AgentTurn; within: number }) {
  const tip = useTooltip();
  const W = 720;
  const X = 10;
  const span = W - 2 * X;
  // Blocks since the last compaction; anything earlier survives only in the summary.
  const compactedAt = turns.slice(0, turn.turn).filter((t) => t.compacted).at(-1)?.turn ?? null;
  const blocks: { kind: "fixed" | "summary" | "output" | "result"; size: number; label: string }[] = [{ kind: "fixed", size: s.fixed, label: "System prompt, tools and task" }];
  if (compactedAt) blocks.push({ kind: "summary", size: SUMMARY, label: `Summary of turns 1–${compactedAt - 1}` });
  for (let t = compactedAt ?? 1; t < turn.turn; t++) {
    blocks.push({ kind: "output", size: s.output, label: `Turn ${t}: what the model wrote` });
    if (s.result) blocks.push({ kind: "result", size: s.result, label: `Turn ${t}: tool result` });
  }
  // During the turn, first the model's text and then the tool's result join the context.
  const sent = blocks.length;
  if (within > 0) {
    blocks.push({ kind: "output", size: s.output * Math.min(1, 2 * within), label: `Turn ${turn.turn}: what the model is writing` });
    if (s.result && within > 0.5) blocks.push({ kind: "result", size: s.result * (2 * within - 1), label: `Turn ${turn.turn}: tool result` });
  }
  let x = X;
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">
        What the model is sent on turn {turn.turn}: {n(turn.input)} tokens
      </h2>
      <ul className="viz-legend">
        <li data-key="ctx-fixed">Fixed prompt</li>
        {compactedAt ? <li data-key="ctx-summary">Summary</li> : null}
        <li data-key="ctx-output">Model output</li>
        <li data-key="ctx-result">Tool result</li>
      </ul>
      <svg viewBox={`0 0 ${W} 66`} role="img" aria-label={`Context on turn ${turn.turn}: ${n(turn.input)} of ${n(s.window)} tokens.`}>
        <rect className="mem-gpu" x={X} y={4} width={span} height={36} />
        {blocks.map((block, i) => {
          const w = (block.size / s.window) * span;
          const from = x;
          x += w;
          return <rect key={i} className="ctx-block" data-kind={block.kind} data-new={i >= sent ? "" : undefined} x={from} y={4} width={Math.max(0.6, w - (w > 4 ? 1.2 : 0.3))} height={36} onPointerMove={tip.show(`${block.label} · ${n(block.size)} tokens`)} onPointerLeave={tip.hide} />;
        })}
        <text className="viz-axis-note" x={X} y={58}>
          0
        </text>
        <text className="viz-axis-note" x={W - X} y={58} textAnchor="end">
          {n(s.window)}-token window
        </text>
      </svg>
      {tip.node}
    </div>
  );
}

/* ── Every turn's input, split by price ──────────────────────────────── */

function TurnBars({ s, turns, failedAt, at, onPick }: { s: State; turns: readonly AgentTurn[]; failedAt: number | null; at: number; onPick: (turn: number) => void }) {
  const tip = useTooltip();
  const W = 720;
  const H = 240;
  const M = { left: 48, right: 12, top: 24, bottom: 34 };
  const peak = Math.max(...turns.map((t) => t.input));
  const showWindow = peak > s.window * 0.45;
  const yMax = showWindow ? s.window * 1.04 : peak * 1.12;
  const y = (tokens: number) => H - M.bottom - (tokens / yMax) * (H - M.top - M.bottom);
  const slot = (W - M.left - M.right) / s.turns;
  const width = Math.min(26, slot - 2);
  const cx = (t: number) => M.left + (t - 0.5) * slot;
  const step = [1000, 2000, 5000, 10_000, 20_000, 50_000].find((v) => yMax / v <= 5) ?? 50_000;
  const ticks = Array.from({ length: Math.floor(yMax / step) + 1 }, (_, i) => i * step);
  const every = s.turns <= 20 ? 1 : 5;
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">Input tokens on each turn</h2>
      <ul className="viz-legend">
        {s.caching ? (
          <>
            <li data-key="weights">Read from cache (0.1×)</li>
            <li data-key="kv">New this turn (1.25×)</li>
          </>
        ) : (
          <li data-key="kv">Full price (1×)</li>
        )}
      </ul>
      <svg viewBox={`0 0 ${W} ${H}`} role="group" aria-label={`Input per turn, up to ${n(peak)} tokens.${failedAt ? ` The run stops at turn ${failedAt}: the context no longer fits.` : ""}`}>
        {ticks.map((t) => (
          <g key={t}>
            <path className="chart-grid" d={`M${M.left} ${y(t)} H${W - M.right}`} />
            <text className="chart-tick" x={M.left - 8} y={y(t) + 4} textAnchor="end">
              {k(t)}
            </text>
          </g>
        ))}
        {showWindow ? (
          <g>
            <path className="mem-limit" d={`M${M.left} ${y(s.window)} H${W - M.right}`} />
            <text className="mem-limit-text" x={M.left + 4} y={y(s.window) - 6}>
              {k(s.window)} window
            </text>
          </g>
        ) : null}
        {turns.map((t) => {
          const full = t.input - t.cacheRead;
          const label = `Turn ${t.turn} · ${n(t.input)} in${s.caching ? ` (${n(t.cacheRead)} cached)` : ""} · cost ${n(t.cost)}${t.compacted ? " · compacted" : ""}`;
          return (
            <g key={t.turn} className="turn-bar" data-on={t.turn === at ? "" : undefined} data-later={t.turn > at ? "" : undefined} role="button" tabIndex={0} aria-label={label} onClick={() => onPick(t.turn)} onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && (e.preventDefault(), onPick(t.turn))} onPointerMove={tip.show(label)} onPointerLeave={tip.hide}>
              <rect className="chart-hit" x={cx(t.turn) - slot / 2} y={M.top} width={slot} height={H - M.top - M.bottom} />
              {t.cacheRead ? <rect className="mem-weights" x={cx(t.turn) - width / 2} y={y(t.cacheRead)} width={width} height={Math.max(0, y(0) - y(t.cacheRead))} /> : null}
              <rect className="mem-kv" x={cx(t.turn) - width / 2} y={y(t.input)} width={width} height={Math.max(1, y(t.cacheRead) - y(t.cacheRead + full) - (t.cacheRead ? 1.5 : 0))} />
              {t.compacted ? (
                <>
                  <path className="chart-ref" d={`M${cx(t.turn)} ${y(turns[t.turn - 2]!.input) - 4} V${y(t.input) - 4}`} />
                  <text className="turn-mark" x={cx(t.turn)} y={y(turns[t.turn - 2]!.input) - 9} textAnchor="middle">
                    compacted
                  </text>
                </>
              ) : null}
              {t.turn === at ? <path className="turn-caret" d={`M${cx(t.turn) - 5} ${H - M.bottom + 9} l5 -6 l5 6 Z`} /> : null}
            </g>
          );
        })}
        {failedAt ? (
          <text className="turn-fail" x={Math.min(cx(failedAt), W - 90)} y={y(s.window) + 22} textAnchor={cx(failedAt) > W - 200 ? "end" : "start"}>
            ✕ turn {failedAt} does not fit
          </text>
        ) : null}
        {Array.from({ length: s.turns }, (_, i) => i + 1)
          .filter((t) => t === 1 || t % every === 0)
          .map((t) => (
            <text key={t} className="chart-tick" x={cx(t)} y={H - M.bottom + 20} textAnchor="middle">
              {t}
            </text>
          ))}
        <text className="viz-axis-label" x={W - M.right} y={H - 2} textAnchor="end">
          TURN
        </text>
      </svg>
      {tip.node}
    </div>
  );
}
