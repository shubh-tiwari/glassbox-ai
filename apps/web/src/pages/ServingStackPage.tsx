import * as React from "react";
import { STACK, planCapacity, simulateStack, stackTraffic, type Pool, type StackDesign, type StackResult, type StackSample } from "@glassbox/inference-core";
import { Segmented, Slider } from "../components/controls";
import { Lesson, type LessonStep } from "../components/Lesson";
import { useTooltip } from "../components/Tooltip";
import { Pile, PlayerBar, pileUnit, usePlayer } from "../components/motion";
import { VisualizerPage } from "../components/VisualizerPage";
import { EXERCISES } from "../practice-files";
import { systemStage } from "../study/systems";
import { along } from "../study/journey";
import { go } from "../study/route";
import type { Point } from "../study/types";
import "./viz.css";

const STAGE = systemStage("serving-stack");
const BARE: StackDesign = { largeGpus: 8, smallGpus: 0, routing: false, prefixCache: false, chunked: false, queueCap: false };
const GOOD: StackDesign = { largeGpus: 4, smallGpus: 2, routing: true, prefixCache: true, chunked: true, queueCap: false };
const TRAFFIC = { perSecond: 30, spike: false, seed: 1 };
type Traffic = typeof TRAFFIC;
const n = (x: number) => x.toLocaleString("en-US");
const pct = (x: number) => (x > 0 && x < 0.001 ? "<0.1%" : `${(x * 100).toFixed(x > 0 && x < 0.1 ? 1 : 0)}%`);
const time = (s: number) => (s < 10 ? `${s.toFixed(2)} s` : `${s.toFixed(0)} s`);
const same = (a: object, b: object) => JSON.stringify(a) === JSON.stringify(b);
/** A pool is in trouble when more requests pile up than its GPUs can start in a moment. */
const swamped = (r: StackResult, pool: Pool) => r.pools[pool].maxQueue > 8 * r.pools[pool].gpus;

/** Seconds until the last queue is empty, with a little room after it. */
function runLength(result: StackResult): number {
  const q = result.queue;
  const lastBusy = q.reduce((last, p, i) => (p.large + p.small > 0 ? i : last), 0);
  return Math.max(STACK.duration, Math.min(q.length - 1, lastBusy + 5));
}

export function ServingStackPage({ tab }: { tab: string | null }) {
  const player = usePlayer(14);
  const [design, setDesign] = React.useState<StackDesign>(BARE);
  const [traffic, setTraffic] = React.useState<Traffic>(TRAFFIC);
  // A changed setting shows its result at once; new traffic and examples are played.
  const change = (patch: Partial<StackDesign>) => {
    player.finish();
    setDesign((d) => {
      const next = { ...d, ...patch };
      // Routing needs somewhere to route to, and a small pool is idle without it.
      if (patch.routing && next.smallGpus === 0) return { ...next, smallGpus: 2 };
      if (patch.smallGpus === 0) return { ...next, routing: false };
      if (patch.smallGpus && d.smallGpus === 0) return { ...next, routing: true };
      return next;
    });
  };
  const press = (patch: Partial<Traffic>) => {
    setTraffic((t) => ({ ...t, ...patch }));
    if (patch.seed === undefined) player.finish();
    else player.show(0, 1);
  };
  const live = React.useDeferredValue(design);
  const liveTraffic = React.useDeferredValue(traffic);
  const result = React.useMemo(() => simulateStack(live, liveTraffic), [live, liveTraffic]);
  const end = runLength(result);
  const clock = player.t < 1 ? player.t * end : null;
  const now = clock === null ? null : result.queue[Math.floor(clock)]!;
  const arrivals = React.useMemo(() => stackTraffic(liveTraffic), [liveTraffic]);
  const preset = (label: string, d: Partial<StackDesign>, spike = false) => {
    const goal = { ...BARE, ...d };
    const load = { ...TRAFFIC, spike };
    return { label, run: () => (setDesign(goal), setTraffic(load), player.show(0, 1)), on: same(design, goal) && same(traffic, load) };
  };
  const rejected = result.rejected / result.requests;
  const at = (q: number) => result.firstTokens[Math.min(result.firstTokens.length - 1, Math.floor(result.firstTokens.length * q))] ?? 0;

  const goals = [
    { text: "95% get their first token within 1 s", now: time(result.p95First), ok: result.p95First < 1 },
    { text: "under 1% turned away", now: pct(rejected), ok: rejected < 0.01 },
    { text: "under 1% see the text freeze", now: pct(result.frozen), ok: result.frozen < 0.01 },
    { text: "at least 95% good answers", now: pct(result.good), ok: result.good >= 0.95 },
    { text: "at most $15 per hour", now: `$${result.dollarsPerHour}`, ok: result.dollarsPerHour <= 15 },
  ];

  const plan = planCapacity("large", liveTraffic.perSecond, live.prefixCache);
  const steps: LessonStep[] = [
    {
      title: "A queue that never empties",
      body: (
        <>
          <p>30 requests arrive every second. Eight GPUs are not enough, so a few more join the queue each second. Nothing looks broken at first, but everyone waits longer than the one before.</p>
          <p>
            With enough GPUs the queue stays empty. There is little in between: a system either <b>keeps up or falls behind</b>.
          </p>
        </>
      ),
      tries: [preset("8 GPUs", {}), preset("16 GPUs", { largeGpus: 16 }), preset("20 GPUs", { largeGpus: 20 })],
      watch: "The GPUs read 100% busy in all three. A GPU is “busy” even when its batch is half empty, so watch the queue and the batch size instead.",
    },
    {
      title: "Do not read the same thing twice",
      body: (
        <>
          <p>
            Every prompt here starts with the same {n(STACK.sharedPrompt)} tokens of instructions. With a <b>prefix cache</b> each GPU reads them once and reuses the result.
          </p>
          <p>That helps twice. There is less to read, and the shared part is stored only once, so more requests fit in a batch.</p>
        </>
      ),
      tries: [preset("20 GPUs", { largeGpus: 20 }), preset("10 GPUs", { largeGpus: 10 }), preset("10 GPUs + prefix cache", { largeGpus: 10, prefixCache: true })],
      watch: "Half the GPUs, half the cost, and the first token comes sooner than with 20.",
    },
    {
      title: "Long documents freeze the rest",
      body: (
        <>
          <p>
            3% of requests bring an {n(STACK.longPrompt)}-token document. While a GPU reads one, every other answer on that GPU stops for most of a second.
          </p>
          <p>
            <b>Chunked reading</b> takes {STACK.chunk} tokens per step at most, and keeps writing in between. The long requests, and those behind them, wait longer for their first token.
          </p>
        </>
      ),
      tries: [preset("Whole prompts", { largeGpus: 10, prefixCache: true }), preset("In chunks", { largeGpus: 10, prefixCache: true, chunked: true })],
      watch: "Frozen text drops from 69% of requests to none. The slowest first tokens rise from 0.33 s to 1.63 s. That is the trade.",
    },
    {
      title: "Send easy work to a small model",
      body: (
        <>
          <p>
            60% of the requests are easy, and a small model answers those just as well. It is about four times faster, on a GPU that costs a third as much. A <b>router</b> decides who goes where.
          </p>
          <p>Routers make mistakes. Here 5% of the hard requests go to the small model, which gets most of them wrong. And each pool now has to be the right size on its own.</p>
        </>
      ),
      tries: [preset("10 large", { largeGpus: 10, prefixCache: true, chunked: true }), preset("4 large, 1 small", { ...GOOD, smallGpus: 1 }), preset("4 large, 2 small", GOOD)],
      watch: "$30 an hour becomes $14, for one point fewer good answers. With only one small GPU, the easy requests are the ones that wait.",
    },
    {
      title: "When traffic spikes",
      body: (
        <>
          <p>For 20 seconds, three times as many requests arrive. The design that was just right now falls behind, and the queue outlasts the spike.</p>
          <p>
            You can buy enough GPUs for the peak, and run them with nearly empty batches the rest of the time. Or you can <b>turn some requests away</b> at once, so that the ones you accept are still served quickly.
          </p>
        </>
      ),
      tries: [preset("No plan", GOOD, true), preset("Reject early", { ...GOOD, queueCap: true }, true), preset("Buy for the peak", { ...GOOD, largeGpus: 12, smallGpus: 5 }, true)],
      watch: "The slowest first tokens: 28 s with no plan, about 2.5 s if a fifth are turned away, or 0.47 s for three times the money.",
    },
  ];

  return (
    <VisualizerPage
      route="serving-stack"
      tab={tab}
      name="LLM serving stack"
      title="Serve the same traffic for a quarter of the price."
      lede="Two minutes of requests flow through a gateway, a router and two groups of GPUs. Find the design that keeps everyone happy and costs the least."
      code={{
        title: "The parts in front of the GPUs, in plain Python",
        body: (
          <>
            <code>TokenBucket</code> limits traffic, <code>PrefixCache</code> remembers prompts, <code>pick_server</code> balances load and <code>gpus_needed</code> sizes the fleet. This is the reference answer
            to the exercise in the Practice tab, so try that first if you want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.servingStack}
      questions={STAGE.questions}
      compute={STAGE.compute}
    >
      {(learning) => (
        <>
          <div className="lab" data-learning={learning ? "" : undefined}>
            <aside className="panel controls" aria-label="Traffic and design">
              <Slider label="Requests per second" value={traffic.perSecond} min={5} max={60} step={5} onChange={(perSecond) => press({ perSecond })} />
              <Segmented label="Traffic" value={traffic.spike ? 1 : 0} options={[{ value: 0, label: "Steady" }, { value: 1, label: "3× spike" }]} onChange={(v) => press({ spike: v === 1 })} />
              <Slider label="GPUs, large model" value={design.largeGpus} min={1} max={24} display={`${design.largeGpus} · $${design.largeGpus * STACK.large.price}/h`} onChange={(largeGpus) => change({ largeGpus })} />
              <Slider label="GPUs, small model" value={design.smallGpus} min={0} max={12} display={`${design.smallGpus} · $${design.smallGpus * STACK.small.price}/h`} onChange={(smallGpus) => change({ smallGpus })} />
              <div className="ctl" role="group" aria-label="Design choices">
                <div className="ctl-head">
                  <span>Design choices</span>
                </div>
                <div className="tries">
                  {(
                    [
                      ["prefixCache", "Prefix cache"],
                      ["chunked", "Chunked reading"],
                      ["routing", "Route easy requests"],
                      ["queueCap", "Reject early"],
                    ] as const
                  ).map(([key, label]) => (
                    <button key={key} type="button" className="try" aria-pressed={design[key]} onClick={() => change({ [key]: !design[key] })}>
                      {label}
                    </button>
                  ))}
                </div>
              </div>
              <div className="tries">
                <button type="button" className="try" onClick={() => press({ seed: traffic.seed + 1 })}>
                  New traffic
                </button>
                <button type="button" className="try" onClick={() => (setDesign(BARE), setTraffic(TRAFFIC))}>
                  Reset
                </button>
              </div>
            </aside>

            <section className="viz-main" aria-label="The system under load">
              <PlayerBar player={player} label="Send the traffic">
                <b>{Math.floor(clock ?? end)} s</b> of {end} s ·{" "}
                {now === null ? (
                  "the last request has been served"
                ) : (
                  <>
                    <b>{n(now.large + now.small)}</b> waiting, <b>{n(now.running.reduce((a, b) => a + b, 0))}</b> being answered
                  </>
                )}
              </PlayerBar>
              <Diagram design={live} traffic={liveTraffic} result={result} now={now} clock={clock} arrivals={arrivals} speed={end / 14} onChange={change} />
              <QueueChart result={result} spike={liveTraffic.spike} clock={clock} />
              <dl className="viz-stats">
                <div data-status={result.p95First >= 10 ? "bad" : undefined}>
                  <dt>First token, slowest 5%</dt>
                  <dd>
                    {time(result.p95First)}
                    <small>or more; half wait under {time(at(0.5))}</small>
                  </dd>
                </div>
                <div>
                  <dt>Text froze</dt>
                  <dd>
                    {pct(result.frozen)}
                    <small>of requests, for over {STACK.freeze / 1000} s</small>
                  </dd>
                </div>
                <div>
                  <dt>Good answers</dt>
                  <dd>
                    {pct(result.good)}
                    <small>{result.rejected ? `${n(result.rejected)} turned away` : "nobody turned away"}</small>
                  </dd>
                </div>
                <div>
                  <dt>Cost</dt>
                  <dd>
                    ${result.dollarsPerHour}
                    <small>per hour, all GPUs</small>
                  </dd>
                </div>
              </dl>
            </section>

            {learning ? <Lesson label="Lesson: the serving stack" steps={steps} onClose={() => go("serving-stack")} /> : null}
          </div>
          <div className="below">
            <section className="panel" aria-labelledby="ss-goals">
              <h2 id="ss-goals">
                Design challenge: {goals.filter((g) => g.ok).length} of {goals.length} goals met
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
              <p className="viz-axis-text">The goals fit steady traffic of {TRAFFIC.perSecond} requests per second. Then turn on the spike: what is the cheapest design that still meets the first four?</p>
            </section>
            <section className="panel" aria-labelledby="ss-paper">
              <h2 id="ss-paper">
                Size it on paper <span className="tag">calculated</span>
              </h2>
              <dl className="viz-facts">
                <dt>read</dt>
                <dd>
                  {n(Math.round(plan.read))} tokens × {STACK.large.read} ms = {(plan.readSeconds * 1000).toFixed(0)} ms
                </dd>
                <dt>write</dt>
                <dd>
                  {plan.output} tokens × {STACK.large.write} ms = {(plan.writeSeconds * 1000).toFixed(0)} ms
                </dd>
                <dt>step share</dt>
                <dd>
                  {plan.output} steps × {STACK.large.step} ms ÷ {plan.batch.toFixed(0)} in the batch = {(plan.stepSeconds * 1000).toFixed(0)} ms
                </dd>
                <dt>GPUs</dt>
                <dd>
                  {liveTraffic.perSecond} per second × {plan.secondsPerRequest.toFixed(2)} s = <b>{plan.gpus.toFixed(1)} large GPUs</b>, if they take everything and you want no headroom
                </dd>
                <dt>assumed</dt>
                <dd>All speeds, sizes and prices are round numbers, not measurements of any model or GPU. The large GPU costs ${STACK.large.price} an hour and the small one ${STACK.small.price}.</dd>
              </dl>
            </section>
          </div>
        </>
      )}
    </VisualizerPage>
  );
}

/* ── The stack, with what each part is going through ─────────────────── */

const TO_LARGE: readonly Point[] = [[60, 175], [390, 175], [394, 160], [418, 160], [418, 78], [450, 78]];
const TO_SMALL: readonly Point[] = [[60, 175], [390, 175], [394, 190], [418, 190], [418, 272], [450, 272]];
/** Turned away at the gateway. */
const AWAY: readonly Point[] = [[86, 221], [86, 300]];
/** Room for the requests that wait, left of each pool. */
const PILE = { x: 222, columns: 23, rows: 6 };

function Diagram({ design, traffic, result, now, clock, arrivals, speed, onChange }: { design: StackDesign; traffic: Traffic; result: StackResult; now: StackSample | null; clock: number | null; arrivals: ReturnType<typeof stackTraffic>; speed: number; onChange: (patch: Partial<StackDesign>) => void }) {
  const smallOn = design.smallGpus > 0;
  const letIn = clock === null ? result.requests : arrivals.filter((r) => r.arrival <= clock).length - now!.rejected;
  const rejected = now?.rejected ?? result.rejected;
  // One dot for every tenth request, travelling for about a second on screen.
  const TRIP = 1.1 * speed;
  const dots =
    clock === null
      ? []
      : arrivals.flatMap((r, i) => {
          const f = (clock - r.arrival) / TRIP;
          if (i % 10 !== 0 || f < 0 || f > 1) return [];
          const small = design.routing && smallOn && r.looksEasy;
          if (result.turnedAway.has(i)) return [{ i, small, lost: true, at: along(AWAY, f), fade: 1 - f ** 3 }];
          return [{ i, small, lost: false, at: along(small ? TO_SMALL : TO_LARGE, f), fade: 1 }];
        });
  const unit = pileUnit(Math.max(result.pools.large.maxQueue, result.pools.small.maxQueue), PILE.columns * PILE.rows);
  const boxes = [
    { id: "gate", x: 0, y: 129, w: 172, h: 92, name: "Gateway", value: rejected ? `${n(rejected)} turned away` : `${n(letIn)} let in`, note: design.queueCap ? "rejects when queues fill" : "accepts everyone", bad: result.rejected / result.requests >= 0.01, on: design.queueCap, toggle: () => onChange({ queueCap: !design.queueCap }) },
    { id: "route", x: 222, y: 129, w: 172, h: 92, name: "Router", value: design.routing ? "easy → small" : "all → large", note: design.routing ? "5% of hard ones slip" : "click to route easy ones", bad: false, on: design.routing, toggle: () => onChange({ routing: !design.routing }) },
  ];
  const pools: { id: Pool; y: number; name: string }[] = [
    { id: "large", y: 0, name: "Large model" },
    { id: "small", y: 194, name: "Small model" },
  ];
  const key = (toggle: () => void) => (e: React.KeyboardEvent) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      toggle();
    }
  };
  return (
    <div className="viz-figure">
      <h2 className="viz-figure-title">
        The system under load <span className="tag">simulated</span>
      </h2>
      <svg viewBox="-2 -2 766 354" role="group" aria-label={`Gateway: ${boxes[0]!.value}. Router: ${boxes[1]!.value}. ${pools.map((p) => `${p.name}: ${result.pools[p.id].gpus} GPUs, up to ${result.pools[p.id].maxQueue} waiting`).join(". ")}.`}>
        <defs>
          <marker id="ss-head" viewBox="0 0 6 6" refX={5} refY={3} markerWidth={7} markerHeight={7} orient="auto">
            <path className="ah-head" d="M0 0.5 L5.5 3 L0 5.5 Z" />
          </marker>
        </defs>
        <path className="ah-wire" d="M172 175 H218" markerEnd="url(#ss-head)" />
        <path className="ah-wire" d="M394 160 H418 V78 H440" markerEnd="url(#ss-head)" />
        <path className="ah-wire" data-off={design.routing ? undefined : ""} d="M394 190 H418 V272 H440" markerEnd="url(#ss-head)" />
        {dots.map((d) => (
          <circle key={d.i} className="lane-dot" data-small={d.small && !d.lost ? "" : undefined} data-lost={d.lost ? "" : undefined} cx={d.at[0]} cy={d.at[1]} r={4} opacity={d.fade} />
        ))}
        {now ? (
          <>
            <Pile x={PILE.x} y={12} columns={PILE.columns} rows={PILE.rows} count={now.large} unit={unit} bad={now.large > 8 * design.largeGpus} />
            {smallOn ? <Pile x={PILE.x} y={286} columns={PILE.columns} rows={PILE.rows} count={now.small} unit={unit} bad={now.small > 8 * design.smallGpus} /> : null}
          </>
        ) : null}
        <text className="ah-note" x={2} y={117}>
          {traffic.perSecond} per second{traffic.spike ? ", 3× for 20 s" : ""}
        </text>
        {boxes.map((b) => (
          <g key={b.id} className="ah-part" data-bad={b.bad ? "" : undefined} role="button" tabIndex={0} aria-pressed={b.on} aria-label={`${b.name}: ${b.value}, ${b.note}`} onClick={b.toggle} onKeyDown={key(b.toggle)}>
            <rect x={b.x} y={b.y} width={b.w} height={b.h} />
            <text className="ah-name" x={b.x + 13} y={b.y + 27}>
              {b.name}
            </text>
            <text className="ah-value" x={b.x + 13} y={b.y + 51}>
              {b.value}
            </text>
            <text className="ah-note" x={b.x + 13} y={b.y + 72}>
              {b.note}
            </text>
          </g>
        ))}
        {pools.map((p) => {
          const pool = result.pools[p.id];
          const off = p.id === "small" && !smallOn;
          const bad = !off && (now ? now[p.id] > 8 * pool.gpus : swamped(result, p.id));
          const waiting = now ? `${n(now[p.id])} waiting` : `up to ${n(pool.maxQueue)} waiting`;
          const batches = now?.running.slice(p.id === "large" ? 0 : result.pools.large.gpus);
          return (
            <g key={p.id} className="ah-part" data-bad={bad ? "" : undefined} data-off={off ? "" : undefined}>
              <rect x={444} y={p.y} width={316} height={156} />
              <text className="ah-name" x={460} y={p.y + 26}>
                {p.name} · {pool.gpus} GPU{pool.gpus === 1 ? "" : "s"}
              </text>
              <text className="ah-value" x={460} y={p.y + 51}>
                {off ? "not in use" : bad ? `✗ ${waiting}` : waiting}
              </text>
              {off ? (
                <text className="ah-note" x={460} y={p.y + 73}>
                  turn on routing to add it
                </text>
              ) : (
                <>
                  <text className="ah-note" x={460} y={p.y + 73}>
                    {pct(pool.busy)} busy, batch of {pool.meanBatch.toFixed(0)} of {STACK.maxBatch}
                  </text>
                  <text className="ah-note" x={460} y={p.y + 92}>
                    {[design.prefixCache ? "prefix cache" : null, design.chunked ? "chunked reading" : null].filter(Boolean).join(", ") || "reads every prompt in full"}
                  </text>
                  {Array.from({ length: pool.gpus }, (_, i) => {
                    const fill = (batches ? batches[i]! : pool.meanBatch) / STACK.maxBatch;
                    const gx = 460 + (i % 12) * 24;
                    const gy = p.y + 104 + Math.floor(i / 12) * 22;
                    return (
                      <g key={i}>
                        <rect className="gpu-cell" x={gx} y={gy} width={20} height={18} />
                        <rect className="gpu-fill" data-pool={p.id} x={gx + 1} y={gy + 1 + 16 * (1 - fill)} width={18} height={16 * fill} />
                      </g>
                    );
                  })}
                </>
              )}
            </g>
          );
        })}
      </svg>
      <p className="viz-axis-text" data-steady="">Each square in a pool is a GPU, filled {now ? "with the batch it is running" : "to its average batch size"}. {now ? `A small square on the left is ${unit === 1 ? "1 request" : `${unit} requests`} waiting. ` : ""}Click the gateway or the router to change it.</p>
    </div>
  );
}

/* ── Waiting requests over time ──────────────────────────────────────── */

const NICE = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10_000];

function QueueChart({ result, spike, clock }: { result: StackResult; spike: boolean; clock: number | null }) {
  const tip = useTooltip();
  const W = 760;
  const H = 190;
  const M = { left: 46, right: 20, top: 20, bottom: 36 };
  const q = result.queue;
  const end = runLength(result);
  const peak = Math.max(...q.map((p) => Math.max(p.large, p.small)));
  const top = NICE.find((v) => v >= peak) ?? Math.ceil(peak / 10_000) * 10_000;
  const x = (t: number) => M.left + (t / end) * (W - M.left - M.right);
  const y = (v: number) => H - M.bottom - (v / top) * (H - M.top - M.bottom);
  const shown = q.slice(0, end + 1);
  const line = (pool: Pool) => shown.map((p, i) => `${i ? "L" : "M"}${x(p.t).toFixed(1)} ${y(p[pool]).toFixed(1)}`).join(" ");
  const small = result.pools.small.gpus > 0;
  const tick = end <= 150 ? 20 : end <= 300 ? 50 : 100;
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">Requests waiting for a GPU</h2>
      <ul className="viz-legend">
        <li data-key="weights">large model</li>
        {small ? <li data-key="kv">small model</li> : null}
      </ul>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Requests waiting over time. Peak: ${n(result.pools.large.maxQueue)} for the large model${small ? `, ${n(result.pools.small.maxQueue)} for the small one` : ""}.`}>
        {spike ? <rect className="ss-spike" x={x(STACK.spikeStart)} y={M.top} width={x(STACK.spikeEnd) - x(STACK.spikeStart)} height={H - M.top - M.bottom} /> : null}
        {[0, 0.5, 1].map((f) => (
          <g key={f}>
            <path className="chart-grid" d={`M${M.left} ${y(f * top)} H${W - M.right}`} />
            <text className="chart-tick" x={M.left - 8} y={y(f * top) + 4} textAnchor="end">
              {n(f * top)}
            </text>
          </g>
        ))}
        {Array.from({ length: Math.floor(end / tick) + 1 }, (_, i) => i * tick).map((t) => (
          <text key={t} className="chart-tick" x={x(t)} y={H - M.bottom + 17} textAnchor="middle">
            {t} s
          </text>
        ))}
        {spike ? (
          <text className="chart-ref-text" x={x(STACK.spikeStart) + 5} y={M.top - 6}>
            3× traffic
          </text>
        ) : null}
        <path className="chart-ref" d={`M${x(STACK.duration)} ${M.top} V${H - M.bottom}`} />
        <text className="chart-ref-text" x={x(STACK.duration)} y={M.top - 6} textAnchor={end > STACK.duration * 1.2 ? "middle" : "end"}>
          traffic ends
        </text>
        <clipPath id="ss-past">
          <rect x={0} y={0} width={clock === null ? W : x(clock)} height={H} />
        </clipPath>
        <g clipPath="url(#ss-past)">
          <path className="chart-line" data-series="1" d={line("large")} />
          {small ? <path className="chart-line" d={line("small")} /> : null}
        </g>
        {clock === null ? null : <path className="playhead" d={`M${x(clock)} ${M.top} V${H - M.bottom}`} />}
        <rect
          className="chart-hit"
          x={M.left}
          y={M.top}
          width={W - M.left - M.right}
          height={H - M.top - M.bottom}
          onPointerMove={(e) => {
            const box = e.currentTarget.getBoundingClientRect();
            const p = shown[Math.round(Math.min(1, Math.max(0, (e.clientX - box.left) / box.width)) * (shown.length - 1))]!;
            tip.show(`${p.t} s: ${n(p.large)} waiting for the large model${small ? `, ${n(p.small)} for the small one` : ""}`)(e);
          }}
          onPointerLeave={tip.hide}
        />
      </svg>
      {tip.node}
    </div>
  );
}
