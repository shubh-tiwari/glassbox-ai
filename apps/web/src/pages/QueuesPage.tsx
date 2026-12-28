import * as React from "react";
import { drainSeconds, meanOrderWork, ORDER_QUEUE, queueFaultTimes, simulateOrderQueue, type OrderQueueDesign, type OrderQueueResult, type OrderRun, type OrderTraffic, type QueueFault, type QueueSample } from "@glassbox/inference-core";
import { Segmented, Slider } from "../components/controls";
import { Lesson, type LessonStep } from "../components/Lesson";
import { useTooltip } from "../components/Tooltip";
import { PlayerBar, pileUnit, usePlayer } from "../components/motion";
import { VisualizerPage } from "../components/VisualizerPage";
import { EXERCISES } from "../practice-files";
import { QUEUES_STAGE } from "../study/queues";
import { along } from "../study/journey";
import { go } from "../study/route";
import "./viz.css";
import "./queues.css";

const BARE: OrderQueueDesign = { queue: true, workers: 8, confirm: "before", hide: 10, extend: false, key: false, tries: 0, pauses: false };
const TRAFFIC: OrderTraffic = { perSecond: 6, fault: "all", seed: 1 };
const PLAY_SECONDS = 16;
const FAULTS: readonly { value: QueueFault; label: string }[] = [
  { value: "none", label: "Nothing" },
  { value: "burst", label: "Burst" },
  { value: "crash", label: "Crash" },
  { value: "broken", label: "Broken orders" },
  { value: "down", label: "Card firm down" },
  { value: "all", label: "Bad minute" },
];
const n = (x: number) => x.toLocaleString("en-US");
/** Never rounds a failure away. */
const pct = (x: number) => (x >= 1 ? "100%" : `${(Math.floor(x * 1000) / 10).toFixed(1)}%`);
const secs = (s: number) => (Number.isFinite(s) ? `${s.toFixed(1)} s` : "never");
const same = (a: object, b: object) => JSON.stringify(a) === JSON.stringify(b);
const inside = (span: readonly [number, number] | null, t: number) => span !== null && t >= span[0] && t < span[1];
const orders = (x: number) => `${n(x)} ${x === 1 ? "order" : "orders"}`;

export function QueuesPage({ tab }: { tab: string | null }) {
  const player = usePlayer(PLAY_SECONDS);
  const [design, setDesign] = React.useState<OrderQueueDesign>(BARE);
  const [traffic, setTraffic] = React.useState<OrderTraffic>(TRAFFIC);
  // A changed setting shows its result at once; new trouble, new orders and examples are played.
  const change = (patch: Partial<OrderQueueDesign>) => (player.finish(), setDesign((d) => ({ ...d, ...patch })));
  const press = (patch: Partial<OrderTraffic>) => (setTraffic((t) => ({ ...t, ...patch })), patch.perSecond === undefined ? player.show(0, 1) : player.finish());
  const live = React.useDeferredValue(design);
  const liveTraffic = React.useDeferredValue(traffic);
  const result = React.useMemo(() => simulateOrderQueue(live, liveTraffic), [live, liveTraffic]);
  // The challenge always runs the same bad minute, whatever is on screen.
  const exam = React.useMemo(() => (same(liveTraffic, TRAFFIC) ? result : simulateOrderQueue(live, TRAFFIC)), [live, liveTraffic, result]);
  const end = (result.samples.length - 1) * ORDER_QUEUE.sample;
  const clock = player.t < 1 ? player.t * end : null;
  const now = clock === null ? null : result.samples[Math.min(result.samples.length - 1, Math.floor(clock / ORDER_QUEUE.sample))]!;
  const preset = (label: string, fault: QueueFault, d: Partial<OrderQueueDesign>) => {
    const goal = { ...BARE, ...d };
    const load = { ...TRAFFIC, fault };
    return { label, run: () => (setDesign(goal), setTraffic(load), player.show(0, 1)), on: same(design, goal) && same(traffic, load) };
  };
  const missing = result.good - result.done;
  const extra = result.runs.length - new Set(result.runs.map((r) => r.order)).size;

  const goals = [
    { text: "every good order gets done", now: `${n(exam.done)} of ${n(exam.good)}`, ok: exam.done === exam.good },
    { text: "nobody pays twice", now: `${n(exam.chargedTwice)} do`, ok: exam.chargedTwice === 0 },
    { text: "all but the slowest 1% done within 23 s", now: secs(exam.p99), ok: exam.p99 <= 23 },
    { text: "the broken orders end up set aside", now: `${exam.brokenAside} of ${exam.broken}`, ok: exam.brokenAside === exam.broken },
    { text: "at most 8 workers", now: String(live.workers), ok: live.workers <= 8 },
  ];

  const work = meanOrderWork();
  const capacity = live.workers / work;
  const burst = liveTraffic.perSecond * ORDER_QUEUE.burstFactor;
  const drain = drainSeconds(liveTraffic.perSecond, burst, 5, live.workers, work);
  const pile = Math.max(0, burst - capacity) * 5;
  const after = design.queue && design.confirm === "after";

  const steps: LessonStep[] = [
    {
      title: "Write it down, do it later",
      body: (
        <>
          <p>
            A shop gets {TRAFFIC.perSecond} orders a second. Each one means charging a card and sending a receipt. Most take {ORDER_QUEUE.normal} s, but one in twenty takes {ORDER_QUEUE.slow} s.
          </p>
          <p>
            If the shop calls a worker directly, an order that finds them all busy is <b>refused</b>. A <b>queue</b> only has to write the order down. A burst then costs time instead of orders.
          </p>
        </>
      ),
      tries: [preset("Direct call", "burst", { queue: false }), preset("With a queue", "burst", {}), preset("5 workers", "burst", { workers: 5 })],
      watch: "Orders come in 4 times as fast for 5 seconds. Direct calls refuse 110 of 493. The queue loses none, but the slowest 1% take 15 s or more, and 27.5 s with only 5 workers.",
    },
    {
      title: "When does it leave the queue?",
      body: (
        <>
          <p>At 24 s all workers crash in the middle of their work. What happens to those orders depends on when a worker tells the queue “done”.</p>
          <p>
            <b>Before</b> the work: the order is gone. <b>After</b> the work: the queue hands it out again, and some of those cards were already charged. You can lose work or repeat it. So repeat it, and give each order a <b>key</b>, so that the
            card firm charges it only once.
          </p>
        </>
      ),
      tries: [preset("Before", "crash", {}), preset("After", "crash", { confirm: "after" }), preset("After, with a key", "crash", { confirm: "after", key: true })],
      watch: "Before: 6 orders are lost. After: none, but 5 people pay twice. With a key: none lost, and nobody pays twice.",
    },
    {
      title: "How long to wait for a worker",
      body: (
        <>
          <p>The queue cannot see a crash. It hides a taken order for a while, and if no “done” arrives, it offers the order again.</p>
          <p>
            Hide it for <b>too short</b>, and a slow order goes to a second worker while the first is still on it. <b>Too long</b>, and crashed orders sit there. The way out: hide it briefly, and let the worker <b>ask for more time</b> as long as it
            is alive.
          </p>
        </>
      ),
      tries: [
        preset("2 s", "crash", { confirm: "after", key: true, hide: 2 }),
        preset("30 s", "crash", { confirm: "after", key: true, hide: 30 }),
        preset("2 s, asks for more", "crash", { confirm: "after", key: true, hide: 2, extend: true }),
      ],
      watch: "With 2 s, 48 tries are repeated, and that extra work makes half of all orders take over 15 s. With 30 s, the crashed orders are done after 31 s. Asking for more time repeats only 6 tries, and the slowest 1% take 10.7 s.",
    },
    {
      title: "The order that never works",
      body: (
        <>
          <p>Six broken orders arrive at 32 s. Every try fails, and every time they go back to the front of the line.</p>
          <p>
            They keep six of eight workers busy with nothing, and good orders wait behind them. After a few tries, <b>set the order aside</b> for a person to look at. That place is called a <b>dead-letter queue</b>.
          </p>
        </>
      ),
      tries: [preset("Try forever", "broken", { confirm: "after", key: true }), preset("At most 5 tries", "broken", { confirm: "after", key: true, tries: 5 })],
      watch: "Trying forever takes 1,952 extra tries, and the slowest 1% wait 36.6 s. With at most 5 tries, the six are set aside at once, and it is 6.5 s.",
    },
    {
      title: "Wait before you try again",
      body: (
        <>
          <p>Now the orders are fine, but the card firm is down for 8 seconds. Five quick tries take one second. After that, good orders are set aside as if they were broken.</p>
          <p>
            <b>Growing pauses</b> of about 1, 2, 4 and 8 seconds outlast the trouble. A bit of chance in each pause keeps the orders from all coming back at the same moment.
          </p>
        </>
      ),
      tries: [preset("5 quick tries", "down", { confirm: "after", key: true, tries: 5 }), preset("With growing pauses", "down", { confirm: "after", key: true, tries: 5, pauses: true })],
      watch: "5 quick tries set 48 good orders aside. With pauses, all of them get done, and the slowest 1% take 13.6 s.",
    },
  ];

  return (
    <VisualizerPage
      route="message-queues"
      tab={tab}
      name="Message queues and retries"
      title="Finish every order, and charge it once."
      lede="Orders wait in a queue while workers charge the cards. Then workers crash, orders are broken and the card firm goes down. Set the rules so that nothing is lost and nobody pays twice."
      code={{
        title: "A small message queue, in plain Python",
        body: (
          <>
            <code>Queue</code> hides orders, offers them again and sets them aside. <code>pause</code> grows between tries, <code>CardFirm</code> charges a key only once, and <code>work</code> puts them together. This is the reference answer
            to the exercise in the Practice tab, so try that first if you want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.messageQueues}
      questions={QUEUES_STAGE.questions}
      compute={QUEUES_STAGE.compute}
    >
      {(learning) => (
        <>
          <div className="lab" data-learning={learning ? "" : undefined}>
            <aside className="panel controls" aria-label="Trouble and design">
              <div className="ctl" role="group" aria-label="What goes wrong">
                <div className="ctl-head">
                  <span>What goes wrong</span>
                </div>
                <div className="tries">
                  {FAULTS.map((f) => (
                    <button key={f.value} type="button" className="try" aria-pressed={traffic.fault === f.value} onClick={() => press({ fault: f.value })}>
                      {f.label}
                    </button>
                  ))}
                </div>
              </div>
              <Slider label="Orders per second" value={traffic.perSecond} min={2} max={12} onChange={(perSecond) => press({ perSecond })} />
              <Slider label="Workers" value={design.workers} min={3} max={12} onChange={(workers) => change({ workers })} />
              <Segmented
                label="The shop"
                value={design.queue ? 1 : 0}
                options={[
                  { value: 0, label: "Calls a worker" },
                  { value: 1, label: "Uses a queue" },
                ]}
                onChange={(queue) => change({ queue: queue === 1 })}
              />
              <Segmented
                label="Workers say “done”"
                value={design.confirm}
                options={[
                  { value: "before" as const, label: "Before work", disabled: !design.queue },
                  { value: "after" as const, label: "After work", disabled: !design.queue },
                ]}
                onChange={(confirm) => change({ confirm })}
              />
              <Segmented label="Hide a taken order for" value={design.hide} options={[2, 5, 10, 30].map((value) => ({ value, label: `${value} s`, disabled: !after }))} onChange={(hide) => change({ hide })} />
              <Segmented label="Set aside after" value={design.tries} options={[3, 5, 8, 0].map((value) => ({ value, label: value ? `${value} tries` : "Never", disabled: !after }))} onChange={(tries) => change({ tries })} />
              <div className="tries">
                <button type="button" className="try" aria-pressed={design.extend} disabled={!after} onClick={() => change({ extend: !design.extend })}>
                  Ask for more time
                </button>
                <button type="button" className="try" aria-pressed={design.pauses} disabled={!after} onClick={() => change({ pauses: !design.pauses })}>
                  Growing pauses
                </button>
                <button type="button" className="try" aria-pressed={design.key} disabled={!after} onClick={() => change({ key: !design.key })}>
                  Key per order
                </button>
              </div>
              <div className="tries">
                <button type="button" className="try" onClick={() => press({ seed: traffic.seed + 1 })}>
                  New orders
                </button>
                <button type="button" className="try" onClick={() => (setDesign(BARE), setTraffic(TRAFFIC), player.show(0, 1))}>
                  Reset
                </button>
              </div>
            </aside>

            <section className="viz-main" aria-label="Orders, queue and workers">
              <PlayerBar player={player} label="Send the orders">
                <b>{Math.floor(clock ?? end)} s</b> of {Math.floor(end)} s ·{" "}
                {now === null ? (
                  <>
                    <b>{n(result.done)}</b> of {n(result.good)} good orders done, <b>{n(result.chargedTwice)}</b> paid twice
                  </>
                ) : (
                  <>
                    <b>{n(now.done)}</b> done, <b>{n(now.lost)}</b> lost, <b>{n(now.twice)}</b> paid twice
                  </>
                )}
              </PlayerBar>
              <Diagram design={live} traffic={liveTraffic} result={result} now={now} clock={clock} speed={end / PLAY_SECONDS} />
              <WaitChart result={result} traffic={liveTraffic} end={end} clock={clock} />
              <dl className="viz-stats">
                <div data-status={missing ? "bad" : undefined}>
                  <dt>Good orders done</dt>
                  <dd>
                    {pct(result.done / result.good)}
                    <small>{missing === 0 ? "none missing" : [result.refused && `${n(result.refused)} refused`, result.lost && `${n(result.lost)} lost`, result.aside && `${n(result.aside)} set aside`, result.open && `${n(result.open)} still open`].filter(Boolean).join(", ")}</small>
                  </dd>
                </div>
                <div data-status={result.chargedTwice ? "bad" : undefined}>
                  <dt>Paid twice</dt>
                  <dd>
                    {n(result.chargedTwice)}
                    <small>{result.chargedTwice ? "or more often" : "nobody"}</small>
                  </dd>
                </div>
                <div>
                  <dt>Slowest 1%</dt>
                  <dd>
                    {secs(result.p99)}
                    <small>{Number.isFinite(result.p99) ? "or more" : "of good orders"}; half take under {secs(result.median)}</small>
                  </dd>
                </div>
                <div>
                  <dt>Repeated tries</dt>
                  <dd>
                    {n(extra)}
                    <small>on top of one for each order</small>
                  </dd>
                </div>
              </dl>
              <StoryFigure result={result} />
            </section>

            {learning ? <Lesson label="Lesson: message queues and retries" steps={steps} onClose={() => go("message-queues")} /> : null}
          </div>
          <div className="below">
            <section className="panel" aria-labelledby="mq-goals">
              <h2 id="mq-goals">
                Survive the bad minute: {goals.filter((g) => g.ok).length} of {goals.length} goals met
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
              <p className="viz-axis-text">Your rules are always tested on the bad minute at {TRAFFIC.perSecond} orders a second, whatever is playing above. Once it passes, switch off “ask for more time”: what goes wrong with 2 s, and what with 30 s?</p>
            </section>
            <section className="panel" aria-labelledby="mq-paper">
              <h2 id="mq-paper">
                Size it on paper <span className="tag">calculated</span>
              </h2>
              <dl className="viz-facts">
                <dt>one order</dt>
                <dd>
                  0.95 × {ORDER_QUEUE.normal} s + 0.05 × {ORDER_QUEUE.slow} s = <b>{work.toFixed(3)} s</b> of work on average
                </dd>
                <dt>needed</dt>
                <dd>
                  {liveTraffic.perSecond} per second × {work.toFixed(3)} s = {(liveTraffic.perSecond * work).toFixed(1)}, so at least <b>{Math.ceil(liveTraffic.perSecond * work)} workers</b>, or the line only grows
                </dd>
                <dt>capacity</dt>
                <dd>
                  {live.workers} workers ÷ {work.toFixed(3)} s = <b>{capacity.toFixed(1)} orders a second</b>
                </dd>
                <dt>a burst</dt>
                <dd>{pile ? `(${burst} − ${capacity.toFixed(1)}) per second × 5 s ≈ ${pile.toFixed(0)} orders waiting` : "Small enough to be handled at once"}</dd>
                <dt>to clear it</dt>
                <dd>{pile === 0 ? "Nothing to clear" : Number.isFinite(drain) ? `${pile.toFixed(0)} ÷ (${capacity.toFixed(1)} − ${liveTraffic.perSecond}) ≈ ${drain.toFixed(0)} s. More workers help twice: less piles up, and it clears faster` : "Never: there is no capacity left over"}</dd>
                <dt>assumed</dt>
                <dd>All times and rates are round numbers, not measurements. The card is charged {ORDER_QUEUE.chargeAt * 100}% of the way through the work, and crashed workers are back after {ORDER_QUEUE.restart} s.</dd>
              </dl>
            </section>
          </div>
        </>
      )}
    </VisualizerPage>
  );
}

/** For each run: was the order tried before? */
const useTryNumbers = (runs: readonly OrderRun[]) =>
  React.useMemo(() => {
    const seen = new Map<number, number>();
    return runs.map((r) => {
      const k = (seen.get(r.order) ?? 0) + 1;
      seen.set(r.order, k);
      return k;
    });
  }, [runs]);

/* ── Shop, queue, workers and the card firm ──────────────────────────── */

const H = 372;
const MID = 150;
const SQUARES = { columns: 18, rows: 9, pitch: 9 };

function Diagram({ design, traffic, result, now, clock, speed }: { design: OrderQueueDesign; traffic: OrderTraffic; result: OrderQueueResult; now: QueueSample | null; clock: number | null; speed: number }) {
  const tip = useTooltip();
  const tries = useTryNumbers(result.runs);
  const times = queueFaultTimes(traffic.fault);
  const burst = clock !== null && inside(times.burst, clock);
  const cardDown = clock !== null && inside(times.down, clock);
  const row = Math.min(40, H / design.workers);
  const top = (H - row * design.workers) / 2;
  const middle = (w: number) => top + row * (w + 0.5);
  const height = Math.min(30, row - 5);
  const peak = React.useMemo(() => result.samples.reduce((a, b) => (b.waiting > a.waiting ? b : a)), [result]);
  const last = result.samples.at(-1)!;
  const shown = now ?? peak;
  const unit = pileUnit(peak.waiting, SQUARES.columns * SQUARES.rows);
  const squares = Math.ceil(shown.waiting / unit);
  const returned = Math.min(squares, Math.round(shown.returned / unit));
  const aside = (now ?? last).aside;
  const perWorker = React.useMemo(() => result.runs.reduce<number[]>((sum, r) => ((sum[r.worker] = (sum[r.worker] ?? 0) + 1), sum), []), [result]);
  const TRIP = 0.5 * speed;
  const Q = { left: 136, right: 318 };
  const X = { worker: 372, end: 592, card: 640 };
  const door = (w: number) => (design.queue ? ([[Q.right, MID], [X.worker, middle(w)]] as const) : ([[104, MID], [X.worker, middle(w)]] as const));
  const dots: { key: string; at: readonly number[]; again?: boolean; bad?: boolean }[] = [];
  if (clock !== null) {
    const fly = (key: string, from: number, path: readonly (readonly number[])[], more: { again?: boolean; bad?: boolean } = {}) => {
      const f = (clock - from) / TRIP;
      if (f >= 0 && f <= 1) dots.push({ key, at: along(path as [number, number][], f), ...more });
    };
    result.orders.forEach((o, i) => {
      if (design.queue) fly(`o${i}`, o.at, [[104, MID], [Q.left, MID]]);
      else if (o.fate === "refused") fly(`o${i}`, o.at, [[104, MID], [150, MID], [150, MID + 60]], { bad: true });
    });
    result.runs.forEach((r, i) => {
      const again = tries[i]! > 1;
      fly(`t${i}`, r.start, door(r.worker), { again });
      if (r.charged !== null) fly(`c${i}`, r.charged, [[X.end, middle(r.worker)], [X.card, MID]], r.again ? { bad: true } : { again });
      if (r.result === "failed" && design.queue && design.confirm === "after") fly(`b${i}`, r.end, [...door(r.worker)].reverse(), { again: true });
    });
  }
  const rules = !design.queue ? [] : design.confirm === "before" ? ["gone as soon as it is taken"] : [`hidden for ${design.hide} s when taken`];
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">
        Orders on their way <span className="tag">simulated</span>
      </h2>
      <ul className="viz-legend">
        <li data-key="weights">first try</li>
        <li data-key="kv">tried before</li>
        <li data-mq="bad">{design.queue ? "a card charged again" : "refused"}</li>
      </ul>
      <svg
        viewBox={`-2 -2 766 ${H + 4}`}
        role="img"
        aria-label={`${design.workers} workers. ${n(result.done)} of ${n(result.good)} good orders done, ${n(result.lost)} lost, ${n(result.refused)} refused, ${n(result.aside + result.brokenAside)} set aside, ${n(result.chargedTwice)} charged twice. At most ${n(peak.waiting)} waiting.`}
      >
        {design.queue ? <path className="ah-wire" d={`M104 ${MID} H${Q.left}`} /> : <path className="ah-wire" data-off="" d={`M150 ${MID} V${MID + 60}`} />}
        {Array.from({ length: design.workers }, (_, w) => {
          const [a, b] = door(w);
          return <path key={w} className="ah-wire" d={`M${a[0]} ${a[1]} L${b[0]} ${b[1]} M${X.end} ${middle(w)} L${X.card} ${MID}`} />;
        })}
        {dots.map((d) => (
          <circle key={d.key} className="mq-dot" data-again={d.again ? "" : undefined} data-bad={d.bad ? "" : undefined} cx={d.at[0]} cy={d.at[1]} r={d.bad ? 5 : 3.2} />
        ))}

        <g className="ah-part">
          <rect x={0} y={MID - 44} width={104} height={88} />
          <text className="ah-name" x={12} y={MID - 18}>
            Shop
          </text>
          <text className="ah-value" x={12} y={MID + 5}>
            {traffic.perSecond * (burst ? ORDER_QUEUE.burstFactor : 1)}
          </text>
          <text className="ah-note" x={12} y={MID + 26}>
            {burst ? "a second: burst" : "a second"}
          </text>
        </g>

        {design.queue ? (
          <g onPointerMove={tip.show(`${orders(shown.waiting)} waiting, ${n(shown.returned)} of them tried before; ${n(shown.paused)} more in a pause`)} onPointerLeave={tip.hide}>
            <g className="ah-part">
              <rect x={Q.left} y={MID - 100} width={Q.right - Q.left} height={200} />
              <text className="ah-name" x={Q.left + 12} y={MID - 78}>
                {now ? "Queue" : "Queue, at its longest"}
              </text>
              <text className="ah-value" x={Q.left + 12} y={MID - 56}>
                {n(shown.waiting)} waiting
              </text>
              <text className="ah-note" x={Q.left + 12} y={MID + 68}>
                {rules[0]}
              </text>
              <text className="ah-note" x={Q.left + 12} y={MID + 86}>
                {design.pauses && design.confirm === "after" ? `${n(shown.paused)} in a pause` : ""}
              </text>
            </g>
            {Array.from({ length: Math.min(squares, SQUARES.columns * SQUARES.rows) }, (_, k) => (
              <rect
                key={k}
                className="mq-square"
                data-again={k < returned ? "" : undefined}
                x={Q.right - 18 - (k % SQUARES.columns) * SQUARES.pitch}
                y={MID - 42 + Math.floor(k / SQUARES.columns) * SQUARES.pitch}
                width={SQUARES.pitch - 2}
                height={SQUARES.pitch - 2}
              />
            ))}
          </g>
        ) : (
          <text className="ah-note" x={150} y={MID + 84} textAnchor="middle">
            {n((now ?? last).lost)} refused
          </text>
        )}

        {design.queue && design.confirm === "after" ? (
          <g onPointerMove={tip.show(`${orders(aside)} set aside${now ? "" : `: ${n(result.brokenAside)} broken, ${n(result.aside)} good`}`)} onPointerLeave={tip.hide}>
            <path className="ah-wire" data-off={design.tries ? undefined : ""} d={`M${(Q.left + Q.right) / 2} ${MID + 100} V${MID + 126}`} />
            <g className="ah-part" data-off={design.tries ? undefined : ""} data-bad={!now && result.aside ? "" : undefined}>
              <rect x={Q.left} y={MID + 126} width={Q.right - Q.left} height={86} />
              <text className="ah-name" x={Q.left + 12} y={MID + 146}>
                Set aside
              </text>
              <text className="ah-value" x={Q.left + 12} y={MID + 167}>
                {design.tries ? n(aside) : "never"}
              </text>
            </g>
            {Array.from({ length: Math.min(aside, 36) }, (_, k) => (
              <rect key={k} className="mq-square" data-aside="" x={Q.left + 12 + (k % 18) * SQUARES.pitch} y={MID + 180 + Math.floor(k / 18) * SQUARES.pitch} width={SQUARES.pitch - 2} height={SQUARES.pitch - 2} />
            ))}
          </g>
        ) : null}

        {Array.from({ length: design.workers }, (_, w) => {
          const at = now ? now.workers[w]! : -1;
          const run = at >= 0 ? result.runs[at]! : null;
          const order = run ? result.orders[run.order]! : null;
          const length = order?.slow ? ORDER_QUEUE.slow : ORDER_QUEUE.normal;
          const f = run ? Math.min(1, Math.max(0, (clock! - run.start) / length)) : 0;
          const down = at === -2;
          const y = middle(w);
          const again = run !== null && tries[at]! > 1;
          const state = down ? "down" : run ? (order!.broken ? "broken order" : again ? `try ${tries[at]}` : order!.slow ? "slow order" : "") : now ? "" : `${n(perWorker[w] ?? 0)} tries`;
          return (
            <g key={w} className="ah-part" data-bad={down ? "" : undefined} onPointerMove={tip.show(`Worker ${w + 1}: ${n(perWorker[w] ?? 0)} tries in all${state && now ? `. Now: ${state}` : ""}`)} onPointerLeave={tip.hide}>
              <rect x={X.worker} y={y - height / 2} width={X.end - X.worker} height={height} />
              <text className="ah-name" x={X.worker + 10} y={y + 4}>
                {w + 1}
              </text>
              <g>
                <rect className="mq-track" x={X.worker + 34} y={y - 4} width={90} height={8} />
                <rect className="mq-run" data-again={again ? "" : undefined} x={X.worker + 34} y={y - 4} width={90 * f} height={8} />
              </g>
              <text className={down ? "ah-harm" : "ah-note"} data-bad={down ? "" : undefined} x={X.end - 8} y={y + 4} textAnchor="end">
                {state}
              </text>
            </g>
          );
        })}

        <g className="ah-part" data-bad={cardDown ? "" : undefined} onPointerMove={tip.show(`${n((now ?? last).charges)} charges so far; ${n((now ?? last).twice)} people paid more than once`)} onPointerLeave={tip.hide}>
          <rect x={X.card} y={MID - 58} width={122} height={116} />
          <text className="ah-name" x={X.card + 12} y={MID - 34}>
            Card firm
          </text>
          <text className="ah-value" x={X.card + 12} y={MID - 11}>
            {cardDown ? "down" : `${n((now ?? last).charges)} charges`}
          </text>
          <text className={(now ?? last).twice ? "ah-harm" : "ah-note"} data-bad={(now ?? last).twice ? "" : undefined} x={X.card + 12} y={MID + 12}>
            {n((now ?? last).twice)} paid twice
          </text>
          <text className="ah-note" x={X.card + 12} y={MID + 38}>
            {design.key && design.queue && design.confirm === "after" ? "checks the key" : "asks no questions"}
          </text>
        </g>
      </svg>
      <p className="viz-axis-text" data-steady="">
        {design.queue
          ? `Each square is ${unit === 1 ? "one order" : `${unit} orders`} waiting. The bar shows how far a worker is. Oldest orders go first, so a returned one goes back to the front.`
          : "No queue: an order that finds every worker busy is refused, and the customer has to try again."}
      </p>
      {tip.node}
    </div>
  );
}

/* ── How long the line gets ──────────────────────────────────────────── */

function WaitChart({ result, traffic, end, clock }: { result: OrderQueueResult; traffic: OrderTraffic; end: number; clock: number | null }) {
  const tip = useTooltip();
  const W = 760;
  const Hc = 180;
  const M = { left: 46, right: 20, top: 24, bottom: 32 };
  const lines = React.useMemo(() => result.samples.map((s) => ({ waiting: s.waiting + s.paused, bad: s.lost + s.aside })), [result]);
  const peak = Math.max(20, ...lines.map((s) => Math.max(s.waiting, s.bad)));
  const step = [5, 10, 20, 50, 100].find((v) => peak / v <= 4) ?? 200;
  const top = Math.ceil(peak / step) * step;
  const x = (t: number) => M.left + (t / end) * (W - M.left - M.right);
  const y = (v: number) => Hc - M.bottom - (v / top) * (Hc - M.top - M.bottom);
  const line = (key: "waiting" | "bad") => lines.flatMap((s, i) => (i % 2 ? [] : [`${i ? "L" : "M"}${x(i * ORDER_QUEUE.sample).toFixed(1)} ${y(s[key]).toFixed(1)}`])).join(" ");
  const times = queueFaultTimes(traffic.fault);
  const bands = [
    { span: times.burst, name: "burst" },
    { span: times.crash, name: "crash" },
    { span: times.down, name: "card firm down" },
  ].flatMap((b) => (b.span ? [{ name: b.name, from: b.span[0], to: b.span[1] }] : []));
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">How long the line gets</h2>
      <ul className="viz-legend">
        <li data-key="weights">orders waiting or in a pause</li>
        <li data-key="kv">refused, lost or set aside so far</li>
      </ul>
      <svg viewBox={`0 0 ${W} ${Hc}`} role="img" aria-label={`Orders waiting over time, at most ${n(Math.max(...lines.map((s) => s.waiting)))}. Refused, lost or set aside at the end: ${n(lines.at(-1)!.bad)}.`}>
        {bands.map((b) => (
          <g key={b.name}>
            <rect className="ss-spike" x={x(b.from)} y={M.top} width={x(b.to) - x(b.from)} height={Hc - M.top - M.bottom} />
            <text className="chart-ref-text" x={x(b.from)} y={M.top - 8}>
              {b.name}
            </text>
          </g>
        ))}
        {times.broken === null ? null : (
          <g>
            <path className="chart-ref" d={`M${x(times.broken)} ${M.top} V${Hc - M.bottom}`} />
            <text className="chart-ref-text" x={x(times.broken)} y={M.top - 8}>
              broken
            </text>
          </g>
        )}
        {Array.from({ length: top / step + 1 }, (_, i) => i * step).map((v) => (
          <g key={v}>
            <path className="chart-grid" d={`M${M.left} ${y(v)} H${W - M.right}`} />
            <text className="chart-tick" x={M.left - 8} y={y(v) + 4} textAnchor="end">
              {n(v)}
            </text>
          </g>
        ))}
        {Array.from({ length: Math.floor(end / 10) + 1 }, (_, i) => i * 10).map((t) => (
          <text key={t} className="chart-tick" x={x(t)} y={Hc - M.bottom + 17} textAnchor="middle">
            {t} s
          </text>
        ))}
        <clipPath id="mq-past">
          <rect x={0} y={0} width={clock === null ? W : x(clock)} height={Hc} />
        </clipPath>
        <g clipPath="url(#mq-past)">
          <path className="chart-line" d={line("bad")} />
          <path className="chart-line" data-series="1" d={line("waiting")} />
        </g>
        {clock === null ? null : <path className="playhead" d={`M${x(clock)} ${M.top} V${Hc - M.bottom}`} />}
        <rect
          className="chart-hit"
          x={M.left}
          y={M.top}
          width={W - M.left - M.right}
          height={Hc - M.top - M.bottom}
          onPointerMove={(e) => {
            const box = e.currentTarget.getBoundingClientRect();
            const i = Math.min(lines.length - 1, Math.max(0, Math.round(((e.clientX - box.left) / box.width) * (lines.length - 1))));
            tip.show(`${(i * ORDER_QUEUE.sample).toFixed(0)} s: ${n(lines[i]!.waiting)} waiting, ${n(lines[i]!.bad)} refused, lost or set aside`)(e);
          }}
          onPointerLeave={tip.hide}
        />
      </svg>
      {tip.node}
    </div>
  );
}

/* ── The life of one order ───────────────────────────────────────────── */

const ROWS = 5;

function StoryFigure({ result }: { result: OrderQueueResult }) {
  const tip = useTooltip();
  // The most telling orders come first: paid twice, then missing, then tried again, then the longest wait.
  const list = React.useMemo(() => {
    const count = new Map<number, number>();
    for (const r of result.runs) count.set(r.order, (count.get(r.order) ?? 0) + 1);
    const wait = (i: number) => (result.orders[i]!.settled ?? 999) - result.orders[i]!.at;
    const rank = (i: number) => {
      const o = result.orders[i]!;
      return o.charges > 1 ? 0 : o.fate !== "done" ? (o.broken ? 2 : 1) : (count.get(i) ?? 0) > 1 ? 3 : 4;
    };
    return [...result.orders.keys()].sort((a, b) => rank(a) - rank(b) || wait(b) - wait(a));
  }, [result]);
  const [pick, setPick] = React.useState<{ of: OrderQueueResult; k: number }>({ of: result, k: 0 });
  const k = pick.of === result ? pick.k : 0;
  const id = list[k]!;
  const order = result.orders[id]!;
  const all = React.useMemo(() => result.runs.filter((r) => r.order === id), [result, id]);
  const runs = all.slice(-ROWS);
  const from = all.length > ROWS ? runs[0]!.start : order.at;
  const to = Math.max(order.settled ?? 0, from + 1, ...runs.map((r) => r.end));
  const W = 760;
  const ROW = 26;
  const X = { left: 96, right: 480 };
  const x = (t: number) => X.left + ((t - from) / (to - from)) * (X.right - X.left);
  const fate = order.charges > 1 ? `paid ${order.charges} times` : { done: `done after ${secs((order.settled ?? 0) - order.at)}`, refused: "refused", lost: "lost", aside: "set aside", open: "still open" }[order.fate];
  const said = (r: OrderRun) => {
    const card = r.again ? "charged again" : r.charged !== null ? "charged" : order.charges > 0 && r.result === "done" ? "key known, no charge" : "not charged";
    return r.result === "failed" ? "the charge failed" : r.result === "cut" ? `${card}, then the crash` : `${card}, done`;
  };
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <div className="wire-nav mq-nav">
        <h2 className="viz-figure-title">
          One order up close: {fate}
          {order.broken ? " (broken)" : ""}
        </h2>
        <button type="button" className="try" aria-label="Previous order" onClick={() => setPick({ of: result, k: (k + list.length - 1) % list.length })}>
          ←
        </button>
        <button type="button" className="try" aria-label="Next order" onClick={() => setPick({ of: result, k: (k + 1) % list.length })}>
          →
        </button>
      </div>
      <ul className="viz-legend">
        <li data-mq="wait">waiting or hidden</li>
        <li data-key="weights">first try</li>
        <li data-key="kv">a later try</li>
        <li data-mq="bad">failed or cut off</li>
        <li data-mq="charge">card charged</li>
      </ul>
      <svg viewBox={`0 0 ${W} ${ROWS * ROW + 26}`} role="img" aria-label={`Order ${id + 1}, ${fate}. ${all.length} tries. ${runs.map((r) => `Worker ${r.worker + 1} from ${r.start.toFixed(1)} to ${r.end.toFixed(1)} s: ${said(r)}`).join(". ")}`}>
        {runs.length === 0 ? (
          <text className="ah-note" x={X.left} y={ROW}>
            No worker was free at {order.at.toFixed(1)} s, so nobody ever started on it.
          </text>
        ) : null}
        {runs.map((r, i) => {
          const y = ROW * (i + 0.5);
          const before = i ? runs[i - 1]!.end : from;
          const number = all.length - runs.length + i + 1;
          return (
            <g key={i} onPointerMove={tip.show(`Try ${number}: worker ${r.worker + 1}, ${r.start.toFixed(1)} to ${r.end.toFixed(1)} s, ${said(r)}`)} onPointerLeave={tip.hide}>
              <text className="ah-name" x={0} y={y + 4}>
                {`try ${number}`}
              </text>
              {r.start > before ? <path className="mq-wait" d={`M${x(before)} ${y} H${x(r.start)}`} /> : null}
              <rect className="mq-run" data-again={number > 1 ? "" : undefined} data-bad={r.result === "done" ? undefined : ""} x={x(r.start)} y={y - 7} width={Math.max(2, x(r.end) - x(r.start))} height={14} />
              {r.charged === null ? null : <path className="mq-charge" d={`M${x(r.charged)} ${y - 11} V${y + 11}`} />}
              <text className="ah-note" x={X.right + 16} y={y + 4}>
                worker {r.worker + 1}: {said(r)}
              </text>
              <rect className="chart-hit" x={0} y={y - ROW / 2} width={W} height={ROW} />
            </g>
          );
        })}
        <text className="chart-tick" x={X.left} y={ROWS * ROW + 18}>
          {from.toFixed(1)} s
        </text>
        <text className="chart-tick" x={X.right} y={ROWS * ROW + 18} textAnchor="end">
          {to.toFixed(1)} s
        </text>
      </svg>
      <p className="viz-axis-text">
        Order {k + 1} of {n(list.length)}, the most telling first.{all.length > ROWS ? ` It was tried ${n(all.length)} times; these are the last ${ROWS}.` : ""}
      </p>
      {tip.node}
    </div>
  );
}
