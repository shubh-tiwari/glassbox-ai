import * as React from "react";
import { BALANCER, faultTimes, meanWork, serversNeeded, simulateBalancer, type BalanceFault, type BalancePolicy, type BalancerDesign, type BalancerResult, type BalancerSample, type BalancerTraffic } from "@glassbox/inference-core";
import { Segmented, Slider } from "../components/controls";
import { Lesson, type LessonStep } from "../components/Lesson";
import { useTooltip } from "../components/Tooltip";
import { PlayerBar, pileUnit, usePlayer } from "../components/motion";
import { VisualizerPage } from "../components/VisualizerPage";
import { EXERCISES } from "../practice-files";
import { systemStage } from "../study/systems";
import { along } from "../study/journey";
import { go } from "../study/route";
import "./viz.css";

const STAGE = systemStage("load-balancer");
const BARE: BalancerDesign = { policy: "roundRobin", servers: 8, reportEvery: 0, healthChecks: false, retries: 0, retryBudget: false };
const TRAFFIC: BalancerTraffic = { perSecond: 240, fault: "all", victim: 2, seed: 1 };
const PLAY_SECONDS = 16;
const POLICY: Readonly<Record<BalancePolicy, string>> = { random: "Random", roundRobin: "In turn", least: "Least busy", two: "Better of two" };
const FAULTS: readonly { value: BalanceFault; label: string }[] = [
  { value: "none", label: "Nothing" },
  { value: "slow", label: "Slow server" },
  { value: "crash", label: "Crash" },
  { value: "spike", label: "Spike" },
  { value: "all", label: "Bad minute" },
];
const n = (x: number) => x.toLocaleString("en-US");
/** Never rounds a failure away: 99.99% stays below 100%. */
const pct = (x: number) => (x >= 1 ? "100%" : `${(Math.floor(x * 1000) / 10).toFixed(1)}%`);
const ms = (s: number) => (s < 1 ? `${Math.round(s * 1000)} ms` : `${s.toFixed(2)} s`);
const same = (a: object, b: object) => JSON.stringify(a) === JSON.stringify(b);
const inside = (span: readonly [number, number] | null, t: number) => span !== null && t >= span[0] && t < span[1];

/** Seconds until the last client has an answer or has given up. */
const runLength = (r: BalancerResult) => Math.ceil(r.attempts.reduce((last, a) => Math.max(last, a.end), BALANCER.duration + 0.5));

export function LoadBalancerPage({ tab }: { tab: string | null }) {
  const player = usePlayer(PLAY_SECONDS);
  const [design, setDesign] = React.useState<BalancerDesign>(BARE);
  const [traffic, setTraffic] = React.useState<BalancerTraffic>(TRAFFIC);
  // A changed setting shows its result at once; new trouble, new traffic and examples are played.
  const change = (patch: Partial<BalancerDesign>) => (player.finish(), setDesign((d) => ({ ...d, ...patch })));
  const press = (patch: Partial<BalancerTraffic>) => (setTraffic((t) => ({ ...t, ...patch })), patch.perSecond === undefined ? player.show(0, 1) : player.finish());
  const live = React.useDeferredValue(design);
  const liveTraffic = React.useDeferredValue(traffic);
  const result = React.useMemo(() => simulateBalancer(live, liveTraffic), [live, liveTraffic]);
  // The challenge always runs the same bad minute, whatever is on screen.
  const exam = React.useMemo(() => (same(liveTraffic, TRAFFIC) ? result : simulateBalancer(live, TRAFFIC)), [live, liveTraffic, result]);
  const end = React.useMemo(() => runLength(result), [result]);
  const clock = player.t < 1 ? player.t * end : null;
  const now = clock === null ? null : result.samples[Math.min(result.samples.length - 1, Math.floor(clock / BALANCER.sample))]!;
  const preset = (label: string, fault: BalanceFault, d: Partial<BalancerDesign>) => {
    const goal = { ...BARE, ...d };
    const load = { ...TRAFFIC, fault };
    return { label, run: () => (setDesign(goal), setTraffic(load), player.show(0, 1)), on: same(design, goal) && same(traffic, load) };
  };

  const goals = [
    { text: "99.8% get a good answer", now: pct(exam.goodShare), ok: exam.goodShare >= 0.998 },
    { text: "all but the slowest 1% within 0.7 s", now: ms(exam.p99), ok: exam.p99 <= 0.7 },
    { text: "at most 1.05 attempts per request", now: exam.amplification.toFixed(3), ok: exam.amplification <= 1.05 },
    { text: "at most 10 servers", now: String(live.servers), ok: live.servers <= 10 },
  ];

  const busy = liveTraffic.perSecond / result.capacity;
  const without = live.servers > 1 ? (busy * live.servers) / (live.servers - 1) : Infinity;
  const whole = (x: number) => (Number.isFinite(x) ? `${Math.round(x * 100)}%` : "–");

  const steps: LessonStep[] = [
    {
      title: "Which server gets the next request?",
      body: (
        <>
          <p>Eight servers share {TRAFFIC.perSecond} requests a second. Most take {BALANCER.light * 1000} ms of work, but one in ten takes {BALANCER.heavy * 1000} ms.</p>
          <p>
            <b>In turn</b> (round robin) gives everyone the same number of requests. That is not the same amount of work: a few heavy ones in a row still build a queue. <b>Least busy</b> looks at the queues first.
          </p>
        </>
      ),
      tries: [preset("Random", "none", { policy: "random" }), preset("In turn", "none", {}), preset("Least busy", "none", { policy: "least" })],
      watch: "The slowest 1% wait 829 ms with random picks, 755 ms in turn, and 550 ms with least busy. That is the time a heavy request takes on an idle server.",
    },
    {
      title: "One slow server",
      body: (
        <>
          <p>
            Server 3 becomes {BALANCER.slowFactor} times slower for 20 seconds. It still answers, so nothing reports an error. Real servers do this when a disk fails or a neighbour takes the CPU.
          </p>
          <p>In turn keeps sending it a full share. Its queue grows to hundreds, and clients give up after {BALANCER.timeout} s. Least busy sees the queue and goes around it.</p>
        </>
      ),
      tries: [preset("In turn", "slow", {}), preset("Least busy", "slow", { policy: "least" })],
      watch: "In turn loses almost one answer in ten, and the queue is still there long after the server has recovered. Least busy keeps 99.8%.",
    },
    {
      title: "A dead server looks idle",
      body: (
        <>
          <p>
            Now server 3 crashes and refuses every request at once. Its queue is always empty, so least busy <b>sends it more than anyone else</b>. The clever choice does worse than the simple one.
          </p>
          <p>
            <b>Health checks</b> fix that. A small probe goes to every server each second, and two failures in a row take it out. A <b>retry</b> on another server covers the seconds before that.
          </p>
        </>
      ),
      tries: [
        preset("In turn", "crash", {}),
        preset("Least busy", "crash", { policy: "least" }),
        preset("+ health checks", "crash", { policy: "least", healthChecks: true }),
        preset("+ one retry", "crash", { policy: "least", healthChecks: true, retries: 1 }),
      ],
      watch: "Good answers: 95.6% in turn, 75.2% with least busy, 98.6% with health checks, and 100% once a failed request gets a second chance.",
    },
    {
      title: "Old news is worse than no news",
      body: (
        <>
          <p>So far the balancer always knew every queue. With many balancers, each one works from reports that are a little old.</p>
          <p>
            For a whole second, everyone sees the same “least busy” server and <b>runs to it together</b>. Looking at two random servers and taking the better one avoids the crowd, because each request compares a different pair.
          </p>
        </>
      ),
      tries: [preset("Least, live", "none", { policy: "least" }), preset("Least, 1 s old", "none", { policy: "least", reportEvery: 1 }), preset("Two, 1 s old", "none", { policy: "two", reportEvery: 1 })],
      watch: "Nothing is broken here, and still least busy falls from 99.9% to 60.5%. The better of two holds 98.4% with the same old reports.",
    },
    {
      title: "Retries that never let go",
      body: (
        <>
          <p>
            Traffic rises to {BALANCER.spikeFactor} times normal for 6 seconds. Requests time out, and every one of them is sent again, up to three times. The servers also keep working on answers nobody waits for.
          </p>
          <p>
            So the spike ends, and <b>the outage does not</b>. A retry budget allows about one retry for every ten requests. One spare server avoids the trouble altogether.
          </p>
        </>
      ),
      tries: [
        preset("No retries", "spike", { policy: "two" }),
        preset("3 retries", "spike", { policy: "two", retries: 3 }),
        preset("+ budget", "spike", { policy: "two", retries: 3, retryBudget: true }),
        preset("+ 1 server instead", "spike", { policy: "two", retries: 3, servers: 9 }),
      ],
      watch: "Good answers: 96.8% without retries, 33.8% with three, 72.8% with a budget, and 100% with nine servers.",
    },
  ];

  return (
    <VisualizerPage
      route="load-balancer"
      tab={tab}
      name="Load balancer"
      title="Spread the work, even when servers fail."
      lede="A minute of requests meets a slow server, a crash and a spike. Choose how to spread them, and see which clever ideas make it worse."
      code={{
        title: "A load balancer in parts, in plain Python",
        body: (
          <>
            <code>pick_least</code> and <code>pick_two</code> choose a server, <code>HealthChecker</code> notices dead ones, <code>RetryBudget</code> and <code>call</code> try again without making things worse, and{" "}
            <code>servers_needed</code> sizes the fleet. This is the reference answer to the exercise in the Practice tab, so try that first if you want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.loadBalancer}
      questions={STAGE.questions}
      compute={STAGE.compute}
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
              <Slider label="Requests per second" value={traffic.perSecond} min={40} max={400} step={20} onChange={(perSecond) => press({ perSecond })} />
              <Slider label="Servers" value={design.servers} min={4} max={12} onChange={(servers) => change({ servers })} />
              <div className="ctl" role="group" aria-label="Send each request to">
                <div className="ctl-head">
                  <span>Send each request to</span>
                </div>
                <div className="tries">
                  {(Object.keys(POLICY) as BalancePolicy[]).map((policy) => (
                    <button key={policy} type="button" className="try" aria-pressed={design.policy === policy} onClick={() => change({ policy })}>
                      {POLICY[policy]}
                    </button>
                  ))}
                </div>
              </div>
              <Segmented
                label="Queue lengths are"
                value={design.reportEvery}
                options={[
                  { value: 0, label: "Live" },
                  { value: 0.25, label: "¼ s old" },
                  { value: 1, label: "1 s old" },
                ].map((o) => ({ ...o, disabled: design.policy === "random" || design.policy === "roundRobin", title: "Only least busy and better of two look at queues" }))}
                onChange={(reportEvery) => change({ reportEvery })}
              />
              <Slider label="Retries" value={design.retries} min={0} max={3} display={design.retries ? `up to ${design.retries}` : "none"} onChange={(retries) => change({ retries })} />
              <div className="tries">
                <button type="button" className="try" aria-pressed={design.healthChecks} onClick={() => change({ healthChecks: !design.healthChecks })}>
                  Health checks
                </button>
                <button type="button" className="try" aria-pressed={design.retryBudget} disabled={design.retries === 0} onClick={() => change({ retryBudget: !design.retryBudget })}>
                  Retry budget
                </button>
              </div>
              <div className="tries">
                <button type="button" className="try" onClick={() => press({ seed: traffic.seed + 1 })}>
                  New traffic
                </button>
                <button type="button" className="try" onClick={() => (setDesign(BARE), setTraffic(TRAFFIC), player.show(0, 1))}>
                  Reset
                </button>
              </div>
            </aside>

            <section className="viz-main" aria-label="The servers under load">
              <PlayerBar player={player} label="Send the traffic">
                <b>{Math.floor(clock ?? end)} s</b> of {end} s ·{" "}
                {now === null ? (
                  <>
                    <b>{n(result.requests - result.good)}</b> of {n(result.requests)} requests got no good answer
                  </>
                ) : (
                  <>
                    <b>{n(now.good)}</b> good answers, <b>{n(now.failed)}</b> failed
                  </>
                )}
              </PlayerBar>
              <Diagram design={live} traffic={liveTraffic} result={result} now={now} clock={clock} speed={end / PLAY_SECONDS} onVictim={(victim) => press({ victim })} />
              <RateChart result={result} traffic={liveTraffic} end={end} clock={clock} />
              <dl className="viz-stats">
                <div data-status={result.goodShare < 0.95 ? "bad" : undefined}>
                  <dt>Good answers</dt>
                  <dd>
                    {pct(result.goodShare)}
                    <small>{n(result.requests - result.good)} requests failed</small>
                  </dd>
                </div>
                <div>
                  <dt>Slowest 1%</dt>
                  <dd>
                    {ms(result.p99)}
                    <small>or more; half take under {ms(result.median)}</small>
                  </dd>
                </div>
                <div>
                  <dt>Attempts per request</dt>
                  <dd>
                    {result.amplification.toFixed(2)}
                    <small>{n(result.attempts.length - result.requests)} retries</small>
                  </dd>
                </div>
                <div data-status={busy >= 1 ? "bad" : undefined}>
                  <dt>Servers busy</dt>
                  <dd>
                    {whole(busy)}
                    <small>on paper, when all is well</small>
                  </dd>
                </div>
              </dl>
            </section>

            {learning ? <Lesson label="Lesson: the load balancer" steps={steps} onClose={() => go("load-balancer")} /> : null}
          </div>
          <div className="below">
            <section className="panel" aria-labelledby="lb-goals">
              <h2 id="lb-goals">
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
              <p className="viz-axis-text">Your design is always tested on the bad minute at {TRAFFIC.perSecond} requests a second, whatever is playing above. Then make the queue lengths ¼ s old: what does it cost to pass again?</p>
            </section>
            <section className="panel" aria-labelledby="lb-paper">
              <h2 id="lb-paper">
                Size it on paper <span className="tag">calculated</span>
              </h2>
              <dl className="viz-facts">
                <dt>in progress</dt>
                <dd>
                  {liveTraffic.perSecond} per second × {meanWork().toFixed(1)} s each = <b>{(liveTraffic.perSecond * meanWork()).toFixed(0)} requests</b> at any moment
                </dd>
                <dt>room</dt>
                <dd>
                  {live.servers} servers × {BALANCER.slots} at once = {live.servers * BALANCER.slots}, so they are {whole(busy)} busy
                </dd>
                <dt>one down</dt>
                <dd>{whole(without)} busy</dd>
                <dt>in a spike</dt>
                <dd>{whole(busy * BALANCER.spikeFactor)} busy. Above 100% the queues grow for as long as it lasts</dd>
                <dt>buy</dt>
                <dd>
                  <b>{serversNeeded(liveTraffic.perSecond, meanWork(), BALANCER.slots, 0.75, 1)} servers</b> to stay under 75% busy with one down
                </dd>
                <dt>assumed</dt>
                <dd>All times and rates are round numbers, not measurements. Clients give up after {BALANCER.timeout} s, and a server does not notice when they do.</dd>
              </dl>
            </section>
          </div>
        </>
      )}
    </VisualizerPage>
  );
}

/* ── Clients, balancer and a row for every server ────────────────────── */

const HEIGHT = 350;
const MIDDLE = HEIGHT / 2;
/** Squares for the requests that wait at one server. */
const QUEUE = { columns: 14, rows: 2, pitch: 8 };

function Diagram({ design, traffic, result, now, clock, speed, onVictim }: { design: BalancerDesign; traffic: BalancerTraffic; result: BalancerResult; now: BalancerSample | null; clock: number | null; speed: number; onVictim: (server: number) => void }) {
  const times = faultTimes(traffic.fault);
  const victim = Math.min(traffic.victim, design.servers - 1);
  const slow = clock !== null && inside(times.slow, clock);
  const down = clock !== null && inside(times.crash, clock);
  const spike = clock !== null && inside(times.spike, clock);
  const row = HEIGHT / design.servers;
  const height = Math.min(36, row - 5);
  const middle = (i: number) => row * (i + 0.5);
  const peaks = React.useMemo(() => result.sent.map((_, i) => result.samples.reduce((most, s) => Math.max(most, s.loads[i]! - BALANCER.slots), 0)), [result]);
  const unit = pileUnit(Math.max(...peaks), QUEUE.columns * QUEUE.rows);
  // One dot for every 13th request, travelling for about a second on screen. 13 shares no factor with
  // any number of servers here, so taking turns still shows dots on every line.
  const TRIP = 0.9 * speed;
  const dots =
    clock === null
      ? []
      : result.attempts.flatMap((a, i) => {
          const f = (clock - a.start) / TRIP;
          if (a.request % 13 !== 0 || f < 0 || f > 1) return [];
          return [{ i, retry: a.retry, at: along([[112, MIDDLE], [190, MIDDLE], [330, MIDDLE], [440, middle(a.server)]], f) }];
        });
  const looks = design.policy === "least" || design.policy === "two";
  const notes = [looks ? (design.reportEvery ? `sees queues ${design.reportEvery === 1 ? "1" : "¼"} s late` : "sees queues live") : "does not see queues", design.healthChecks ? "probes every second" : "no health checks"];
  return (
    <div className="viz-figure">
      <h2 className="viz-figure-title">
        The servers under load <span className="tag">simulated</span>
      </h2>
      <svg viewBox={`-2 -2 766 ${HEIGHT + 4}`} role="group" aria-label={`${design.servers} servers. Requests go to: ${POLICY[design.policy]}. ${result.sent.map((sent, i) => `Server ${i + 1}: ${n(sent)} requests, up to ${n(peaks[i]!)} waiting`).join(". ")}.`}>
        <path className="ah-wire" d={`M112 ${MIDDLE} H190`} />
        {result.sent.map((_, i) => (
          <path key={i} className="ah-wire" data-off={now && !now.inRotation[i] ? "" : undefined} d={`M330 ${MIDDLE} L440 ${middle(i)}`} />
        ))}
        {dots.map((d) => (
          <circle key={d.i} className="lane-dot" data-small={d.retry ? "" : undefined} cx={d.at[0]} cy={d.at[1]} r={3.5} />
        ))}
        <g className="ah-part">
          <rect x={0} y={MIDDLE - 46} width={112} height={92} />
          <text className="ah-name" x={12} y={MIDDLE - 19}>
            Clients
          </text>
          <text className="ah-value" x={12} y={MIDDLE + 5}>
            {Math.round(traffic.perSecond * (spike ? BALANCER.spikeFactor : 1))}
          </text>
          <text className="ah-note" x={12} y={MIDDLE + 26}>
            {spike ? "a second: spike" : "a second"}
          </text>
        </g>
        <g className="ah-part">
          <rect x={190} y={MIDDLE - 46} width={140} height={92} />
          <text className="ah-name" x={202} y={MIDDLE - 23}>
            Load balancer
          </text>
          <text className="ah-value" x={202} y={MIDDLE}>
            {POLICY[design.policy]}
          </text>
          {notes.map((note, i) => (
            <text key={note} className="ah-note" x={202} y={MIDDLE + 20 + i * 17}>
              {note}
            </text>
          ))}
        </g>
        {result.sent.map((sent, i) => {
          const load = now ? now.loads[i]! : 0;
          const waiting = now ? Math.max(0, load - BALANCER.slots) : peaks[i]!;
          const dead = down && i === victim;
          const out = now !== null && !now.inRotation[i];
          const y = middle(i);
          const state = dead ? "down" : slow && i === victim ? `${BALANCER.slowFactor}× slower` : now ? (waiting ? `${n(waiting)} waiting` : "") : `${n(sent)} sent`;
          return (
            <g
              key={i}
              className="ah-part"
              data-bad={dead || (slow && i === victim) ? "" : undefined}
              data-off={out ? "" : undefined}
              role="button"
              tabIndex={0}
              aria-pressed={i === victim}
              aria-label={`Server ${i + 1}: ${n(sent)} requests sent, up to ${n(peaks[i]!)} waiting. Make this the one in trouble`}
              onClick={() => onVictim(i)}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  onVictim(i);
                }
              }}
            >
              <rect x={440} y={y - height / 2} width={320} height={height} />
              <text className="ah-name" x={452} y={y + 4}>
                {i + 1}
              </text>
              <g>
                {Array.from({ length: BALANCER.slots }, (_, k) => (
                  <rect key={k} className={k < load ? "gpu-fill" : "gpu-cell"} x={476 + k * 16} y={y - 6} width={12} height={12} />
                ))}
              </g>
              <g className="pile" data-bad={waiting > 4 * BALANCER.slots ? "" : undefined}>
                {Array.from({ length: Math.min(QUEUE.columns * QUEUE.rows, Math.ceil(waiting / unit)) }, (_, k) => (
                  <rect key={k} x={548 + Math.floor(k / QUEUE.rows) * QUEUE.pitch} y={y - 7 + (k % QUEUE.rows) * QUEUE.pitch} width={QUEUE.pitch - 2} height={QUEUE.pitch - 2} />
                ))}
              </g>
              <text className={dead ? "ah-harm" : "ah-note"} data-bad={dead ? "" : undefined} x={750} y={y + 4} textAnchor="end">
                {state}
              </text>
            </g>
          );
        })}
      </svg>
      <p className="viz-axis-text" data-steady="">
        Blue squares are requests being worked on, {BALANCER.slots} at once. A small square is {unit === 1 ? "1 request" : `${unit} requests`} waiting{now ? "" : ", at the worst moment"}. Orange dots are retries. Click a server to make it the one that fails.
      </p>
    </div>
  );
}

/* ── What goes in and what comes out, second by second ───────────────── */

function RateChart({ result, traffic, end, clock }: { result: BalancerResult; traffic: BalancerTraffic; end: number; clock: number | null }) {
  const tip = useTooltip();
  const W = 760;
  const H = 200;
  const M = { left: 46, right: 20, top: 22, bottom: 34 };
  const perSecond = Math.round(1 / BALANCER.sample);
  const bins = React.useMemo(() => {
    const at = (second: number) => result.samples[Math.min(result.samples.length - 1, second * perSecond)]!;
    return Array.from({ length: end }, (_, s) => ({ sent: at(s + 1).attempts - at(s).attempts, good: at(s + 1).good - at(s).good }));
  }, [result, end, perSecond]);
  const peak = Math.max(result.capacity, ...bins.map((b) => Math.max(b.sent, b.good)));
  const step = [50, 100, 200, 500, 1000, 2000].find((v) => peak / v <= 4) ?? 5000;
  const top = Math.ceil(peak / step) * step;
  const x = (t: number) => M.left + (t / end) * (W - M.left - M.right);
  const y = (v: number) => H - M.bottom - (v / top) * (H - M.top - M.bottom);
  const line = (key: "sent" | "good") => bins.map((b, s) => `${s ? "L" : "M"}${x(s + 0.5).toFixed(1)} ${y(b[key]).toFixed(1)}`).join(" ");
  const times = faultTimes(traffic.fault);
  const bands = [
    { span: times.slow, name: "slow server" },
    { span: times.crash, name: "crash" },
    { span: times.spike, name: "spike" },
  ].flatMap((b) => (b.span ? [{ name: b.name, from: b.span[0], to: b.span[1] }] : []));
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">Requests in, good answers out</h2>
      <ul className="viz-legend">
        <li data-key="kv">sent to servers each second, with retries</li>
        <li data-key="weights">good answers each second</li>
      </ul>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Requests sent and good answers each second. ${n(result.good)} good answers to ${n(result.requests)} requests, with ${n(result.attempts.length)} attempts.`}>
        {bands.map((b) => (
          <g key={b.name}>
            <rect className="ss-spike" x={x(b.from)} y={M.top} width={x(b.to) - x(b.from)} height={H - M.top - M.bottom} />
            <text className="chart-ref-text" x={x(b.from)} y={M.top - 7}>
              {b.name}
            </text>
          </g>
        ))}
        {Array.from({ length: top / step + 1 }, (_, i) => i * step).map((v) => (
          <g key={v}>
            <path className="chart-grid" d={`M${M.left} ${y(v)} H${W - M.right}`} />
            <text className="chart-tick" x={M.left - 8} y={y(v) + 4} textAnchor="end">
              {n(v)}
            </text>
          </g>
        ))}
        {Array.from({ length: Math.floor(end / 10) + 1 }, (_, i) => i * 10).map((t) => (
          <text key={t} className="chart-tick" x={x(t)} y={H - M.bottom + 17} textAnchor="middle">
            {t} s
          </text>
        ))}
        <path className="chart-ref" d={`M${M.left} ${y(result.capacity)} H${W - M.right}`} />
        <text className="chart-ref-text" x={M.left + 5} y={y(result.capacity) - 5}>
          most they can do
        </text>
        <clipPath id="lb-past">
          <rect x={0} y={0} width={clock === null ? W : x(clock)} height={H} />
        </clipPath>
        <g clipPath="url(#lb-past)">
          <path className="chart-line" d={line("sent")} />
          <path className="chart-line" data-series="1" d={line("good")} />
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
            const s = Math.min(bins.length - 1, Math.max(0, Math.floor(((e.clientX - box.left) / box.width) * end)));
            tip.show(`${s} to ${s + 1} s: ${n(bins[s]!.sent)} sent to servers, ${n(bins[s]!.good)} good answers`)(e);
          }}
          onPointerLeave={tip.hide}
        />
      </svg>
      {tip.node}
    </div>
  );
}
