import * as React from "react";
import {
  busiestSpan, GATE, GATE_USERS, gateLimit, gateRule, gateSummary, roomAt, runGate,
  type GateClient, type GateDesign, type GateMethod, type GateRun, type GateStore, type GateTraffic, type GateUser,
} from "@glassbox/inference-core";
import { Segmented, Slider } from "../components/controls";
import { Lesson, type LessonStep } from "../components/Lesson";
import { useTooltip } from "../components/Tooltip";
import { Pile, PlayerBar, pileUnit, usePlayer } from "../components/motion";
import { VisualizerPage } from "../components/VisualizerPage";
import { EXERCISES } from "../practice-files";
import { RATE_LIMIT_STAGE } from "../study/rate-limit";
import { go } from "../study/route";
import "./viz.css";
import "./rate-limit.css";

const METHODS: Readonly<Record<GateMethod, string>> = { none: "Off", fixed: "Fixed", sliding: "Sliding", bucket: "Bucket" };
const STORES: Readonly<Record<GateStore, string>> = { alone: "At each gate", race: "Read, write", atomic: "One step" };
const CLIENTS: Readonly<Record<GateClient, string>> = { quit: "Quit", atOnce: "At once", told: "As told", jitter: "+ random" };
const NAMES: Readonly<Record<GateUser, string>> = { ana: "Ana", ben: "Ben", cleo: "Cleo", huge: "Huge prompts", script: "Script" };
const HABITS: Readonly<Record<GateUser, string>> = { ana: "2 a second", ben: "2 a second", cleo: "10 at once, sometimes", huge: "2 big ones a second", script: "48 a second" };
const KIND = (user: GateUser) => (user === "script" ? "script" : user === "huge" ? "huge" : "honest");

const OPEN: GateDesign = { method: "fixed", rate: 4, burst: 5, shared: true, byWork: false, gates: 1, store: "alone", client: "atOnce" };
const TRAFFIC: GateTraffic = { huge: false, script: true };
const ALL: GateTraffic = { huge: true, script: true };
const SEED = 1;
/** Everybody has an answer or has given up by then. */
const END = 20;
const equal = <T extends object>(a: T, b: T) => (Object.keys(a) as (keyof T)[]).every((k) => a[k] === b[k]);
const one = (x: number) => x.toFixed(1);
const secs = (x: number | null) => (x === null ? "never" : x < 1 ? `${Math.round(x * 1000)} ms` : `${x.toFixed(2)} s`);

export function RateLimitPage({ tab }: { tab: string | null }) {
  const player = usePlayer(18);
  const [design, setDesign] = React.useState<GateDesign>(OPEN);
  const [traffic, setTraffic] = React.useState<GateTraffic>(TRAFFIC);
  const [seed, setSeed] = React.useState(SEED);
  const [user, setUser] = React.useState<GateUser>("script");
  const change = (patch: Partial<GateDesign>) => (player.finish(), setDesign((d) => ({ ...d, ...patch })));
  const run = React.useMemo(() => runGate(design, traffic, seed), [design, traffic, seed]);
  const end = React.useMemo(() => gateSummary(run), [run]);
  const test = React.useMemo(() => gateSummary(runGate(design, ALL, SEED)), [design]);
  const t = player.t * END;
  const over = player.t >= 1;
  const rule = gateRule(design);
  const present = GATE_USERS.filter((u) => (u === "huge" ? traffic.huge : u === "script" ? traffic.script : true));
  const followed = present.includes(user) ? user : "cleo";

  const soFar = React.useMemo(() => {
    let [yes, no] = [0, 0];
    for (const x of run.tries) if (x.decided <= t) x.ok ? yes++ : no++;
    return { yes, no };
  }, [run, t]);

  const preset = (label: string, d: Partial<GateDesign>, w: Partial<GateTraffic> = {}, follow: GateUser = "script") => {
    const [goal, with_] = [{ ...OPEN, shared: false, client: "told" as const, ...d }, { ...TRAFFIC, ...w }];
    return { label, run: () => (setDesign(goal), setTraffic(with_), setSeed(SEED), setUser(follow), player.show(0, 1)), on: equal(design, goal) && equal(traffic, with_) && seed === SEED };
  };

  const goals = [
    { text: `Ana, Ben and Cleo all get an answer within ${GATE.patience} s`, now: `${test.served} of ${test.honest}`, ok: test.served === test.honest },
    { text: "all but their slowest 1% within 1 s", now: secs(test.slowest), ok: test.slowest !== null && test.slowest <= 1 },
    { text: "script and huge prompts get at most 5 units of work a second each", now: `${one(test.script)} and ${one(test.huge)}`, ok: test.script <= 5 && test.huge <= 5 },
    { text: "4 gates, so that one may fail", now: String(design.gates), ok: design.gates === 4 },
  ];

  const steps: LessonStep[] = [
    {
      title: "One script, and everyone waits",
      body: (
        <>
          <p>Three people use an API. Then a script with a bug sends 48 requests a second. The server can do 24.</p>
          <p>
            It serves whoever comes first, and that is nearly always the script. A <b>rate limit</b> in front of the server says no early, to the one who asks too much. Saying no is much cheaper than doing the work.
          </p>
        </>
      ),
      tries: [preset("Calm day", { method: "none" }, { script: false }, "cleo"), preset("With the script", { method: "none" }), preset("4 a second each", { method: "bucket", burst: 10 })],
      watch: "Without a limit, 30 of 94 honest requests get no answer within 3 s. With one, all 94 do, and the script gets 4.9 a second instead of 48.",
    },
    {
      title: "Three ways to count",
      body: (
        <>
          <p>
            A <b>fixed window</b> starts again at zero every 4 seconds. Someone can use up one window at its end and the next at its start.
          </p>
          <p>
            A <b>sliding window</b> always looks back exactly 4 seconds. A <b>token bucket</b> fills by 4 tokens a second, and each request takes one. Its size says how large a burst may be, apart from the rate.
          </p>
        </>
      ),
      tries: [preset("Fixed window", {}), preset("Sliding window", { method: "sliding" }), preset("Bucket of 10", { method: "bucket", burst: 10 })],
      watch: "The limit is 16 in 4 seconds. The fixed window lets 32 of the script through around second 4. The sliding one never more than 16. The bucket allows 25: a full bucket, and what drips in.",
    },
    {
      title: "Count the right thing",
      body: (
        <>
          <p>
            One count for <b>everyone</b> protects the server, but the script uses it up and the others are refused.
          </p>
          <p>
            And requests are not equal. A huge prompt can cost 8 times as much as a small one. So count the <b>work</b>: reserve the most a request may use, and give back the rest when it is done. Limits on tokens for language models work like this.
          </p>
        </>
      ),
      tries: [
        preset("One for everyone", { method: "sliding", shared: true, client: "quit" }, {}, "cleo"),
        preset("Huge, by request", { method: "bucket", burst: 10 }, { huge: true }, "huge"),
        preset("Huge, by work", { method: "bucket", burst: 10, byWork: true }, { huge: true }, "huge"),
      ],
      watch: "With one count for everyone, only 49 of 94 honest requests are served. Counted by request, the huge prompts take 11.1 of the server's 24 units a second. Counted by work it is 4.9.",
    },
    {
      title: "Four gates, one count",
      body: (
        <>
          <p>One gate can fail, so you run four. If each counts alone, a user gets four times the limit.</p>
          <p>
            A shared store fixes that, but not if a gate <b>reads</b> the count, decides, and then <b>writes</b> it back. Requests that arrive together all read the same old number. The check and the change must be <b>one step</b> inside the store.
          </p>
        </>
      ),
      tries: [
        preset("Each on its own", { method: "bucket", burst: 10, gates: 4 }),
        preset("Read, then write", { method: "bucket", burst: 10, gates: 4, store: "race" }),
        preset("One step", { method: "bucket", burst: 10, gates: 4, store: "atomic" }),
      ],
      watch: "Alone, the four gates let 19.6 a second of the script through. Read, then write: all 48, as if there were no limit. In one step it is 4.9 again, and each request waits 10 ms longer.",
    },
    {
      title: "Say no politely",
      body: (
        <>
          <p>
            Cleo sends 10 requests at once, honestly. With a small bucket most are refused. The answer is <b>429, too many requests</b>, and it should say when to come back: <b>Retry-After</b>.
          </p>
          <p>If a client ignores that, it knocks again and again for nothing. If all come back at the same moment, only one gets in. A little random extra wait spreads them out.</p>
        </>
      ),
      tries: [
        preset("At once", { method: "bucket", rate: 3, burst: 5, client: "atOnce" }, {}, "cleo"),
        preset("As told", { method: "bucket", rate: 3, burst: 5 }, {}, "cleo"),
        preset("Told, plus random", { method: "bucket", rate: 3, burst: 5, client: "jitter" }, {}, "cleo"),
      ],
      watch: "Every honest request is served each time. But at once takes 4.0 knocks on average, as told 1.5, and with the random wait 1.3. The price: the slowest 1% then wait 2.3 s instead of 1.6 s.",
    },
  ];

  const limit = rule ? gateLimit(rule) : null;
  return (
    <VisualizerPage
      route="rate-limiting"
      tab={tab}
      name="Rate limiting"
      title="Say no to one, so all can work."
      lede="A script floods an API that others need. Choose how to count, what to count and where, and keep the honest ones served."
      code={{
        title: "Windows, a token bucket and a fair client, in Python",
        body: (
          <>
            <code>FixedWindow</code>, <code>SlidingWindow</code> and <code>TokenBucket</code> count in three ways, <code>Budget</code> reserves work and gives back the rest, and <code>call</code> is a client that listens to Retry-After. This is the
            reference answer to the exercise in the Practice tab, so try that first if you want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.rateLimiting}
      questions={RATE_LIMIT_STAGE.questions}
      compute={RATE_LIMIT_STAGE.compute}
    >
      {(learning) => (
        <>
          <div className="lab" data-learning={learning ? "" : undefined}>
            <aside className="panel controls" aria-label="The limit">
              <div className="ctl" role="group" aria-label="Who else calls">
                <div className="ctl-head">
                  <span>Who else calls</span>
                </div>
                <div className="tries">
                  {(["script", "huge"] as const).map((k) => (
                    <button key={k} type="button" className="try" aria-pressed={traffic[k]} onClick={() => (player.finish(), setTraffic((w) => ({ ...w, [k]: !w[k] })))}>
                      {k === "script" ? "A script" : "Huge prompts"}
                    </button>
                  ))}
                </div>
              </div>
              <Segmented label="Count with" value={design.method} options={(Object.keys(METHODS) as GateMethod[]).map((value) => ({ value, label: METHODS[value] }))} onChange={(method) => change({ method })} />
              <Slider label="Allowed per second" value={design.rate} min={1} max={8} onChange={(rate) => change({ rate })} hint={design.method === "bucket" || !rule ? undefined : `${design.rate * GATE.window} in ${GATE.window} seconds.`} />
              <Slider label="Bucket size" value={design.burst} min={1} max={20} onChange={(burst) => change({ burst })} hint="Only for the bucket." />
              <Segmented label="One limit for" value={design.shared ? 1 : 0} options={[{ value: 0, label: "each user" }, { value: 1, label: "everyone", title: "One count with room for five users" }]} onChange={(v) => change({ shared: v === 1 })} />
              <Segmented label="Count" value={design.byWork ? 1 : 0} options={[{ value: 0, label: "requests" }, { value: 1, label: "work" }]} onChange={(v) => change({ byWork: v === 1 })} />
              <Segmented label="Gates" value={design.gates} options={[1, 4].map((value) => ({ value, label: String(value) }))} onChange={(gates) => change({ gates })} />
              <Segmented
                label="Counts are kept"
                value={design.store}
                options={(Object.keys(STORES) as GateStore[]).map((value) => ({ value, label: STORES[value], disabled: design.gates === 1, title: { alone: "Every gate counts what it sees itself", race: "A shared store: read, decide, then write", atomic: "A shared store checks and counts in one step" }[value] }))}
                onChange={(store) => change({ store })}
              />
              <Segmented label="After a no, try again" value={design.client} options={(Object.keys(CLIENTS) as GateClient[]).map((value) => ({ value, label: CLIENTS[value] }))} onChange={(client) => change({ client })} />
              <div className="tries">
                <button type="button" className="try" onClick={() => (setSeed((s) => s + 1), player.show(0, 1))}>
                  New requests
                </button>
                <button type="button" className="try" onClick={() => (setDesign(OPEN), setTraffic(TRAFFIC), setSeed(SEED), setUser("script"), player.show(0, 1))}>
                  Reset
                </button>
              </div>
            </aside>

            <section className="viz-main" aria-label="Requests on their way to the server">
              <PlayerBar player={player} label="Requests">
                <b>{one(t)} s</b> of {END} s · <b>{soFar.yes}</b> let in, <b>{soFar.no}</b> refused
              </PlayerBar>
              <GateFigure run={run} t={t} over={over} present={present} user={followed} onUser={setUser} />
              <CountFigure run={run} t={t} user={followed} limit={limit} />
              <dl className="viz-stats">
                <div data-status={end.served < end.honest ? "bad" : undefined}>
                  <dt>Honest, answered</dt>
                  <dd>
                    {end.served} of {end.honest}
                    <small>within {GATE.patience} s, tries included</small>
                  </dd>
                </div>
                <div data-status={end.slowest === null || end.slowest > 1 ? "bad" : undefined}>
                  <dt>Their slowest 1%</dt>
                  <dd>
                    {secs(end.slowest)}
                    <small>half take under {secs(end.typical)}</small>
                  </dd>
                </div>
                <div data-status={traffic.script && end.script > 5 ? "bad" : undefined}>
                  <dt>{traffic.huge ? "Script · huge prompts" : "Script gets"}</dt>
                  <dd>
                    {traffic.script ? one(end.script) : "—"}
                    {traffic.huge ? ` · ${one(end.huge)}` : ""}
                    <small>units of work a second</small>
                  </dd>
                </div>
                <div data-status={end.tries > 2 ? "bad" : undefined}>
                  <dt>Knocks per request</dt>
                  <dd>
                    {end.tries.toFixed(2)}
                    <small>of the honest ones</small>
                  </dd>
                </div>
              </dl>
              <LoadFigure run={run} t={t} />
            </section>

            {learning ? <Lesson label="Lesson: rate limiting" steps={steps} onClose={() => go("rate-limiting")} /> : null}
          </div>
          <div className="below">
            <section className="panel" aria-labelledby="rate-goals">
              <h2 id="rate-goals">
                Fair to everyone: {goals.filter((g) => g.ok).length} of {goals.length} goals met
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
              <p className="viz-axis-text">Your limit is always tested with the script and the huge prompts, whatever is playing above. Once it passes, find the smallest bucket that still does.</p>
            </section>
            <section className="panel" aria-labelledby="rate-paper">
              <h2 id="rate-paper">
                Size it on paper <span className="tag">calculated</span>
              </h2>
              <dl className="viz-facts">
                <dt>window</dt>
                <dd>
                  {design.rate} a second × {GATE.window} s = {design.rate * GATE.window} per window. Around a border of fixed windows up to <b>{2 * design.rate * GATE.window}</b> can pass
                </dd>
                <dt>bucket</dt>
                <dd>
                  In any {GATE.window} s at most {design.burst} + {GATE.window} × {design.rate} = <b>{design.burst + GATE.window * design.rate}</b>
                </dd>
                <dt>all at once</dt>
                <dd>
                  5 users × {design.rate} = {5 * design.rate} a second, and the server does {GATE.capacity}. {5 * design.rate > GATE.capacity ? <b>Too much, if all use their limit</b> : "That fits, if you count work"}
                </dd>
                <dt>4 gates</dt>
                <dd>
                  Counting alone, they allow 4 × {design.rate} = <b>{4 * design.rate}</b> a second per user
                </dd>
                <dt>memory</dt>
                <dd>Fixed window or bucket: 2 numbers per user. Sliding window: one time for each request it let in</dd>
                <dt>assumed</dt>
                <dd>
                  A small request is 1 unit of work, a huge one 3 to 8, a refusal {GATE.refuse}. The shared store is {GATE.trip * 1000} ms away, there and back
                </dd>
              </dl>
            </section>
          </div>
        </>
      )}
    </VisualizerPage>
  );
}

const button = (run: () => void) => ({
  role: "button",
  tabIndex: 0,
  onClick: run,
  onKeyDown: (e: React.KeyboardEvent) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      run();
    }
  },
});

/* ── Users, gates and the server ─────────────────────────────────────── */

const ROW = 62;
const [LANE, GATE_X, GATE_W, OUT, SERVER] = [150, 300, 190, 500, 612];
/** The one count for everyone. */
const [TANK, TANK_W] = [420, 70];
/** Seconds a dot needs to the gate, and on to the server. Only for the picture. */
const [WALK, WALK_ON, FALL] = [0.7, 0.45, 0.5];

function GateFigure({ run, t, over, present, user, onUser }: { run: GateRun; t: number; over: boolean; present: readonly GateUser[]; user: GateUser; onUser: (u: GateUser) => void }) {
  const tip = useTooltip();
  const { design } = run;
  const rule = gateRule(design);
  const limit = rule ? gateLimit(rule) : 0;
  const tracks = design.store === "alone" ? design.gates : 1;
  const row = (u: GateUser) => present.indexOf(u) * ROW;
  const H = GATE_USERS.length * ROW;
  const shownH = present.length * ROW;

  const totals = React.useMemo(() => {
    const all = Object.fromEntries(GATE_USERS.map((u) => [u, { yes: [] as number[], no: [] as number[] }])) as Record<GateUser, { yes: number[]; no: number[] }>;
    for (const x of run.tries) (x.ok ? all[x.user].yes : all[x.user].no).push(x.decided);
    return all;
  }, [run]);
  // Units of work in line at the server, and the longest it ever was.
  const waiting = React.useMemo(() => {
    const spans = run.outcomes.flatMap((o) => (o.passed === null ? [] : [{ from: o.passed, to: o.start ?? o.request.t + GATE.patience, n: o.request.work }]));
    const at = (x: number) => spans.reduce((s, w) => s + (w.from <= x && w.to > x ? w.n : 0), 0);
    return { at, most: Math.max(...Array.from({ length: END * 10 + 1 }, (_, i) => at(i / 10))) };
  }, [run]);
  // A refused client that tries again waits in front of the gate: from when, and does it come back?
  const again = React.useMemo(() => {
    const last = new Map<number, number>();
    const from = run.tries.map(() => null as number | null);
    const back = run.tries.map(() => false);
    run.tries.forEach((x, i) => {
      const before = last.get(x.id);
      if (before !== undefined) (from[i] = run.tries[before]!.decided), (back[before] = true);
      last.set(x.id, i);
    });
    return { from, back };
  }, [run]);
  const line = over ? waiting.most : waiting.at(t);
  const unit = pileUnit(waiting.most, 16 * 14);

  const bars = (u: GateUser, y: number, h: number) =>
    Array.from({ length: tracks }, (_, g) => {
      const room = roomAt(run, u, g, t)!;
      const each = (h - (tracks - 1) * 3) / tracks;
      return (
        <g key={g}>
          <rect className="rate-track" x={GATE_X} y={y + g * (each + 3)} width={GATE_W} height={each} />
          <rect className="rate-room" x={GATE_X} y={y + g * (each + 3)} width={(GATE_W * room) / limit} height={each} />
        </g>
      );
    });

  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">
        At the gate <span className="tag">simulated</span>
      </h2>
      <ul className="viz-legend">
        <li data-rate="honest">honest</li>
        <li data-rate="huge">huge prompts</li>
        <li data-rate="script">script</li>
        <li data-rate="no">refused</li>
        {over || !rule ? null : <li data-rate="room">room left</li>}
      </ul>
      <svg viewBox={`-1 -1 766 ${H + 2}`} role="group" aria-label={present.map((u) => `${NAMES[u]}: ${totals[u].yes.length} let in, ${totals[u].no.length} refused`).join(". ")}>
        {present.map((u) => {
          const y = row(u);
          const mid = y + ROW / 2 - 3;
          const [yes, no] = [totals[u].yes, totals[u].no].map((l) => (over ? l.length : l.filter((x) => x <= t).length)) as [number, number];
          const text = `${NAMES[u]}, ${HABITS[u]}: ${yes} let in, ${no} refused`;
          return (
            <g key={u}>
              <path className="rate-lane" d={`M${LANE} ${mid}H${GATE_X}M${GATE_X + GATE_W} ${mid}H${OUT + 40}L${SERVER} ${shownH / 2}`} />
              <g className="rate-user" data-on={u === user ? "" : undefined} aria-pressed={u === user} aria-label={`${text}. Follow the count below`} {...button(() => onUser(u))} onPointerMove={tip.show(text)} onPointerLeave={tip.hide}>
                <rect x={0} y={y} width={LANE} height={ROW - 8} />
                <text className="rate-name" x={10} y={y + 22}>
                  {NAMES[u]}
                </text>
                <text className="rate-habit" x={10} y={y + 41}>
                  {HABITS[u]}
                </text>
              </g>
              {!rule ? (
                <text className="rate-habit" x={GATE_X + GATE_W / 2} y={mid - 8} textAnchor="middle">
                  no limit
                </text>
              ) : over ? (
                <g>
                  <rect className="rate-track" x={GATE_X} y={y + 4} width={GATE_W} height={24} />
                  <rect className="rate-yes" data-kind={KIND(u)} x={GATE_X} y={y + 4} width={(GATE_W * yes) / Math.max(1, yes + no)} height={24} />
                  <rect className="rate-no" x={GATE_X + (GATE_W * yes) / Math.max(1, yes + no)} y={y + 4} width={(GATE_W * no) / Math.max(1, yes + no)} height={24} />
                </g>
              ) : design.shared ? null : (
                bars(u, y + 4, 24)
              )}
              {rule ? (
                <text className="rate-habit" x={GATE_X} y={y + 46}>
                  {yes} in, {no} refused
                </text>
              ) : null}
              {rule && !over && !design.shared && tracks === 1 ? (
                <text className="rate-number" x={GATE_X + GATE_W} y={y + 46} textAnchor="end">
                  {Math.floor(roomAt(run, u, 0, t)! + 1e-6)} of {limit}
                </text>
              ) : null}
            </g>
          );
        })}
        {rule && design.shared && !over ? (
          <g>
            {Array.from({ length: tracks }, (_, g) => {
              const w = (TANK_W - (tracks - 1) * 3) / tracks;
              const h = shownH - 34;
              const room = roomAt(run, "ana", g, t)!;
              return (
                <g key={g}>
                  <rect className="rate-track" x={TANK + g * (w + 3)} y={4} width={w} height={h} />
                  <rect className="rate-room" x={TANK + g * (w + 3)} y={4 + h * (1 - room / limit)} width={w} height={(h * room) / limit} />
                </g>
              );
            })}
            <text className="rate-number" x={TANK + TANK_W / 2} y={shownH - 13} textAnchor="middle">
              {tracks === 1 ? `${Math.floor(roomAt(run, "ana", 0, t)! + 1e-6)} of ${limit}` : "4 counts"}
            </text>
          </g>
        ) : null}

        <rect className="rate-server" x={SERVER} y={shownH / 2 - 88} width={150} height={176} />
        <text className="rate-name" x={SERVER + 12} y={shownH / 2 - 66}>
          Server
        </text>
        <text className="rate-habit" x={SERVER + 12} y={shownH / 2 - 48}>
          {GATE.capacity} units a second
        </text>
        <text className="rate-number" x={SERVER + 12} y={shownH / 2 - 27}>
          {over ? `longest line: ${Math.round(line)}` : `${Math.round(line)} in line`}
        </text>
        <Pile x={SERVER + 12} y={shownH / 2 - 20} columns={16} rows={13} count={line} unit={unit} bad={line > GATE.capacity} />

        {over
          ? null
          : run.tries.map((x, i) => {
              const u = x.user;
              const mid = row(u) + ROW / 2 - 3;
              const spread = u === "script" || u === "cleo" ? ((x.id % 6) - 2.5) * 6 : 0;
              const waits = again.from[i];
              if (waits !== null && t < waits) return null;
              if (waits === null && t < x.t - WALK) return null;
              if (t > x.decided + Math.max(WALK_ON, FALL)) return null;
              if (t < x.decided && waits !== null) {
                // The longer the wait, the farther back it stands.
                const f = Math.min(1, (t - waits) / Math.max(1e-6, x.t - waits));
                return <circle key={i} className="rate-dot" data-no="" cx={GATE_X - 6 - 60 * Math.min(1, (x.t - waits) / 0.5) * Math.sin(Math.PI * f)} cy={mid + spread} r={3.5} />;
              }
              if (t < x.decided) {
                const f = Math.min(1, 1 - (x.t - t) / WALK);
                return <circle key={i} className="rate-dot" data-kind={KIND(u)} cx={LANE + 6 + f * (GATE_X - LANE - 12)} cy={mid + spread} r={u === "huge" ? 6 : 3.5} />;
              }
              const f = (t - x.decided) / (x.ok ? WALK_ON : FALL);
              if (f > 1) return null;
              if (!x.ok && again.back[i]) return null;
              if (!x.ok) return <circle key={i} className="rate-dot" data-no="" style={{ opacity: 1 - f }} cx={GATE_X - 6 - f * 46} cy={mid + spread + f * f * 16} r={u === "huge" ? 6 : 3.5} />;
              const cx = GATE_X + GATE_W + f * (SERVER - GATE_X - GATE_W);
              const bend = Math.max(0, (cx - OUT - 40) / (SERVER - OUT - 40));
              return <circle key={i} className="rate-dot" data-kind={KIND(u)} cx={cx} cy={mid + spread * (1 - bend) + (shownH / 2 - mid) * bend} r={u === "huge" ? 6 : 3.5} />;
            })}
      </svg>
      <p className="viz-axis-text" data-steady="">
        {!rule ? "Nobody counts, so everything goes straight to the server." : over ? "The whole run: bars show the share of tries that were let in and refused." : tracks > 1 ? "Each user has a count at each of the four gates." : "A request passes if there is room left for it."} Click a user to follow their count below.
        {` Squares in the server: ${unit === 1 ? "one unit" : `${unit} units`} of work waiting.`}
      </p>
      {tip.node}
    </div>
  );
}

/* ── The count of one user ───────────────────────────────────────────── */

const [W, LEFT, RIGHT] = [764, 48, 752];
const sx = (s: number) => LEFT + (s / END) * (RIGHT - LEFT);
const BIN = 0.25;

function CountFigure({ run, t, user, limit }: { run: GateRun; t: number; user: GateUser; limit: number | null }) {
  const tip = useTooltip();
  const { design } = run;
  const tracks = design.store === "alone" ? design.gates : 1;
  const { bins, tallest, busy, room } = React.useMemo(() => {
    const bins = Array.from({ length: END / BIN }, () => ({ yes: 0, no: 0 }));
    const passed: { t: number; n: number }[] = [];
    for (const x of run.tries) {
      if (x.user !== user) continue;
      const b = bins[Math.min(bins.length - 1, Math.floor(x.decided / BIN))]!;
      x.ok ? b.yes++ : b.no++;
      if (x.ok) passed.push({ t: x.decided, n: 1 });
    }
    const room = limit === null ? [] : Array.from({ length: END * 20 + 1 }, (_, i) => Array.from({ length: tracks }, (_, g) => roomAt(run, user, g, i / 20)!).reduce((a, b) => a + b, 0));
    return { bins, tallest: Math.max(12, ...bins.map((b) => Math.max(b.yes, b.no))), busy: busiestSpan(passed, GATE.window), room };
  }, [run, user, limit, tracks]);
  const top = (limit ?? 1) * tracks;
  const [MID, ARM] = [66, 46];
  const [ROOM_TOP, ROOM_BOTTOM] = [146, 232];
  const ry = (v: number) => ROOM_BOTTOM - (v / top) * (ROOM_BOTTOM - ROOM_TOP);
  const shownBusy = t >= Math.min(END, busy.from + GATE.window) && busy.n > 0;
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">
        {NAMES[user]}, up close{design.shared && limit !== null ? " (the count is everyone's)" : ""}
      </h2>
      <ul className="viz-legend">
        <li data-rate={KIND(user)}>let in</li>
        <li data-rate="no">refused</li>
        <li data-rate="room">room left{tracks > 1 ? ", all gates together" : ""}</li>
      </ul>
      <svg viewBox={`0 0 ${W} 262`} role="img" aria-label={`${NAMES[user]}: at most ${busy.n} requests let in within ${GATE.window} seconds${limit === null ? "" : `, limit ${limit}${design.byWork ? " units of work" : ""}`}`}>
        {shownBusy ? (
          <g>
            <rect className="rate-busy" x={sx(busy.from)} y={14} width={sx(GATE.window) - LEFT} height={ROOM_BOTTOM - 14} />
            <text className="chart-here" x={Math.min(sx(busy.from) + 6, RIGHT - 190)} y={11}>
              busiest {GATE.window} s: {busy.n} let in
            </text>
          </g>
        ) : null}
        {design.method === "fixed" ? Array.from({ length: END / GATE.window - 1 }, (_, i) => <path key={i} className="chart-ref" d={`M${sx((i + 1) * GATE.window)} 18V${ROOM_BOTTOM}`} />) : null}
        <path className="chart-grid" d={`M${LEFT} ${MID}H${RIGHT}`} />
        {bins.map((b, i) =>
          (i + 1) * BIN <= t + 1e-9 && b.yes + b.no ? (
            <g key={i} onPointerMove={tip.show(`${(i * BIN).toFixed(2)} s: ${b.yes} let in, ${b.no} refused`)} onPointerLeave={tip.hide}>
              <rect className="rate-yes" data-kind={KIND(user)} x={sx(i * BIN) + 0.7} y={MID - (b.yes / tallest) * ARM} width={sx(BIN) - LEFT - 1.4} height={(b.yes / tallest) * ARM} />
              <rect className="rate-no" x={sx(i * BIN) + 0.7} y={MID + 1} width={sx(BIN) - LEFT - 1.4} height={(b.no / tallest) * ARM} />
              <rect className="chart-hit" x={sx(i * BIN)} y={MID - ARM} width={sx(BIN) - LEFT} height={2 * ARM} />
            </g>
          ) : null,
        )}
        {limit === null ? (
          <text className="chart-ref-text" x={(LEFT + RIGHT) / 2} y={(ROOM_TOP + ROOM_BOTTOM) / 2} textAnchor="middle">
            nothing is counted
          </text>
        ) : (
          <g>
            {[0, top].map((v) => (
              <g key={v}>
                <path className="chart-grid" d={`M${LEFT} ${ry(v)}H${RIGHT}`} />
                <text className="chart-tick" x={LEFT - 6} y={ry(v) + 4} textAnchor="end">
                  {v}
                </text>
              </g>
            ))}
            <path className="rate-curve" d={room.slice(0, Math.floor(t * 20) + 1).map((v, i) => `${i ? "L" : "M"}${sx(i / 20).toFixed(1)} ${ry(v).toFixed(1)}`).join("")} />
          </g>
        )}
        {[0, 4, 8, 12, 16, 20].map((s) => (
          <text key={s} className="chart-tick" x={sx(s)} y={252} textAnchor={s === 20 ? "end" : "middle"}>
            {s} s
          </text>
        ))}
        {t < END ? <path className="playhead" d={`M${sx(t)} 14V${ROOM_BOTTOM}`} /> : null}
      </svg>
      <p className="viz-axis-text" data-steady="">
        {design.method === "fixed" ? "Dashed: a new window begins and the count starts at zero." : design.method === "sliding" ? `A request frees its place again exactly ${GATE.window} s later.` : design.method === "bucket" ? "Every request takes from the bucket, and time fills it up." : "Without a limit there is nothing to use up."}
        {design.byWork && limit !== null ? " Work is counted: the most is reserved first, and what is left over comes back." : ""}
      </p>
      {tip.node}
    </div>
  );
}

/* ── What reaches the server ─────────────────────────────────────────── */

function LoadFigure({ run, t }: { run: GateRun; t: number }) {
  const tip = useTooltip();
  const STEP = 0.5;
  const bins = React.useMemo(() => {
    const list = Array.from({ length: END / STEP }, () => ({ honest: 0, huge: 0, script: 0 }));
    for (const o of run.outcomes) if (o.passed !== null) list[Math.min(list.length - 1, Math.floor(o.passed / STEP))]![KIND(o.request.user)] += o.request.work / STEP;
    return list;
  }, [run]);
  const H = 190;
  const TOP = 80;
  const y = (v: number) => H - 28 - (Math.min(v, TOP) / TOP) * (H - 44);
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">Work let through to the server</h2>
      <ul className="viz-legend">
        <li data-rate="honest">honest</li>
        <li data-rate="huge">huge prompts</li>
        <li data-rate="script">script</li>
      </ul>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Units of work let in per second, in steps of half a second">
        {[0, 40, 80].map((v) => (
          <g key={v}>
            <path className="chart-grid" d={`M${LEFT} ${y(v)}H${RIGHT}`} />
            <text className="chart-tick" x={LEFT - 6} y={y(v) + 4} textAnchor="end">
              {v}/s
            </text>
          </g>
        ))}
        {bins.map((b, i) => {
          if ((i + 1) * STEP > t + 1e-9) return null;
          let sum = 0;
          return (
            <g key={i} onPointerMove={tip.show(`${(i * STEP).toFixed(1)} s, per second: honest ${b.honest}, huge ${b.huge}, script ${b.script}`)} onPointerLeave={tip.hide}>
              {(["honest", "huge", "script"] as const).map((k) => {
                const [a, z] = [y(sum), y((sum += b[k]))];
                return a - z > 0.1 ? <rect key={k} className="rate-yes" data-kind={k} x={sx(i * STEP) + 1} y={z} width={sx(STEP) - LEFT - 2} height={a - z} /> : null;
              })}
              <rect className="chart-hit" x={sx(i * STEP)} y={y(TOP)} width={sx(STEP) - LEFT} height={y(0) - y(TOP)} />
            </g>
          );
        })}
        <path className="rate-capacity" d={`M${LEFT} ${y(GATE.capacity)}H${RIGHT}`} />
        <text className="chart-here rate-halo" x={RIGHT - 4} y={y(GATE.capacity) - 6} textAnchor="end">
          what the server can do: {GATE.capacity}
        </text>
        {[0, 4, 8, 12, 16, 20].map((s) => (
          <text key={s} className="chart-tick" x={sx(s)} y={H - 8} textAnchor={s === 20 ? "end" : "middle"}>
            {s} s
          </text>
        ))}
        {t < END ? <path className="playhead" d={`M${sx(t)} ${y(TOP)}V${y(0)}`} /> : null}
      </svg>
      <p className="viz-axis-text">Bars above the line have to wait. The script runs from second {GATE.attack[0]} to {GATE.attack[1]}.</p>
      {tip.node}
    </div>
  );
}
