import * as React from "react";
import { DAYS, DOUBT, ERRANDS, NOTICED, runDays, tallyPlanning, THOUGHT, TOWN, wayTo, type Check, type Day, type PlanningDesign, type PlanningTally, type PlanningTask, type Town, type Way } from "@glassbox/inference-core";
import { Segmented, Slider } from "../components/controls";
import { Lesson, type LessonStep } from "../components/Lesson";
import { PlayerBar, usePlayer } from "../components/motion";
import { useTooltip } from "../components/Tooltip";
import { VisualizerPage } from "../components/VisualizerPage";
import { EXERCISES } from "../practice-files";
import { PLANNING_STAGE } from "../study/planning";
import { go } from "../study/route";
import "./viz.css";
import "./planning.css";

const WAYS: Readonly<Record<Way, readonly [string, string, string]>> = {
  steps: ["Step by step", "No plan", "After each stop, go to the nearest errand it can do now"],
  once: ["Plan once", "Once", "Plan the whole day in the morning, then follow it"],
  surprise: ["Plan again if surprised", "Surprise", "Plan in the morning, and again when a road turns out to be closed"],
  always: ["Plan again at each stop", "Always", "Plan the rest of the day after every single errand"],
};
const CHECKS: Readonly<Record<Check, readonly [string, string]>> = {
  none: ["None", "Trust itself"],
  home: ["Home", "Look at everything once more at home, and go back if in doubt"],
  stop: ["Stop", "Look at each thing before leaving the shop"],
  receipt: ["Receipt", "Compare each thing with the receipt: a check from outside"],
};
const OPEN: PlanningDesign = { way: "steps", check: "none", notes: false };
const TASK: PlanningTask = { errands: 6, closed: 6, slip: 0.1 };
const SEED = 5;
const percent = (v: number) => `${Math.round(v * 100)}%`;
const whole = (v: number) => Math.round(v).toLocaleString("en-US");
const same = (a: object, b: object) => JSON.stringify(a) === JSON.stringify(b);

export function PlanningPage({ tab }: { tab: string | null }) {
  const player = usePlayer(16);
  const [design, setDesign] = React.useState<PlanningDesign>(OPEN);
  const [task, setTask] = React.useState<PlanningTask>(TASK);
  const [day, setDay] = React.useState(0);
  const [seed, setSeed] = React.useState(SEED);
  const change = (patch: Partial<PlanningDesign>) => (player.finish(), setDesign((d) => ({ ...d, ...patch })));
  const vary = (patch: Partial<PlanningTask>) => (player.finish(), setTask((t) => ({ ...t, ...patch })));

  const { town, days } = React.useMemo(() => runDays(design, task, seed), [design, task, seed]);
  const today = days[day]!;
  const clock = useClock(today, player.t);
  const view = React.useMemo(() => replay(town, today, clock.done), [town, today, clock.done]);

  const settled = React.useDeferredValue(React.useMemo(() => ({ design, task }), [design, task]));
  const ways = React.useMemo(() => (Object.keys(WAYS) as Way[]).map((way) => ({ way, tally: tallyPlanning({ ...settled.design, way }, settled.task) })), [settled]);
  const mine = ways.find((w) => w.way === settled.design.way)!.tally;
  const judged = React.useMemo(() => tallyPlanning(settled.design, TASK), [settled.design]);

  const preset = (label: string, d: PlanningDesign, t: PlanningTask, on = 0, s = SEED) => ({
    label,
    run: () => (setDesign(d), setTask(t), setDay(on), setSeed(s), player.show(0, 1)),
    on: same(design, d) && same(task, t) && day === on && seed === s,
  });
  const quiet = (errands: number, closed = 0, slip = 0): PlanningTask => ({ errands, closed, slip });

  const goals = [
    { text: "everything right on at least 99% of days", now: percent(judged.right), ok: judged.right >= 0.99 },
    { text: "walks at most 6% more than necessary", now: `${((judged.walk - 1) * 100).toFixed(1)}%`, ok: judged.walk <= 1.06 && judged.right >= 0.5 },
    { text: "at most 4,200 tokens a day", now: whole(judged.tokens), ok: judged.tokens <= 4200 },
  ];

  const steps: LessonStep[] = [
    {
      title: "Look ahead, or just go",
      body: (
        <>
          <p>
            Without a plan, the agent always takes the <b>nearest</b> errand. Each choice is sensible, but together they lead to a detour. A plan compares whole routes before the first step.
          </p>
          <p>A plan is not free, though: one long thought before anything has happened. For a small task it only costs more.</p>
        </>
      ),
      tries: [preset("No plan, 6 errands", OPEN, quiet(6)), preset("Plan, 6 errands", { ...OPEN, way: "once" }, quiet(6)), preset("Plan, 2 errands", { ...OPEN, way: "once" }, quiet(2))],
      watch: "With 6 errands, planning saves 9% of the walk, and 3,000 tokens become 1,800. With 2 errands the walk is the same, but a plan takes 1,400 tokens instead of 1,000.",
    },
    {
      title: "Then a road is closed",
      body: (
        <>
          <p>A plan is made from what the agent believes in the morning. Four roads are closed, and nobody told it.</p>
          <p>If it only follows the plan, it has no answer for this and leaves errands out. It walks less, because it does less. So a plan must be allowed to change.</p>
        </>
      ),
      tries: [preset("Plan once", { ...OPEN, way: "once" }, quiet(6, 4)), preset("Plan again if surprised", { ...OPEN, way: "surprise" }, quiet(6, 4))],
      watch: "Following the first plan, only 16% of days end with everything done. Planning again after a surprise: 100%, for about 3,700 tokens.",
    },
    {
      title: "Not after every step",
      body: (
        <>
          <p>If planning again is good, why not always do it? Because a plan stays right as long as nothing new is learned.</p>
          <p>The useful question after each step is a cheap one: did that go as expected? Only if not, think again.</p>
        </>
      ),
      tries: [preset("At each stop", { ...OPEN, way: "always" }, quiet(6, 4)), preset("If surprised", { ...OPEN, way: "surprise" }, quiet(6, 4))],
      watch: "Both walk 7% more than necessary. But planning at each stop takes about 9,700 tokens, and planning after surprises 3,700.",
    },
    {
      title: "Who checks the work?",
      body: (
        <>
          <p>One time in ten, the agent picks up the wrong thing. It can look at its own work, but it tends to miss what it missed the first time, and to doubt what was right.</p>
          <p>
            A check from <b>outside</b> has no such blind spot: a receipt here, tests or a compiler elsewhere. And check early. At home, every doubt is a long walk.
          </p>
        </>
      ),
      tries: [
        preset("No check", { ...OPEN, way: "surprise" }, quiet(6, 0, 0.1), 0, 21),
        preset("Look at home", { ...OPEN, way: "surprise", check: "home" }, quiet(6, 0, 0.1), 0, 21),
        preset("Look at each stop", { ...OPEN, way: "surprise", check: "stop" }, quiet(6, 0, 0.1), 0, 21),
        preset("Receipt", { ...OPEN, way: "surprise", check: "receipt" }, quiet(6, 0, 0.1), 0, 21),
      ],
      watch: "Days without a mistake: 58% with no check, 70% looking at home with 24% more walking, 74% looking at each stop, and 100% with receipts.",
    },
    {
      title: "Learn it once",
      body: (
        <>
          <p>Tomorrow, the agent starts without any memory of today. It will run into the same closed road again.</p>
          <p>
            So let it write down what surprised it, and read that before the next plan. This is called <b>reflection</b>: the model stays the same, but its next attempt starts wiser.
          </p>
        </>
      ),
      tries: [preset("Day 3, no notes", { ...OPEN, way: "surprise" }, quiet(6, 6), 2), preset("Day 3, with notes", { ...OPEN, way: "surprise", notes: true }, quiet(6, 6), 2)],
      watch: "Over three days, notes cut the tokens from 4,900 to about 3,450 a day, and the extra walk from 10% to 5%.",
    },
  ];

  return (
    <VisualizerPage
      route="planning"
      tab={tab}
      name="Planning and reflection"
      title="Think first, or think again?"
      lede="An agent has errands to run in a town with closed roads. Decide when it plans, who checks its work, and what it remembers."
      code={{
        title: "Plan, act, check and remember, in Python",
        body: (
          <>
            <code>best_order</code> makes the plan, <code>run</code> follows it and thinks again when it must, <code>attempt</code> works with a check from outside, and <code>reflect</code> keeps the lessons. This is the reference answer to the
            exercise in the Practice tab, so try that first if you want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.planning}
      questions={PLANNING_STAGE.questions}
      compute={PLANNING_STAGE.compute}
    >
      {(learning) => (
        <>
          <div className="lab" data-learning={learning ? "" : undefined}>
            <aside className="panel controls" aria-label="The agent and its day">
              <Segmented label="Plan" value={design.way} options={(Object.keys(WAYS) as Way[]).map((value) => ({ value, label: WAYS[value][1], title: WAYS[value][2] }))} onChange={(way) => change({ way })} />
              <Segmented label="Check its work" value={design.check} options={(Object.keys(CHECKS) as Check[]).map((value) => ({ value, label: CHECKS[value][0], title: CHECKS[value][1] }))} onChange={(check) => change({ check })} />
              <Segmented label="Notes for the next day" value={design.notes ? "yes" : "no"} options={[{ value: "no", label: "No" }, { value: "yes", label: "Closed roads" }]} onChange={(v) => change({ notes: v === "yes" })} />
              <Slider label="Errands" value={task.errands} min={2} max={8} onChange={(errands) => vary({ errands })} />
              <Slider label="Closed roads" value={task.closed} min={0} max={8} onChange={(closed) => vary({ closed })} hint="Not on its map." />
              <Slider label="Picks the wrong thing" value={task.slip} min={0} max={0.3} step={0.05} display={percent(task.slip)} onChange={(slip) => vary({ slip })} />
              <Segmented label="Show" value={day} options={Array.from({ length: DAYS }, (_, d) => ({ value: d, label: `Day ${d + 1}` }))} onChange={(d) => (setDay(d), player.show(0, 1))} />
              <div className="tries">
                <button type="button" className="try" onClick={() => (setSeed((s) => s + 1), player.show(0, 1))}>
                  New town
                </button>
                <button type="button" className="try" onClick={() => (setDesign(OPEN), setTask(TASK), setDay(0), setSeed(SEED), player.show(0, 1))}>
                  Reset
                </button>
              </div>
            </aside>

            <section className="viz-main" aria-label="One day">
              <PlayerBar player={player} label={`Day ${day + 1}`}>
                Day {day + 1}: walked <b>{view.walked}</b>, best possible {today.best} · <b>{whole(view.tokens.think + view.tokens.act + view.tokens.check)} tokens</b>
              </PlayerBar>
              <TownFigure town={town} day={today} view={view} part={clock.part} done={clock.done} finished={player.t >= 1} />
              <div className="viz-pair">
                <ErrandFigure day={today} view={view} />
                <SpendFigure view={view} day={today} />
              </div>
              <dl className="viz-stats">
                <div data-status={mine.right < 0.99 ? "bad" : undefined}>
                  <dt>Days all right</dt>
                  <dd>
                    {percent(mine.right)}
                    <small>of 180 days, in 60 towns</small>
                  </dd>
                </div>
                <div>
                  <dt>Extra walk</dt>
                  <dd>
                    {settled.design.way === "once" && settled.task.closed > 0 ? "–" : `${((mine.walk - 1) * 100).toFixed(1)}%`}
                    <small>{settled.design.way === "once" && settled.task.closed > 0 ? "it leaves errands out" : "more than the best route"}</small>
                  </dd>
                </div>
                <div>
                  <dt>Tokens a day</dt>
                  <dd>
                    {whole(mine.tokens)}
                    <small>thinking, acting, checking</small>
                  </dd>
                </div>
                <div>
                  <dt>Tokens per good day</dt>
                  <dd>
                    {mine.right > 0 ? whole(mine.tokens / mine.right) : "no good day"}
                    <small>bad days have to be paid too</small>
                  </dd>
                </div>
              </dl>
              <WaysFigure ways={ways} way={settled.design.way} task={settled.task} />
            </section>

            {learning ? <Lesson label="Lesson: planning and reflection" steps={steps} onClose={() => go("planning")} /> : null}
          </div>
          <div className="below">
            <section className="panel" aria-labelledby="pl-goals">
              <h2 id="pl-goals">
                An agent you can send out: {goals.filter((g) => g.ok).length} of {goals.length} goals met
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
              <p className="viz-axis-text">Always tested with 6 errands, 6 closed roads and 10% wrong picks, for 3 days in each of 60 towns.</p>
            </section>
            <section className="panel" aria-labelledby="pl-paper">
              <h2 id="pl-paper">
                On paper <span className="tag">calculated</span>
              </h2>
              <dl className="viz-facts">
                <dt>orders</dt>
                <dd>
                  6 errands can be done in 720 orders, 90 if three of them must follow another. 12 errands: <b>479 million</b>. So long plans go wrong, and are best made of parts
                </dd>
                <dt>mistakes</dt>
                <dd>
                  6 picks, each right with 90%: 0.9⁶ = <b>{percent(0.9 ** 6)}</b> of days are fine
                </dd>
                <dt>tokens</dt>
                <dd>
                  Assumed: a plan takes {whole(THOUGHT.plan)}, one choice {THOUGHT.step}, an errand {THOUGHT.act}, a look {THOUGHT.look}, a receipt {THOUGHT.receipt}
                </dd>
                <dt>its look</dt>
                <dd>
                  Assumed: it notices {percent(NOTICED)} of its mistakes, and doubts {percent(DOUBT)} of what is right
                </dd>
                <dt>simplified</dt>
                <dd>This agent plans perfectly for the map it has. A language model does not. The town, the routes and the surprises are worked out for real</dd>
              </dl>
            </section>
          </div>
        </>
      )}
    </VisualizerPage>
  );
}

/* ── The day so far ──────────────────────────────────────────────────── */

/** Walking one road takes one beat. Things to read stay a little longer. */
function useClock(day: Day, t: number): { done: number; part: number } {
  const ends = React.useMemo(() => {
    let at = 0;
    return day.steps.map(({ event }) => (at += event.kind === "walk" ? 1 : event.kind === "plan" ? 3 : event.kind === "home" ? 0.5 : 1.6));
  }, [day]);
  if (t >= 1) return { done: day.steps.length, part: 0 };
  const now = t * ends.at(-1)!;
  const done = ends.findIndex((e) => e > now);
  const from = done > 0 ? ends[done - 1]! : 0;
  return { done, part: (now - from) / (ends[done]! - from) };
}

type State = "open" | "right" | "wrong" | "left";
interface View {
  readonly at: number;
  readonly walked: number;
  readonly trail: readonly number[];
  readonly known: ReadonlySet<string>;
  /** The errands still ahead, in the order of its plan. */
  readonly ahead: readonly number[];
  readonly states: readonly State[];
  readonly tokens: { readonly think: number; readonly act: number; readonly check: number };
  readonly log: readonly { readonly id: number; readonly text: string; readonly tokens: number; readonly bad: boolean }[];
}

function replay(town: Town, day: Day, done: number): View {
  const known = new Set(day.knew);
  const states: State[] = day.errands.map(() => "open");
  const trail = [town.home];
  const tokens = { think: 0, act: 0, check: 0 };
  const log: { id: number; text: string; tokens: number; bad: boolean }[] = [];
  let ahead: number[] = [];
  let walked = 0;
  if (day.knew.size) log.push({ id: -1, text: `Notes: ${day.knew.size} closed roads`, tokens: 0, bad: false });
  day.steps.slice(0, done).forEach(({ event: e, tokens: spent }, id) => {
    const say = (text: string, bad = false) => log.push({ id, text, tokens: spent, bad });
    switch (e.kind) {
      case "plan":
        ahead = [...e.order];
        tokens.think += spent;
        say(`${e.again ? "New plan" : "Plan"}: ${e.order.map((x) => ERRANDS[x]).join(", ")}, home`);
        break;
      case "choose":
        ahead = [e.errand];
        tokens.think += spent;
        say(`Nearest: ${ERRANDS[e.errand]}`);
        break;
      case "walk":
        trail.push(e.to);
        walked++;
        break;
      case "blocked":
        known.add(e.road);
        say("This road is closed", true);
        break;
      case "skip":
        states[e.errand] = "left";
        ahead = ahead.filter((x) => x !== e.errand);
        say(`Leaves out ${ERRANDS[e.errand]}`, true);
        break;
      case "pick":
        states[e.errand] = e.right ? "right" : "wrong";
        ahead = ahead.filter((x) => x !== e.errand);
        tokens.act += spent;
        say(`Picks up ${ERRANDS[e.errand]}`);
        break;
      case "check":
        tokens.check += spent;
        say(e.found ? (e.right ? "Check: doubts it, wrongly" : "Check: wrong thing, again") : e.right ? "Check: fine" : "Check: misses the mistake", !e.right && !e.found);
        break;
      case "home":
        say("Home");
    }
  });
  return { at: trail.at(-1)!, walked, trail, known, ahead, states, tokens, log };
}

/* ── The town ────────────────────────────────────────────────────────── */

const [W, H] = [520, 350];
const px = (p: number) => 26 + (p % TOWN.columns) * ((W - 52) / (TOWN.columns - 1));
const py = (p: number) => 22 + Math.floor(p / TOWN.columns) * ((H - 62) / (TOWN.rows - 1));
const ends = (road: string) => road.split("-").map(Number) as [number, number];
const line = (places: readonly number[]) => places.map((p, i) => `${i ? "L" : "M"}${px(p).toFixed(1)} ${py(p).toFixed(1)}`).join("");

function TownFigure({ town, day, view, part, done, finished }: { town: Town; day: Day; view: View; part: number; done: number; finished: boolean }) {
  const tip = useTooltip();
  const now = day.steps[done]?.event;
  const walking = now?.kind === "walk" ? now : null;
  const x = walking ? px(walking.from) + (px(walking.to) - px(walking.from)) * part : px(view.at);
  const y = walking ? py(walking.from) + (py(walking.to) - py(walking.from)) * part : py(view.at);
  const route = React.useMemo(() => {
    if (finished) return "";
    const stops = [...view.ahead.map((e) => day.errands[e]!.place), town.home];
    let from = view.at;
    let path = line([from]);
    for (const to of stops) {
      path += line(wayTo(town, from, to, view.known)).replace("M", "L");
      from = to;
    }
    return path;
  }, [town, day, view, finished]);
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">
        A day in town <span className="tag">simulated</span>
      </h2>
      <ul className="viz-legend">
        <li data-pl="right">got it</li>
        <li data-pl="wrong">got the wrong thing</li>
        <li data-pl="plan">what it means to walk</li>
        <li data-pl="shut">closed, and it knows</li>
        <li data-pl="unknown">closed, not known</li>
      </ul>
      <div className="pl-town">
        <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Town map. ${view.states.map((s, i) => `${ERRANDS[i]}: ${{ open: "to do", right: "done", wrong: "wrong thing", left: "left out" }[s]}`).join(", ")}`}>
          {[...town.roads].map((road) => {
            const [a, b] = ends(road);
            return <line key={road} className="pl-road" x1={px(a)} y1={py(a)} x2={px(b)} y2={py(b)} />;
          })}
          <path className="pl-trail" d={line(view.trail) + (walking ? `L${x.toFixed(1)} ${y.toFixed(1)}` : "")} />
          <path className="pl-plan" d={route} />
          {[...town.closed].map((road) => {
            const [a, b] = ends(road);
            const [mx, my] = [(px(a) + px(b)) / 2, (py(a) + py(b)) / 2];
            return (
              <g key={road} className="pl-shut" data-known={view.known.has(road) ? "" : undefined} onPointerMove={tip.show(view.known.has(road) ? "Closed. The agent knows" : "Closed. The agent does not know yet")} onPointerLeave={tip.hide}>
                <path d={`M${mx - 6} ${my - 6}l12 12m0 -12l-12 12`} />
              </g>
            );
          })}
          <rect className="pl-home" x={px(town.home) - 8} y={py(town.home) - 8} width={16} height={16} />
          <text className="pl-name" x={px(town.home)} y={py(town.home) + 25} textAnchor="middle">
            home
          </text>
          {day.errands.map(({ place, after }, e) => {
            const order = view.ahead.indexOf(e);
            return (
              <g key={e} className="pl-stop" data-state={view.states[e]} onPointerMove={tip.show(`${ERRANDS[e]}${after !== null ? `, needs the ${ERRANDS[after]} first` : ""}`)} onPointerLeave={tip.hide}>
                <circle cx={px(place)} cy={py(place)} r={11} />
                <text className="pl-number" x={px(place)} y={py(place) + 4} textAnchor="middle">
                  {view.states[e] === "right" ? "✓" : view.states[e] === "wrong" ? "✗" : order >= 0 ? order + 1 : ""}
                </text>
                <text className="pl-name" x={px(place)} y={py(place) + 25} textAnchor="middle">
                  {ERRANDS[e]}
                </text>
              </g>
            );
          })}
          <circle className="pl-agent" cx={x} cy={y} r={7} />
        </svg>
        <ol className="pl-log" aria-label="What the agent does">
          {view.log.slice(-11).map((l) => (
            <li key={l.id} data-bad={l.bad ? "" : undefined}>
              {l.text} {l.tokens ? <small>{l.tokens}</small> : null}
            </li>
          ))}
        </ol>
      </div>
      <p className="viz-axis-text">Numbers on the map: the order it has in mind. Numbers in the list: tokens.</p>
      {tip.node}
    </div>
  );
}

function ErrandFigure({ day, view }: { day: Day; view: View }) {
  const words: Readonly<Record<State, readonly [string, string]>> = { open: ["·", "to do"], right: ["✓", "right"], wrong: ["✗", "wrong thing"], left: ["✗", "left out"] };
  return (
    <div className="viz-figure">
      <h2 className="viz-figure-title">Errands</h2>
      <ul className="pl-errands">
        {day.errands.map(({ after }, e) => (
          <li key={e} data-state={view.states[e]}>
            <i aria-hidden="true">{words[view.states[e]!][0]}</i>
            <span>
              {ERRANDS[e]} {after !== null ? <small>needs the {ERRANDS[after]}</small> : null}
            </span>
            <b>{words[view.states[e]!][1]}</b>
          </li>
        ))}
      </ul>
      <p className="viz-axis-text">You can see its mistakes. It only knows what its check tells it.</p>
    </div>
  );
}

function SpendFigure({ view, day }: { view: View; day: Day }) {
  const most = Math.max(day.tokens, 1);
  const rows = [
    ["Planning and choosing", view.tokens.think],
    ["Doing errands", view.tokens.act],
    ["Checking", view.tokens.check],
  ] as const;
  return (
    <div className="viz-figure">
      <h2 className="viz-figure-title">Where its tokens go today</h2>
      <dl className="pl-spend">
        {rows.map(([name, tokens]) => (
          <div key={name}>
            <dt>{name}</dt>
            <dd>{whole(tokens)}</dd>
            <span className="prob-track">
              <span className="pl-bar" style={{ width: `${(tokens / most) * 100}%` }} />
            </span>
          </div>
        ))}
      </dl>
      <p className="viz-axis-text">Full width: all {whole(day.tokens)} tokens of this day.</p>
    </div>
  );
}

/* ── The four ways side by side ──────────────────────────────────────── */

function WaysFigure({ ways, way, task }: { ways: readonly { readonly way: Way; readonly tally: PlanningTally }[]; way: Way; task: PlanningTask }) {
  const most = Math.max(...ways.map((w) => w.tally.tokens));
  const far = Math.max(0.2, ...ways.map((w) => w.tally.walk - 1));
  const bar = (share: number) => (
    <span className="prob-track">
      <span className="pl-bar" style={{ width: `${Math.max(0, Math.min(1, share)) * 100}%` }} />
    </span>
  );
  return (
    <div className="viz-figure">
      <h2 className="viz-figure-title">
        The same days, planned in four ways <span className="tag">simulated</span>
      </h2>
      <table className="pl-ways">
        <thead>
          <tr>
            <th scope="col">plan</th>
            <th scope="col">days all right</th>
            <th scope="col">extra walk</th>
            <th scope="col">tokens a day</th>
          </tr>
        </thead>
        <tbody>
          {ways.map(({ way: w, tally }) => {
            // Who leaves errands out also walks less. That is no achievement.
            const partial = w === "once" && task.closed > 0;
            return (
              <tr key={w} data-on={w === way ? "" : undefined}>
                <th scope="row">{WAYS[w][0]}</th>
                <td>
                  {percent(tally.right)}
                  {bar(tally.right)}
                </td>
                <td data-part={partial ? "" : undefined}>
                  {partial ? "leaves errands out" : `${((tally.walk - 1) * 100).toFixed(1)}%`}
                  {bar(partial ? 0 : (tally.walk - 1) / far)}
                </td>
                <td>
                  {whole(tally.tokens)}
                  {bar(tally.tokens / most)}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <p className="viz-axis-text">With your check, notes and settings, over 180 days. The bright row is yours.</p>
    </div>
  );
}
