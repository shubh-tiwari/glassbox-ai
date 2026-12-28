import * as React from "react";
import {
  aimError,
  BANNER,
  boxesOf,
  CATEGORIES,
  ELEMENT_TOKENS,
  FIXED_WAIT,
  gaussian,
  hitChance,
  MODEL,
  screenTokens,
  PICTURE_WIDTHS,
  POPUP,
  readsChance,
  runComputer,
  SCREEN,
  seededRandom,
  tallyComputer,
  wrongFields,
  ZOOM,
  type ComputerDesign,
  type ComputerRun,
  type ComputerStep,
  type ComputerTally,
  type ComputerWorld,
  type Field,
  type ScreenState,
  type Sees,
  type Waits,
} from "@glassbox/inference-core";
import { Segmented, Slider } from "../components/controls";
import { Lesson, type LessonStep } from "../components/Lesson";
import { PlayerBar, usePlayer } from "../components/motion";
import { VisualizerPage } from "../components/VisualizerPage";
import { EXERCISES } from "../practice-files";
import { COMPUTER_USE_STAGE } from "../study/computer-use";
import { go } from "../study/route";
import "./viz.css";
import "./computer-use.css";

const OPEN: ComputerDesign = { sees: "picture", width: 1280, look: "new", wait: "no", zoom: false, ask: false };
const WORLD: ComputerWorld = { slow: 2.5, popup: 0.35 };
const CALM: ComputerWorld = { slow: 1, popup: 0 };
const POPS: ComputerWorld = { slow: 1, popup: 1 };
const SLOW: ComputerWorld = { slow: 4, popup: 0 };
const SEED = 1004;
const FIELD_NAMES: Readonly<Record<Field, string>> = { amount: "amount", category: "category", day: "day", ticked: "tick box" };
const percent = (v: number, digits = 0) => `${(v * 100).toFixed(digits)}%`;
const whole = (v: number) => Math.round(v).toLocaleString("en-US");
const same = (a: object, b: object) => JSON.stringify(a) === JSON.stringify(b);

export function ComputerUsePage({ tab }: { tab: string | null }) {
  const player = usePlayer(16);
  const [design, setDesign] = React.useState(OPEN);
  const [world, setWorld] = React.useState(WORLD);
  const [seed, setSeed] = React.useState(SEED);
  const change = (patch: Partial<ComputerDesign>) => (player.finish(), setDesign((d) => ({ ...d, ...patch })));
  const vary = (patch: Partial<ComputerWorld>) => (player.finish(), setWorld((w) => ({ ...w, ...patch })));

  const run = React.useMemo(() => runComputer(design, world, seed), [design, world, seed]);
  const now = player.t >= 1 ? Infinity : player.t * run.seconds;

  const settled = React.useDeferredValue(React.useMemo(() => ({ design, world }), [design, world]));
  const rows = React.useMemo(
    () => PICTURE_WIDTHS.flatMap((width) => [false, true].map((zoom) => ({ width, zoom, tally: tallyComputer({ ...settled.design, width, zoom }, settled.world) }))),
    [settled],
  );
  const mine = rows.find((r) => r.width === settled.design.width && r.zoom === settled.design.zoom)!.tally;
  const judged = React.useMemo(() => tallyComputer(settled.design, WORLD), [settled.design]);

  const preset = (label: string, patch: Partial<ComputerDesign>, w: ComputerWorld) => {
    const d = { ...OPEN, wait: "still" as const, ...patch };
    return { label, run: () => (setDesign(d), setWorld(w), setSeed(SEED), player.show(0, 1)), on: same(design, d) && same(world, w) && seed === SEED };
  };
  const goals = [
    { text: "at least 98% of the forms are right", now: percent(judged.right, 1), ok: judged.right >= 0.98 },
    { text: "at most 38 seconds for a form", now: `${judged.seconds.toFixed(1)} s`, ok: judged.seconds <= 38 && judged.stuck < 0.5 },
    { text: "at most 5,000 tokens for a form", now: whole(judged.tokens), ok: judged.tokens <= 5000 && judged.stuck < 0.5 },
  ];

  const steps: LessonStep[] = [
    {
      title: "It aims at a picture",
      body: (
        <>
          <p>The agent gets a picture of the screen and answers with a point to click. It never touches the app itself, so it works with any app a person can use.</p>
          <p>But its aim is only as fine as the picture. In a small picture, one pixel stands for several on the screen, and the tick box is 16 pixels wide.</p>
        </>
      ),
      tries: [preset("480 px", { width: 480 }, CALM), preset("800 px", { width: 800 }, CALM), preset("1,280 px", {}, CALM)],
      watch: "The forms that are right rise from 26% to 65% and 92%. So do the tokens: 1,637, then 2,965, then 6,426.",
    },
    {
      title: "Look closely where it matters",
      body: (
        <>
          <p>Most targets are large. For those, a small picture is good enough.</p>
          <p>Before a small one, the agent can ask for a close-up of that part. The same number of pixels then covers a quarter of the width, so its aim gets four times as fine.</p>
        </>
      ),
      tries: [preset("Small picture", { width: 480 }, CALM), preset("With close-ups", { width: 480, zoom: true }, CALM), preset("Large picture", {}, CALM)],
      watch: "Close-ups take the small picture from 26% to 100%, for 2,555 tokens. The large picture needs 6,426 and still only reaches 92%.",
    },
    {
      title: "Did that work?",
      body: (
        <>
          <p>A click can miss, or land on a pop-up that has just opened. An agent that only looks when it needs something new takes for granted that all went well.</p>
          <p>Looking after every action costs more, but then a miss is just one more try. A person who checks at the end sees the mistakes, but not whether the repairs worked.</p>
        </>
      ),
      tries: [preset("Look when needed", { width: 800 }, POPS), preset("Look every time", { width: 800, look: "always" }, POPS), preset("A person checks", { width: 800, ask: true }, POPS)],
      watch: "With a pop-up in every run: 49% right, against 100% when it looks every time and 83% with a person. The tokens go from 3,303 to 8,075.",
    },
    {
      title: "Wait, but not too long",
      body: (
        <>
          <p>Pages need time to load. An agent that looks at once gets a picture of an empty page, and pays for it.</p>
          <p>A fixed pause is too long for most pages and too short for some. Better compare small pictures until nothing changes. That takes no model at all.</p>
        </>
      ),
      tries: [preset("Don't wait", { look: "always", wait: "no" }, SLOW), preset("2 seconds", { look: "always", wait: "fixed" }, SLOW), preset("Until it is still", { look: "always" }, SLOW)],
      watch: "Tokens: 17,500 without waiting and about 13,500 with either pause. But the fixed one takes 39 seconds for a form, and waiting until it is still takes 31.",
    },
    {
      title: "Ask the app instead",
      body: (
        <>
          <p>
            Many apps can list what is on the screen, with names and positions. It is made for <b>screen readers</b>. With this list, the agent does not have to aim.
          </p>
          <p>The list only knows what the makers of the app have named. This calendar is just drawn, so its days are missing.</p>
        </>
      ),
      tries: [preset("Picture", { width: 800 }, CALM), preset("List", { width: 800, sees: "list" }, CALM), preset("Both", { width: 800, sees: "both" }, CALM)],
      watch: "With the list alone it never finds the 14th and gives up. With both, 95% are right instead of 65%, for 7,072 tokens instead of 2,965.",
    },
  ];

  return (
    <VisualizerPage
      route="computer-use"
      tab={tab}
      name="Computer use"
      title="It sees a picture and clicks."
      lede="An agent fills in an expense form like a person would. Decide what it sees, when it looks again, and how long it waits."
      code={{
        title: "Aim, look closer, wait and check, in Python",
        body: (
          <>
            <code>to_screen</code> turns a point in a picture into a place on the screen, <code>close_up</code> picks the part to look at again, <code>wait_until_still</code> waits without a model, and <code>run</code> is the loop that checks every
            action. This is the reference answer to the exercise in the Practice tab, so try that first if you want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.computerUse}
      questions={COMPUTER_USE_STAGE.questions}
      compute={COMPUTER_USE_STAGE.compute}
    >
      {(learning) => (
        <>
          <div className="lab" data-learning={learning ? "" : undefined}>
            <aside className="panel controls" aria-label="The agent and the app">
              <Segmented label="What it sees" value={design.sees} options={([["picture", "Picture"], ["list", "List"], ["both", "Both"]] as [Sees, string][]).map(([value, label]) => ({ value, label }))} onChange={(sees) => change({ sees })} />
              <Segmented label="Width of the picture" value={design.width} options={PICTURE_WIDTHS.map((value) => ({ value: value as number, label: `${value}`, disabled: design.sees === "list" }))} onChange={(width) => change({ width })} />
              <Segmented label="Close-up of small targets" value={design.zoom ? 1 : 0} options={[{ value: 0, label: "No", disabled: design.sees === "list" }, { value: 1, label: "Yes", disabled: design.sees === "list" }]} onChange={(v) => change({ zoom: v === 1 })} />
              <Segmented label="Look again" value={design.look} options={[{ value: "new", label: "If needed" }, { value: "always", label: "Every time" }]} onChange={(look) => change({ look })} />
              <Segmented label="Wait after a click" value={design.wait} options={([["no", "No"], ["fixed", `${FIXED_WAIT} s`], ["still", "Until still"]] as [Waits, string][]).map(([value, label]) => ({ value, label }))} onChange={(wait) => change({ wait })} />
              <Segmented label="Before sending" value={design.ask ? 1 : 0} options={[{ value: 0, label: "Just send" }, { value: 1, label: "Ask a person" }]} onChange={(v) => change({ ask: v === 1 })} />
              <Slider label="Pages load for up to" value={world.slow} min={0.5} max={5} step={0.5} display={`${world.slow} s`} onChange={(slow) => vary({ slow })} />
              <Slider label="Runs with a pop-up" value={world.popup} min={0} max={1} step={0.05} display={percent(world.popup)} onChange={(popup) => vary({ popup })} />
              <div className="tries">
                <button type="button" className="try" onClick={() => (setSeed((s) => s + 1), player.show(0, 1))}>
                  New run
                </button>
                <button type="button" className="try" onClick={() => (setDesign(OPEN), setWorld(WORLD), setSeed(SEED), player.show(0, 1))}>
                  Reset
                </button>
              </div>
            </aside>

            <section className="viz-main" aria-label="One form">
              <PlayerBar player={player} label="Fill in the form">
                {now === Infinity ? <Ending run={run} /> : <Doing run={run} now={now} />}
              </PlayerBar>
              <ScreenFigure run={run} now={now} design={design} />
              <div className="viz-pair">
                <SeenFigure run={run} now={now} design={design} />
                <LogFigure run={run} now={now} />
              </div>
              <dl className="viz-stats">
                <div data-status={mine.right < 0.98 ? "bad" : undefined}>
                  <dt>Forms right</dt>
                  <dd>
                    {percent(mine.right)}
                    <small>of 300 runs</small>
                  </dd>
                </div>
                <div>
                  <dt>Sent with a mistake</dt>
                  <dd>
                    {percent(mine.wrong)}
                    <small>{mine.stuck > 0.004 ? `and ${percent(mine.stuck)} never sent` : "nobody noticed"}</small>
                  </dd>
                </div>
                <div>
                  <dt>Time for a form</dt>
                  <dd>
                    {mine.seconds.toFixed(1)} s<small>looking, clicking, waiting</small>
                  </dd>
                </div>
                <div>
                  <dt>Tokens for a form</dt>
                  <dd>
                    {whole(mine.tokens)}
                    <small>{settled.design.sees === "list" ? "lists and answers" : "pictures and answers"}</small>
                  </dd>
                </div>
              </dl>
              <div className="viz-pair">
                <AimFigure design={design} />
                <FieldsFigure tally={mine} />
              </div>
              <SizesFigure rows={rows} design={settled.design} />
            </section>

            {learning ? <Lesson label="Lesson: computer use" steps={steps} onClose={() => go("computer-use")} /> : null}
          </div>
          <div className="below">
            <section className="panel" aria-labelledby="cu-goals">
              <h2 id="cu-goals">
                Ready for real forms: {goals.filter((g) => g.ok).length} of {goals.length} goals met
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
              <p className="viz-axis-text">Always tested on 300 runs, with pages that load for up to 2.5 s and a pop-up in 35% of them.</p>
            </section>
            <section className="panel" aria-labelledby="cu-paper">
              <h2 id="cu-paper">
                On paper <span className="tag">calculated</span>
              </h2>
              <dl className="viz-facts">
                <dt>a picture</dt>
                <dd>
                  Width × height ÷ 750 tokens: {PICTURE_WIDTHS.map((w) => whole(screenTokens(w))).join(", ")} for the three sizes. A list takes {ELEMENT_TOKENS} for each thing on the page
                </dd>
                <dt>a tick box</dt>
                <dd>
                  Hit with <b>{percent(hitChance(16, 16, aimError(480)))}</b> in the small picture, and {percent(hitChance(16, 16, aimError(480) / ZOOM), 1)} in a close-up of it
                </dd>
                <dt>ten clicks</dt>
                <dd>If each one is right with 95%, all ten are in only {percent(0.95 ** 10)} of the runs. So the agent has to notice and repeat</dd>
                <dt>assumed</dt>
                <dd>
                  Its aim is off by {MODEL.aim} pixels of the picture, a look takes {MODEL.think} s and more for more tokens, a person {MODEL.person} s
                </dd>
                <dt>simplified</dt>
                <dd>The agent follows a fixed plan and always knows what it wants. A real model can also misunderstand the page. The app, its delays and every click are worked out for real</dd>
              </dl>
            </section>
          </div>
        </>
      )}
    </VisualizerPage>
  );
}

/* ── What happens at one moment ──────────────────────────────────────── */

const stateAt = (run: ComputerRun, now: number): ScreenState => run.screens.findLast((s) => s.at <= now)!.state;
const isMiss = (s: ComputerStep) => (s.kind === "click" && s.hit !== s.target) || (s.kind === "type" && s.lost);
const nameOf = (id: string) => ({ new: "New expense", ticked: "the tick box", send: "Send", close: "the ✕", amount: "the amount", category: "the category", day: "the date" })[id] ?? id.replace("category ", "").replace("day ", "day ");

function say(s: ComputerStep): string {
  switch (s.kind) {
    case "look":
      return s.saw.page === "loading" ? "Looks: still loading" : "Looks";
    case "wait":
      return "Waits";
    case "zoom":
      return `Close-up of ${nameOf(s.target)}`;
    case "click":
      return s.hit === s.target ? `Clicks ${nameOf(s.target)}` : `Misses ${nameOf(s.target)}`;
    case "type":
      return s.lost ? "Types, but nowhere" : "Types 48.50";
    case "ask":
      return s.wrong.length ? `Person: ${s.wrong.map((f) => FIELD_NAMES[f]).join(", ")} wrong` : "Person: all fine";
  }
}

function Doing({ run, now }: { run: ComputerRun; now: number }) {
  const step = run.steps.find((s) => s.to > now);
  return (
    <>
      <b>{now.toFixed(1)} s</b> · {step ? say(step) : "Done"}
    </>
  );
}

function Ending({ run }: { run: ComputerRun }) {
  const wrong = wrongFields(run.values).map((f) => FIELD_NAMES[f]);
  return (
    <>
      <b>{run.outcome === "right" ? "Sent, and all right" : run.outcome === "wrong" ? `Sent with a mistake: ${wrong.join(", ")}` : "Gave up"}</b> after {run.seconds.toFixed(1)} s and {whole(run.tokens)} tokens
    </>
  );
}

/* ── The screen ──────────────────────────────────────────────────────── */

const Drawing = React.memo(function Drawing({ state, named = false }: { state: ScreenState; named?: boolean }) {
  const y = state.banner ? BANNER : 0;
  const { values } = state;
  const boxes = boxesOf(state);
  const field = (id: "amount" | "day" | "category", label: string, value: string) => {
    const b = boxes.find((x) => x.id === id)!;
    return (
      <g key={id}>
        <text x={b.x} y={b.y - 12}>
          {label}
        </text>
        <rect className="cu-box" data-focus={(id === "amount" && state.focus) || state.open === id ? "" : undefined} x={b.x} y={b.y} width={b.w} height={b.h} />
        <text className={value ? "cu-strong" : "cu-dim"} x={b.x + 12} y={b.y + 26}>
          {value || "–"}
        </text>
      </g>
    );
  };
  const button = (id: string, label: string, main = false) => {
    const b = boxes.find((x) => x.id === id)!;
    return (
      <g key={id}>
        <rect className={main ? "cu-main" : "cu-box"} x={b.x} y={b.y} width={b.w} height={b.h} />
        <text className={main ? "cu-on-main" : "cu-strong"} x={b.x + b.w / 2} y={b.y + b.h / 2 + 6} textAnchor="middle">
          {label}
        </text>
      </g>
    );
  };
  return (
    <>
      <rect className="cu-side" x={0} y={0} width={250} height={SCREEN.height} />
      <text className="cu-big" x={36} y={52}>
        Expenses
      </text>
      {["Overview", "My expenses", "Trips", "Reports", "Settings"].map((n, i) => (
        <text key={n} className={i === 1 ? "cu-strong" : undefined} x={36} y={120 + i * 44}>
          {n}
        </text>
      ))}
      {state.page === "list" ? (
        <>
          <text className="cu-big" x={340} y={130}>
            My expenses
          </text>
          {button("export", "Export")}
          {button("new", "New expense", true)}
          {[["3 March", "Train to Basel", "62.00"], ["5 March", "Lunch", "18.20"], ["9 March", "Paper", "7.90"]].map((r, i) => (
            <g key={r[1]}>
              <line className="cu-hair" x1={340} x2={1220} y1={190 + i * 56} y2={190 + i * 56} />
              <text x={340} y={225 + i * 56}>
                {r[0]}
              </text>
              <text x={520} y={225 + i * 56}>
                {r[1]}
              </text>
              <text x={1220} y={225 + i * 56} textAnchor="end">
                {r[2]}
              </text>
            </g>
          ))}
        </>
      ) : null}
      {state.page === "loading" ? (
        <text x={735} y={410} textAnchor="middle">
          Loading …
        </text>
      ) : null}
      {state.page === "sent" ? (
        <>
          <text className="cu-big" x={735} y={330} textAnchor="middle">
            Sent
          </text>
          <text x={735} y={370} textAnchor="middle">
            {values.amount || "no amount"} · {values.category || "no category"} · {values.day ? `${values.day} March` : "no date"} · {values.ticked ? "receipt attached" : "no receipt"}
          </text>
        </>
      ) : null}
      {state.page === "form" ? (
        <>
          {state.banner ? (
            <>
              <rect className="cu-banner" x={250} y={0} width={SCREEN.width - 250} height={BANNER + 14} />
              <text x={340} y={32}>
                Reports are due on Friday.
              </text>
            </>
          ) : null}
          <text className="cu-big" x={340} y={120 + y}>
            New expense
          </text>
          {field("amount", "Amount", values.amount)}
          {field("day", "Date", values.day ? `${values.day} March` : "")}
          {field("category", "Category", values.category)}
          <rect className="cu-box" x={340} y={520 + y} width={16} height={16} />
          {values.ticked ? <path className="cu-tick" d={`M343 ${528 + y}l4 5l7 -10`} /> : null}
          <text x={370} y={534 + y}>
            Receipt attached
          </text>
          {button("discard", "Discard")}
          {button("send", "Send", true)}
          {state.open === "category" ? (
            <>
              <rect className="cu-box" x={340} y={354 + y} width={260} height={CATEGORIES.length * 28} />
              {CATEGORIES.map((c, i) => (
                <text key={c} className="cu-strong" x={352} y={374 + i * 28 + y}>
                  {c}
                </text>
              ))}
            </>
          ) : null}
          {state.open === "day" ? (
            <>
              <rect className="cu-box" x={694} y={254 + y} width={271} height={160} />
              {boxes
                .filter((b) => b.drawn)
                .map((b) => (
                  <text key={b.id} className="cu-day cu-strong" x={b.x + b.w / 2} y={b.y + 19} textAnchor="middle">
                    {b.id.slice(4)}
                  </text>
                ))}
            </>
          ) : null}
        </>
      ) : null}
      {state.popup && state.page !== "sent" ? (
        <>
          <rect className="cu-box" x={POPUP.x} y={POPUP.y} width={POPUP.w} height={POPUP.h} />
          <path className="cu-tick" d={`M${POPUP.x + POPUP.w - 28} ${POPUP.y + 16}l12 12m0 -12l-12 12`} />
          <text className="cu-big" x={POPUP.x + POPUP.w / 2} y={POPUP.y + 165} textAnchor="middle">
            How do you like this app?
          </text>
          <text x={POPUP.x + POPUP.w / 2} y={POPUP.y + 205} textAnchor="middle">
            It takes only a minute.
          </text>
        </>
      ) : null}
      {named
        ? boxes.filter((b) => !b.drawn && b.id !== "popup").map((b) => <rect key={b.id} className="cu-named" x={b.x - 3} y={b.y - 3} width={b.w + 6} height={b.h + 6} />)
        : null}
    </>
  );
});

const START = { x: 760, y: 620 };

function ScreenFigure({ run, now, design }: { run: ComputerRun; now: number; design: ComputerDesign }) {
  const state = stateAt(run, now);
  const clicks = run.steps.filter((s) => s.kind === "click");
  const done = clicks.filter((c) => c.to <= now);
  const at = done.at(-1) ?? START;
  const opened = run.screens.findLast((s, i) => s.at <= now && s.state.page !== run.screens[i - 1]?.state.page)!.at;
  // The pointer sets off while the agent decides, and arrives with the click.
  const next = clicks[done.length];
  const p = next ? Math.min(1, Math.max(0, (now - next.from + 0.5) / 0.75)) : 0;
  const ease = p * p * (3 - 2 * p);
  const x = at.x + (next ? (next.x - at.x) * ease : 0);
  const y = at.y + (next ? (next.y - at.y) * ease : 0);
  const zoom = run.steps.find((s) => s.kind === "zoom" && s.from <= now && s.to > now);
  const target = p > 0 && next ? boxesOf(state).find((b) => b.id === next.target) : undefined;
  const byName = target && design.sees !== "picture" && !target.drawn;
  const small = target && Math.min(target.w, target.h) < 36;
  const spread = target && !byName ? (2 * aimError(design.width)) / (design.zoom && small ? ZOOM : 1) : 0;
  const crop = zoom && boxesOf(state).find((b) => b.id === (zoom as { target: string }).target);
  const [cw, ch] = [SCREEN.width / ZOOM, SCREEN.height / ZOOM];
  return (
    <div className="viz-figure">
      <h2 className="viz-figure-title">
        The screen <span className="tag">simulated</span>
      </h2>
      <ul className="viz-legend">
        <li data-cu="hit">click</li>
        <li data-cu="miss">missed what it meant</li>
        <li data-cu="aim">95% of its clicks land in here</li>
      </ul>
      <svg className="cu-screen" viewBox={`0 0 ${SCREEN.width} ${SCREEN.height}`} role="img" aria-label={`The app. Page: ${state.page}. Amount ${state.values.amount || "empty"}, category ${state.values.category || "empty"}, day ${state.values.day || "empty"}, ${state.values.ticked ? "ticked" : "not ticked"}${state.popup ? ". A pop-up covers the form" : ""}`}>
        <Drawing state={state} />
        {done.filter((c) => c.to > opened).map((c, i) => (
          <circle key={i} className="cu-dot" data-miss={isMiss(c) ? "" : undefined} cx={c.x} cy={c.y} r={6} />
        ))}
        {target && spread ? <circle className="cu-aim" cx={target.x + target.w / 2} cy={target.y + target.h / 2} r={spread * 1.22} /> : null}
        {crop ? <rect className="cu-crop" x={Math.max(2, Math.min(SCREEN.width - cw - 2, crop.x + crop.w / 2 - cw / 2))} y={Math.max(2, Math.min(SCREEN.height - ch - 2, crop.y + crop.h / 2 - ch / 2))} width={cw} height={ch} /> : null}
        <path className="cu-pointer" d={`M${x.toFixed(1)} ${y.toFixed(1)}l0 27l7 -6l5 11l5 -2l-5 -11l9 -1z`} />
      </svg>
      <p className="viz-axis-text">Its task: 48.50 for travel on 14 March, with the receipt, then send.</p>
    </div>
  );
}

function SeenFigure({ run, now, design }: { run: ComputerRun; now: number; design: ComputerDesign }) {
  const id = React.useId();
  const looks = run.steps.filter((s) => s.kind === "look" && s.from <= now);
  const last = looks.at(-1) as Extract<ComputerStep, { kind: "look" }> | undefined;
  const age = last ? Math.min(now, run.seconds) - last.from : 0;
  return (
    <div className="viz-figure">
      <h2 className="viz-figure-title">Its last look</h2>
      <div className="cu-seen">
        {!last ? null : design.sees === "list" ? (
          <ul className="cu-names">
            {["menu Overview", "menu My expenses", "menu Trips", "menu Reports", "menu Settings"].map((n) => (
              <li key={n}>{n}</li>
            ))}
            {boxesOf(last.saw)
              .filter((b) => !b.drawn && b.id !== "popup")
              .map((b) => (
                <li key={b.id} data-on="">
                  {b.id} {b.x},{b.y}
                </li>
              ))}
          </ul>
        ) : (
          <svg className="cu-screen" viewBox={`0 0 ${SCREEN.width} ${SCREEN.height}`} role="img" aria-label="The picture the agent got last, as sharp as it was">
            <filter id={id}>
              <feGaussianBlur stdDeviation={(SCREEN.width / design.width - 1) * 2.2 + 0.01} />
            </filter>
            <g filter={design.width < SCREEN.width ? `url(#${id})` : undefined}>
              <Drawing state={last.saw} />
            </g>
            {design.sees === "both" ? <NamedBoxes state={last.saw} /> : null}
          </svg>
        )}
      </div>
      <p className="viz-axis-text">
        {age.toFixed(1)} s old. {design.sees === "list" ? "Names and positions." : design.sees === "both" ? "Framed: named in the list." : `${design.width} × ${(design.width * SCREEN.height) / SCREEN.width} pixels.`} It acts on this, not on the screen.
      </p>
    </div>
  );
}

const NamedBoxes = ({ state }: { state: ScreenState }) => (
  <>
    {boxesOf(state)
      .filter((b) => !b.drawn && b.id !== "popup")
      .map((b) => (
        <rect key={b.id} className="cu-named" x={b.x - 3} y={b.y - 3} width={b.w + 6} height={b.h + 6} />
      ))}
  </>
);

function LogFigure({ run, now }: { run: ComputerRun; now: number }) {
  const shown = run.steps.map((s, i) => ({ s, i })).filter(({ s }) => s.kind !== "wait" && s.from <= now);
  return (
    <div className="viz-figure">
      <h2 className="viz-figure-title">What it does</h2>
      <ol className="cu-log">
        {shown.slice(-10).map(({ s, i }) => (
          <li key={i} data-bad={isMiss(s) && s.to <= now ? "" : undefined}>
            <span>{s.from.toFixed(1)} s</span>
            <span>{s.to > now && s.kind === "click" ? `Goes to ${nameOf(s.target)}` : say(s)}</span>
            <span>{"tokens" in s ? s.tokens : ""}</span>
          </li>
        ))}
      </ol>
      <p className="viz-axis-text">On the right: tokens. Clicking takes none.</p>
    </div>
  );
}

/* ── Aim, mistakes and sizes ─────────────────────────────────────────── */

const SHOTS = Array.from({ length: 200 }, ((random) => () => [gaussian(random), gaussian(random)] as const)(seededRandom(4)));

function AimFigure({ design }: { design: ComputerDesign }) {
  const error = design.sees !== "picture" ? 0 : aimError(design.width) / (design.zoom ? ZOOM : 1);
  const k = 3;
  const chance = hitChance(16, 16, error);
  return (
    <div className="viz-figure">
      <h2 className="viz-figure-title">200 clicks at the tick box</h2>
      <svg className="cu-shots" viewBox="0 0 400 210" role="img" aria-label={`${percent(chance)} of the clicks land in the box`}>
        <rect className="cu-box" x={200 - 8 * k} y={105 - 8 * k} width={16 * k} height={16 * k} />
        {SHOTS.map(([dx, dy], i) => (
          <circle key={i} className="cu-dot" data-miss={Math.abs(dx * error) > 8 || Math.abs(dy * error) > 8 ? "" : undefined} cx={200 + dx * error * k} cy={105 + dy * error * k} r={2.4} />
        ))}
        <text x={392} y={20} textAnchor="end">
          {percent(chance)} hit
        </text>
      </svg>
      <p className="viz-axis-text">{error ? `Off by about ${error.toFixed(1)} pixels of the screen, ${design.zoom ? "with a close-up" : `${MODEL.aim} of its picture`}.` : "The list gives the exact place."}</p>
    </div>
  );
}

function FieldsFigure({ tally }: { tally: ComputerTally }) {
  return (
    <div className="viz-figure">
      <h2 className="viz-figure-title">What is wrong in the forms it sent</h2>
      <dl className="cu-fields">
        {(Object.keys(FIELD_NAMES) as Field[]).map((f) => (
          <div key={f}>
            <dt>{FIELD_NAMES[f]}</dt>
            <dd>{percent(tally.fields[f])}</dd>
            <span className="prob-track">
              <span className="cu-bar" style={{ width: percent(tally.fields[f], 1) }} />
            </span>
          </div>
        ))}
      </dl>
      <p className="viz-axis-text">Of 300 runs. One form can have several mistakes.</p>
    </div>
  );
}

function SizesFigure({ rows, design }: { rows: readonly { readonly width: number; readonly zoom: boolean; readonly tally: ComputerTally }[]; design: ComputerDesign }) {
  const [slowest, most] = [Math.max(...rows.map((r) => r.tally.seconds)), Math.max(...rows.map((r) => r.tally.tokens))];
  const bar = (share: number) => (
    <span className="prob-track">
      <span className="cu-bar" style={{ width: `${share * 100}%` }} />
    </span>
  );
  return (
    <div className="viz-figure">
      <h2 className="viz-figure-title">
        Your agent with other pictures <span className="tag">simulated</span>
      </h2>
      <table className="cu-table">
        <thead>
          <tr>
            {["picture", "forms right", "time for a form", "tokens for a form"].map((h) => (
              <th key={h} scope="col">
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map(({ width, zoom, tally }) => (
            <tr key={`${width}${zoom}`} data-on={width === design.width && zoom === design.zoom ? "" : undefined}>
              <th scope="row">
                {width.toLocaleString("en-US")} px{zoom ? " and close-ups" : ""}
              </th>
              <td>
                {percent(tally.right)}
                {bar(tally.right)}
              </td>
              <td>
                {tally.seconds.toFixed(1)} s{bar(tally.seconds / slowest)}
              </td>
              <td>
                {whole(tally.tokens)}
                {bar(tally.tokens / most)}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="viz-axis-text">
        {design.sees === "list" ? "With the list alone, the picture does not matter." : `All else as you set it. A wrong value is noticed with ${PICTURE_WIDTHS.map((w) => percent(readsChance(w))).join(", ")}, since the print is small.`}
      </p>
    </div>
  );
}
