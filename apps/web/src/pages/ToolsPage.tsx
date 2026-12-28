import * as React from "react";
import { chooseTool, prepareTools, rightTool, runTools, TOOL_APPS, TOOL_CHOICE, TOOL_REQUESTS, type CatalogueTool, type ToolChoice, type ToolDesign, type ToolLoading, type ToolRun, type ToolWording } from "@glassbox/inference-core";
import { Segmented, Slider } from "../components/controls";
import { Lesson, type LessonStep } from "../components/Lesson";
import { PlayerBar, usePlayer } from "../components/motion";
import { useTooltip } from "../components/Tooltip";
import { VisualizerPage } from "../components/VisualizerPage";
import { EXERCISES } from "../practice-files";
import { along } from "../study/journey";
import { go } from "../study/route";
import { TOOLS_STAGE } from "../study/tools";
import "./viz.css";
import "./tools.css";

const OPENING: ToolDesign = { connected: 200, wording: "vague", merged: false, loading: "all", k: 5 };
const STEPS = 8;
const LEAST = TOOL_CHOICE.neededApps * TOOL_CHOICE.perApp;
const MOST = TOOL_APPS.length * TOOL_CHOICE.perApp;
const MOST_K = 20;
const GOAL = { right: 0.9, cost: 10_500, abilities: 180 };
const GUIDE = 13;
const pct = (x: number, digits = 0) => `${(x * 100).toFixed(digits)}%`;
const n = (x: number) => Math.round(x).toLocaleString("en-US");
const same = (a: object, b: object) => JSON.stringify(a) === JSON.stringify(b);
const clamp = (x: number) => Math.min(1, Math.max(0, x));
/** 0 before `from`, 1 after `to`. */
const part = (t: number, from: number, to: number) => clamp((t - from) / (to - from));
/** When each part of the story happens, on the clock from 0 to 1. */
const SCAN = [0.06, 0.36] as const;
const LOAD = [0.38, 0.56] as const;
const PICK = [0.58, 0.7] as const;
const RUN = [0.76, 0.98] as const;

export function ToolsPage({ tab }: { tab: string | null }) {
  const player = usePlayer(9);
  const [design, setDesign] = React.useState<ToolDesign>(OPENING);
  const [steps, setSteps] = React.useState(STEPS);
  const [temperature, setTemperature] = React.useState<number>(TOOL_CHOICE.temperature);
  const [follow, setFollow] = React.useState(0);
  /** A request the reader typed. Nobody knows its right tool. */
  const [typed, setTyped] = React.useState<string | null>(null);
  // A changed setting shows its result at once; another request and examples are played.
  const change = (patch: Partial<ToolDesign>) => (player.finish(), setDesign((d) => ({ ...d, ...patch })));
  const watch = (request: number) => (setTyped(null), setFollow(request), player.show(0, 1));

  const result = React.useMemo(() => runTools(design, steps, temperature), [design, steps, temperature]);
  const exam = React.useMemo(() => runTools(design, STEPS), [design]);
  const { index } = prepareTools(design);
  const text = typed ?? TOOL_REQUESTS[follow]!.text;
  const choice = React.useMemo(() => chooseTool(index, text, design, temperature), [index, text, design, temperature]);
  const right = typed === null ? rightTool(index, TOOL_REQUESTS[follow]!) : undefined;
  const run = result.runs[follow]!;

  const preset = (label: string, d: Partial<ToolDesign>, request = 0, runSteps = STEPS) => {
    const goal = { ...OPENING, ...d };
    return {
      label,
      run: () => (setDesign(goal), setSteps(runSteps), setTemperature(TOOL_CHOICE.temperature), watch(request)),
      on: same(design, goal) && follow === request && typed === null && steps === runSteps && temperature === TOOL_CHOICE.temperature,
    };
  };

  const goals = [
    { text: `the right choice in ${pct(GOAL.right)} of steps`, now: pct(exam.right, 1), ok: exam.right >= GOAL.right },
    { text: `a run costs at most ${n(GOAL.cost)} tokens`, now: n(exam.cost), ok: exam.cost <= GOAL.cost },
    { text: `it can do at least ${GOAL.abilities} different things`, now: n(exam.abilities), ok: exam.abilities >= GOAL.abilities },
  ];

  const lesson: LessonStep[] = [
    {
      title: "Every tool is something to read",
      body: (
        <>
          <p>
            A model cannot see your tools. It reads a <b>definition</b> of each one: a name, a description and the inputs. By default, all of them are sent in every step.
          </p>
          <p>With more tools, there are more look-alikes to mix up, and more tokens to pay for.</p>
        </>
      ),
      tries: [preset("48 tools", { connected: 48 }), preset("200 tools", {})],
      watch: "With 48 tools, 96.5% of choices are right. With 200 it is 71.5%: to the model, create_call from the sales app looks just like create_event, so it takes either. The definitions grow from 1,987 to 8,291 tokens.",
    },
    {
      title: "Say what the tool is for",
      body: (
        <>
          <p>
            “Creates events.” says little. A good description uses the words a user would say, and a name that starts with the <b>app</b> keeps twins apart.
          </p>
          <p>
            Some tools really do the same job. Three of them find a guide, and even you could not tell which one has it. <b>Join</b> them, and let code look in all three places.
          </p>
        </>
      ),
      tries: [preset("Vague", {}, GUIDE), preset("Clear", { wording: "clear" }, GUIDE), preset("Clear and joined", { wording: "clear", merged: true }, GUIDE)],
      watch: "The coffee machine guide is found 33% of the time, then 77%, then 93%. Over all requests, clear text alone lifts the right choice from 71.5% to 87.4%.",
    },
    {
      title: "Search first, load a few",
      body: (
        <>
          <p>
            Instead of sending everything, search the definitions and load only the best <b>k</b>. The search here compares words. If it misses the right tool, the model never sees it.
          </p>
          <p>Too few and the tool is missing. Too many and the look-alikes are back.</p>
        </>
      ),
      tries: [
        preset("Vague, 5", { loading: "append" }),
        preset("Clear, 5", { wording: "clear", loading: "append" }),
        preset("Clear, 10", { wording: "clear", loading: "append", k: 10 }),
        preset("Clear, 20", { wording: "clear", loading: "append", k: 20 }),
      ],
      watch: "Searching vague text fails: 27.6% right. Users do not say “creates events”. With clear text it is 83.2% at 5 tools, 90.7% at 10, and 88.2% at 20.",
    },
    {
      title: "Add tools, do not swap them",
      body: (
        <>
          <p>
            A provider keeps the start of your prompt for the next step, at about a tenth of the price. That is <b>prompt caching</b>. It works up to the first token that changed.
          </p>
          <p>Definitions stand at the very front. Swap them, and everything behind them is new again. Add them at the end instead, and nothing before them changes.</p>
        </>
      ),
      tries: [
        preset("All tools", { wording: "clear", k: 10 }),
        preset("Swap in 10", { wording: "clear", loading: "swap", k: 10 }),
        preset("Add 10", { wording: "clear", loading: "append", k: 10 }),
      ],
      watch: "Solid is paid in full, pale comes from the cache. A run costs 24,394 with all tools. Swapping sends far less but costs more: 26,777. Adding costs 10,369.",
    },
    {
      title: "Small errors multiply",
      body: (
        <>
          <p>
            An agent makes many choices in a row. A run is only right if <b>every</b> step is, so the chances multiply.
          </p>
          <p>That is why agents need a way back: a clear error from the tool, a second search, and a check at the end.</p>
        </>
      ),
      tries: [
        preset("1 step", { wording: "clear", loading: "append", k: 10 }, 0, 1),
        preset("4 steps", { wording: "clear", loading: "append", k: 10 }, 0, 4),
        preset("8 steps", { wording: "clear", loading: "append", k: 10 }, 0, 8),
      ],
      watch: "Each step is right about 91% of the time. A run of one step is right 91% of the time, four steps 69%, and eight steps only 46%.",
    },
  ];

  const at = player.t;
  const best = choice.chances.reduce((top, chance, i) => (chance > (choice.chances[top] ?? -1) ? i : top), 0);
  const bestTool = index.tools[choice.loaded[best] ?? -1];
  const picksNone = !bestTool || choice.noTool > choice.chances[best]!;
  const second = choice.chances.findIndex((chance, i) => i !== best && Math.abs(chance - (choice.chances[best] ?? 0)) < 1e-6);
  const twin = second < 0 ? undefined : index.tools[choice.loaded[second]!];
  const story =
    at < SCAN[0] ? (
      <>A request comes in</>
    ) : design.loading === "all" && at < LOAD[1] ? (
      <>
        All <b>{index.tools.length}</b> definitions go into the prompt
      </>
    ) : at < SCAN[1] ? (
      <>The search compares the request with every definition</>
    ) : at < LOAD[1] ? (
      <>
        The best <b>{choice.loaded.length}</b> are loaded
      </>
    ) : at < PICK[1] ? (
      <>The model reads them and chooses</>
    ) : at < RUN[0] || steps === 1 ? (
      picksNone ? (
        <>
          Most likely it uses <b>no tool</b>
        </>
      ) : (
        <>
          {twin ? "It cannot tell apart" : "Most likely it picks"} <b>{bestTool.name}</b>
          {twin ? (
            <>
              {" "}
              and <b>{twin.name}</b>
            </>
          ) : null}
        </>
      )
    ) : at < RUN[1] ? (
      <>The run goes on, and every step sends the prompt again</>
    ) : (
      <>
        This run costs <b>{n(run.cost)}</b> full-price tokens
      </>
    );

  return (
    <VisualizerPage
      route="tool-selection"
      tab={tab}
      name="Tool selection"
      title="Two hundred tools, and it needs just one."
      lede="An agent reads its tools before it uses them. Follow a request to the tool it picks, and see what helps: better words, fewer tools, or both."
      code={{
        title: "Find the right few tools, in plain Python",
        body: (
          <>
            <code>shortlist</code> keeps the best tools, <code>chances</code> turns scores into a choice, <code>merge</code> joins look-alikes, and two cost functions show why adding beats swapping. This is the
            reference answer to the exercise in the Practice tab, so try that first if you want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.toolSelection}
      questions={TOOLS_STAGE.questions}
      compute={TOOLS_STAGE.compute}
    >
      {(learning) => (
        <>
          <div className="lab" data-learning={learning ? "" : undefined}>
            <aside className="panel controls" aria-label="The tools and how they are loaded">
              <Slider label="Tools connected" value={design.connected} min={LEAST} max={MOST} step={TOOL_CHOICE.perApp} onChange={(connected) => change({ connected })} hint="The requests only need the first 48." />
              <Segmented<ToolWording>
                label="Names and descriptions"
                value={design.wording}
                options={[
                  { value: "vague", label: "Vague" },
                  { value: "clear", label: "Clear" },
                ]}
                onChange={(wording) => change({ wording })}
              />
              <div className="ctl" role="group" aria-label="Tools that do the same job">
                <div className="ctl-head">
                  <span>Same job, three tools</span>
                </div>
                <div className="tries">
                  <button type="button" className="try" aria-pressed={design.merged} onClick={() => change({ merged: !design.merged })}>
                    Join them into one
                  </button>
                </div>
              </div>
              <Segmented<ToolLoading>
                label="In each step, send"
                value={design.loading}
                options={[
                  { value: "all", label: "All" },
                  { value: "swap", label: "Swap k", title: "Search, and replace the tools at the front of the prompt" },
                  { value: "append", label: "Add k", title: "Search, and add the new tools at the end of the prompt" },
                ]}
                onChange={(loading) => change({ loading })}
              />
              <Slider label="Tools to load · k" value={design.k} min={1} max={MOST_K} onChange={(k) => change({ k, ...(design.loading === "all" ? { loading: "append" as const } : {}) })} />
              <Slider label="Steps in a run" value={steps} min={1} max={12} onChange={(v) => (player.finish(), setSteps(v))} />
              <Slider
                label="How easily it mixes tools up"
                value={Math.round(temperature * 100)}
                min={2}
                max={10}
                display={temperature.toFixed(2)}
                hint="Assumed: the temperature of the choice."
                onChange={(v) => (player.finish(), setTemperature(v / 100))}
              />
              <div className="tries">
                <button type="button" className="try" onClick={() => preset("", {}).run()}>
                  Reset
                </button>
              </div>
            </aside>

            <section className="viz-main" aria-label="One request, and a whole run">
              <PlayerBar player={player} label="Follow one request">
                {story}
              </PlayerBar>
              <PickFigure
                text={text}
                onText={(value) => (player.finish(), setTyped(value))}
                tools={index.tools}
                choice={choice}
                right={right}
                all={design.loading === "all"}
                t={at}
              />
              <dl className="viz-stats">
                <div data-status={result.right < 0.8 ? "bad" : undefined}>
                  <dt>Right choice</dt>
                  <dd>
                    {pct(result.right, 1)}
                    <small>of steps, all requests</small>
                  </dd>
                </div>
                <div data-status={result.found < 0.8 ? "bad" : undefined}>
                  <dt>Right tool loaded</dt>
                  <dd>
                    {pct(result.found, 0)}
                    <small>{design.loading === "all" ? "everything is" : "found by the search"}</small>
                  </dd>
                </div>
                <div data-status={result.whole < 0.2 ? "bad" : undefined}>
                  <dt>Whole run right</dt>
                  <dd>
                    {pct(result.whole, result.whole < 0.1 ? 1 : 0)}
                    <small>
                      all {steps} {steps === 1 ? "step" : "steps"}
                    </small>
                  </dd>
                </div>
                <div data-status={result.cost > 20_000 ? "bad" : undefined}>
                  <dt>Cost of a run</dt>
                  <dd>
                    {n(result.cost)}
                    <small>full-price tokens, average</small>
                  </dd>
                </div>
              </dl>
              <RunFigure run={run} t={at} first={follow} typed={typed !== null} />
              <RequestsFigure each={result.each} follow={typed === null ? follow : null} onFollow={watch} />
              <Curves design={design} steps={steps} temperature={temperature} />
            </section>

            {learning ? <Lesson label="Lesson: tool selection" steps={lesson} onClose={() => go("tool-selection")} /> : null}
          </div>
          <div className="below">
            <section className="panel" aria-labelledby="tool-goals">
              <h2 id="tool-goals">
                Many tools, few mistakes: {goals.filter((g) => g.ok).length} of {goals.length} goals met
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
              <p className="viz-axis-text">
                Always tested with runs of {STEPS} steps and a temperature of {TOOL_CHOICE.temperature}. Once you pass, ask what a tool you never use costs you.
              </p>
            </section>
            <section className="panel" aria-labelledby="tool-paper">
              <h2 id="tool-paper">What is behind the numbers</h2>
              <dl className="viz-facts">
                <dt>the search</dt>
                <dd>Compares words, and counts rare ones more. It ignores plural endings and knows no other forms</dd>
                <dt>the model</dt>
                <dd>Scored the same way, but it also knows that “meeting” and “event” mean the same, from a small list. Real models understand far more</dd>
                <dt>assumed</dt>
                <dd>
                  Chance of a tool = e<sup>score ÷ {temperature.toFixed(2)}</sup>, as a share of all loaded tools. “No tool” counts as a score of {TOOL_CHOICE.noTool}. Cached tokens cost a tenth
                </dd>
                <dt>tokens</dt>
                <dd>A quarter of the characters in the definition. Real definitions are often several times longer</dd>
                <dt>left out</dt>
                <dd>The cost of the search itself, wrong inputs to the right tool, and a second try after an error</dd>
              </dl>
            </section>
          </div>
        </>
      )}
    </VisualizerPage>
  );
}

/* ── One request: search, load, choose ───────────────────────────────── */

const APP_W = 86;
const APP_H = 61;
const CELL = 18.5;
const PROMPT = { x: 456, w: 304 };
const ROW = 32;
const FH = 306;
const place = (slot: number) => {
  const app = Math.floor(slot / 8);
  const cell = slot % 8;
  return { x: (app % 5) * APP_W + (cell % 4) * CELL, y: Math.floor(app / 5) * APP_H + 15 + Math.floor(cell / 4) * CELL };
};
/** The place of every tool that can be connected, by its clear name. */
const SLOT = new Map(prepareTools({ connected: MOST, wording: "clear", merged: false }).index.tools.map((tool, i) => [tool.id, i]));
const slotOf = (tool: CatalogueTool) => SLOT.get(tool.covers[0]!)!;

function PickFigure({ text, onText, tools, choice, right, all, t }: { text: string; onText: (text: string) => void; tools: readonly CatalogueTool[]; choice: ToolChoice; right: number | null | undefined; all: boolean; t: number }) {
  const tip = useTooltip();
  const [here, setHere] = React.useState<number | null>(null);
  const bySlot = React.useMemo(() => new Map(tools.map((tool, i) => [slotOf(tool), i])), [tools]);
  const scanned = part(t, ...SCAN) * MOST;
  const [from, to] = all ? [SCAN[0], LOAD[1]] : LOAD;
  // Tools leave one after the other, and each takes a third of the time to arrive.
  const arrival = (order: number) => clamp((part(t, from, to) - (order / Math.max(1, choice.loaded.length)) * 0.67) / 0.33);
  const picked = part(t, ...PICK);
  const topScore = Math.max(0.001, ...choice.wordScores);

  const byChance = choice.loaded.map((tool, order) => ({ tool, order, chance: choice.chances[order]! })).sort((a, b) => b.chance - a.chance);
  const shown = byChance.slice(0, 6);
  const rightRow = byChance.find((r) => r.tool === right);
  if (rightRow && !shown.includes(rightRow)) shown[5] = rightRow;
  const others = byChance.filter((r) => !shown.includes(r));
  const rowY = (row: number) => 34 + row * ROW;
  const tokens = choice.loaded.reduce((sum, i) => sum + tools[i]!.tokens, 0);
  const missing = typeof right === "number" && right >= 0 && !choice.loaded.includes(right);
  const describe = (slot: number) => {
    const i = bySlot.get(slot);
    if (i === undefined) return "not connected";
    const tool = tools[i]!;
    return `${tool.name}: “${tool.description}” Shares words with the request: ${choice.wordScores[i]!.toFixed(2)}`;
  };
  const inspected = here === null ? undefined : bySlot.get(here);
  const detail = inspected ?? (typeof right === "number" && right >= 0 ? right : byChance[0]?.tool);
  const tool = detail === undefined ? undefined : tools[detail];

  const rows = [
    ...shown.map((r) => ({ key: tools[r.tool]!.id, label: tools[r.tool]!.name, chance: r.chance, here: arrival(r.order), right: r.tool === right, soft: false })),
  ];
  const summary = typeof right === "number" ? (missing ? "The right tool was not loaded." : `Chance of the right tool: ${pct(rightRow?.chance ?? 0)}.`) : right === null ? `No tool fits. Chance that it uses none: ${pct(choice.noTool)}.` : "";
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <label className="viz-figure-title" htmlFor="tool-request">
        The request. Pick one below, or type your own
      </label>
      <input id="tool-request" className="query-input" type="text" maxLength={120} value={text} onChange={(e) => onText(e.target.value)} autoComplete="off" />
      <ul className="viz-legend" style={{ marginTop: 14 }}>
        <li data-tool="loaded">sent to the model</li>
        {right === undefined ? null : right === null ? <li data-key="plain">no tool fits this one</li> : <li data-tool="right">the right tool</li>}
        {all ? null : <li data-tool="score">found by the search, stronger is better</li>}
      </ul>
      <svg style={{ overflow: "visible" }} viewBox={`-3 -2 ${PROMPT.x + PROMPT.w + 5} ${FH + 4}`} role="group" aria-label={`${tools.length} tools, ${choice.loaded.length} of them in the prompt. ${summary}`}>
        <g
          className="tool-grid"
          role="slider"
          tabIndex={0}
          aria-label="Look at one tool"
          aria-valuemin={1}
          aria-valuemax={MOST}
          aria-valuenow={(here ?? 0) + 1}
          aria-valuetext={describe(here ?? 0)}
          onBlur={() => setHere(null)}
          onKeyDown={(e) => {
            const slot = here ?? 0;
            const col = Math.floor(slot / 8) % 5 * 4 + (slot % 4);
            const row = Math.floor(slot / 40) * 2 + (slot % 8 > 3 ? 1 : 0);
            const [dx, dy] = { ArrowRight: [1, 0], ArrowLeft: [-1, 0], ArrowDown: [0, 1], ArrowUp: [0, -1] }[e.key] ?? [0, 0];
            if (!dx && !dy) return;
            e.preventDefault();
            const [c, r] = [Math.min(19, Math.max(0, col + dx!)), Math.min(9, Math.max(0, row + dy!))];
            setHere(Math.floor(r / 2) * 40 + Math.floor(c / 4) * 8 + (r % 2) * 4 + (c % 4));
          }}
        >
          {TOOL_APPS.map((app, a) => {
            const { x, y } = place(a * 8);
            return (
              <text key={app.id} className="tool-app" data-off={(a + 1) * 8 > (Math.max(...bySlot.keys()) + 1) ? "" : undefined} x={x} y={y - 5}>
                {app.name}
              </text>
            );
          })}
          {Array.from({ length: MOST }, (_, slot) => {
            const { x, y } = place(slot);
            const i = bySlot.get(slot);
            const order = i === undefined ? -1 : choice.loaded.indexOf(i);
            const loaded = order >= 0 && arrival(order) > 0;
            const score = i === undefined || all || slot >= scanned ? 0 : choice.wordScores[i]! / topScore;
            return (
              <g key={slot} onPointerMove={tip.show(describe(slot))} onPointerLeave={tip.hide}>
                <rect className="tool-cell" data-off={i === undefined ? "" : undefined} data-loaded={loaded ? "" : undefined} x={x} y={y} width={14} height={14} style={!loaded && score > 0 ? { fill: `color-mix(in srgb, var(--anatomy-strong) ${Math.round(15 + 75 * score)}%, var(--anatomy-card))` } : undefined} />
                {i !== undefined && i === right ? <rect className="tool-ring" x={x - 2} y={y - 2} width={18} height={18} /> : null}
                {slot === here ? <rect className="tool-here" x={x - 4} y={y - 4} width={22} height={22} /> : null}
              </g>
            );
          })}
        </g>

        <g className="ah-part">
          <rect x={PROMPT.x} y={0} width={PROMPT.w} height={FH} />
        </g>
        <text className="ah-name" x={PROMPT.x + 12} y={21}>
          In the prompt
        </text>
        <text className="ah-name" x={PROMPT.x + PROMPT.w - 12} y={21} textAnchor="end">
          {choice.loaded.length} tools, {n(tokens)} tokens
        </text>
        {[
          ...rows,
          { key: "others", label: others.length ? `${others.length} others together` : "no others", chance: others.reduce((sum, r) => sum + r.chance, 0), here: others.length ? arrival(others[0]!.order) : 1, right: false, soft: true, row: 6 },
          { key: "none", label: "no tool", chance: choice.noTool, here: 1, right: right === null, soft: true, row: 7 },
        ].map((r, i) => {
          const y = rowY("row" in r ? r.row : i);
          return (
            <g key={r.key} opacity={r.here}>
              <text className="tool-name" data-soft={r.soft ? "" : undefined} x={PROMPT.x + 12} y={y + 11}>
                {r.label}
              </text>
              <text className="tool-name" x={PROMPT.x + PROMPT.w - 12} y={y + 11} textAnchor="end">
                {picked >= 1 && (r.chance > 0 || r.key === "none") ? (r.chance < 0.005 ? "<1%" : pct(r.chance)) : ""}
              </text>
              <rect className="tool-track" x={PROMPT.x + 12} y={y + 16} width={PROMPT.w - 24} height={7} />
              <rect className="tool-bar" data-right={r.right ? "" : undefined} x={PROMPT.x + 12} y={y + 16} width={(PROMPT.w - 24) * r.chance * picked} height={7} />
            </g>
          );
        })}
        {missing && t >= LOAD[1] && shown.length < 6 ? (
          <text className="tool-missing" x={PROMPT.x + 12} y={rowY(5) + 14}>
            The right tool is not here.
          </text>
        ) : null}
        {choice.loaded.map((i, order) => {
          const f = arrival(order);
          if (f <= 0 || f >= 1) return null;
          const start = place(slotOf(tools[i]!));
          const row = shown.findIndex((r) => r.tool === i);
          const [x, y] = along([[start.x + 7, start.y + 7], [PROMPT.x + 6, rowY(row < 0 ? 6 : row) + 12]], f);
          return <rect key={i} className="tool-fly" x={x - 5} y={y - 5} width={10} height={10} />;
        })}
      </svg>
      <p className="viz-axis-text" data-steady="">
        {tool ? (
          <>
            <b>{tool.name}</b>: “{tool.description}”
          </>
        ) : right === null ? (
          "Nothing here can do this, so the best choice is no tool at all."
        ) : (
          "No tool shares a word with this request."
        )}
      </p>
      {tip.node}
    </div>
  );
}

/* ── A whole run, step by step ───────────────────────────────────────── */

function RunFigure({ run, t, first, typed }: { run: ToolRun; t: number; first: number; typed: boolean }) {
  const tip = useTooltip();
  const W = 760;
  const H = 214;
  const M = { left: 46, right: 8, top: 10, bottom: 42 };
  const TOP = 18_000;
  const y = (tokens: number) => H - M.bottom - (tokens / TOP) * (H - M.top - M.bottom);
  const pitch = (W - M.left - M.right) / 12;
  const count = run.turns.length;
  // The first step is the one in the figure above.
  const grown = (i: number) => (i === 0 ? part(t, ...PICK) : clamp(part(t, ...RUN) * (count - 1) - (i - 1)));
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">
        {typed ? "The last request you picked" : "This request"} and the ones after it: tokens sent in each step <span className="tag">calculated</span>
      </h2>
      <ul className="viz-legend">
        <li data-tool="defs">tool definitions</li>
        <li data-tool="talk">instructions and conversation</li>
        <li data-tool="cached">pale: from the cache, a tenth of the price</li>
      </ul>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${count} steps. The last one sends ${n(run.turns.at(-1)!.sent)} tokens, ${n(run.turns.at(-1)!.cached)} of them from the cache. The run costs ${n(run.cost)} full-price tokens.`}>
        {[0, 6000, 12000, 18000].map((v) => (
          <g key={v}>
            <path className="chart-grid" d={`M${M.left} ${y(v)} H${W - M.right}`} />
            <text className="chart-tick" x={M.left - 8} y={y(v) + 4} textAnchor="end">
              {v ? `${v / 1000}k` : 0}
            </text>
          </g>
        ))}
        {run.turns.map((turn, i) => {
          const f = grown(i);
          const x = M.left + i * pitch + 6;
          const talk = turn.sent - turn.tools;
          const cachedTalk = turn.cached - turn.cachedTools;
          const parts = [
            ["tool-turn-tools", turn.cachedTools, true],
            ["tool-turn-tools", turn.tools - turn.cachedTools, false],
            ["tool-turn-talk", cachedTalk, true],
            ["tool-turn-talk", talk - cachedTalk, false],
          ] as const;
          let below = 0;
          return (
            <g key={i} onPointerMove={tip.show(`Step ${i + 1}, “${TOOL_REQUESTS[(first + i) % TOOL_REQUESTS.length]!.text}”: ${n(turn.sent)} tokens sent, ${n(turn.cached)} from the cache. Costs ${n(turn.cost)}`)} onPointerLeave={tip.hide}>
              <rect className="chart-hit" x={x - 6} y={M.top} width={pitch} height={H - M.top} />
              {parts.map(([kind, tokens, cached], p) => {
                const bottom = below;
                below += tokens * f;
                return <rect key={p} className={kind} data-cached={cached ? "" : undefined} x={x} y={y(below)} width={pitch - 12} height={Math.max(0, y(bottom) - y(below))} />;
              })}
              <text className="tool-step-right" data-bad={run.right[i]! < 0.5 ? "" : undefined} x={x + (pitch - 12) / 2} y={H - M.bottom + 17} textAnchor="middle" opacity={f}>
                {pct(run.right[i]!)}
              </text>
            </g>
          );
        })}
        <text className="chart-ref-text" x={M.left + 6} y={H - 6}>
          chance of the right choice in each step
        </text>
      </svg>
      {tip.node}
    </div>
  );
}

/* ── Every request ───────────────────────────────────────────────────── */

function RequestsFigure({ each, follow, onFollow }: { each: readonly number[]; follow: number | null; onFollow: (request: number) => void }) {
  return (
    <div className="viz-figure">
      <h2 className="viz-figure-title">
        24 requests, and the chance of the right choice <span className="tag">click one to follow it</span>
      </h2>
      <ul className="tool-requests">
        {TOOL_REQUESTS.map((request, i) => (
          <li key={request.text}>
            <button type="button" aria-pressed={i === follow} data-bad={each[i]! < 0.5 ? "" : undefined} title={request.right === null ? `${request.text} (no tool fits)` : request.text} onClick={() => onFollow(i)}>
              <span>{request.text}</span>
              <i>
                <span style={{ width: pct(each[i]!, 1) }} />
              </i>
              <b>{pct(each[i]!)}</b>
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}

/* ── More tools connected, more tools loaded ─────────────────────────── */

function Curves({ design, steps, temperature }: { design: ToolDesign; steps: number; temperature: number }) {
  const { connected, wording, merged, k } = design;
  const search = design.loading === "swap" ? "swap" : "append";
  const sizes = React.useMemo(() => Array.from({ length: (MOST - LEAST) / 8 + 1 }, (_, i) => LEAST + i * 8), []);
  const rate = (d: Partial<ToolDesign>) => runTools({ connected, wording, merged, loading: search, k, ...d }, steps, temperature).right;
  const all = React.useMemo(() => sizes.map((c) => [c, rate({ connected: c, loading: "all" })] as const), [wording, merged, steps, temperature]);
  const found = React.useMemo(() => sizes.map((c) => [c, rate({ connected: c })] as const), [wording, merged, k, search, steps, temperature]);
  const byK = React.useMemo(() => Array.from({ length: MOST_K }, (_, i) => [i + 1, rate({ k: i + 1 })] as const), [connected, wording, merged, search, steps, temperature]);
  return (
    <div className="viz-figure">
      <h2 className="viz-figure-title">
        How often the choice is right <span className="tag">calculated</span>
      </h2>
      <ul className="viz-legend">
        <li data-way="all">all tools in the prompt</li>
        <li data-way="search">search, then load k</li>
      </ul>
      <div className="viz-pair">
        <Curve
          label="tools connected"
          unit="tools connected"
          ticks={[48, 100, 150, 200]}
          lines={[
            { way: "all", points: all },
            { way: "search", points: found },
          ]}
          here={connected}
          active={design.loading === "all" ? "all" : "search"}
        />
        <Curve label="tools loaded · k" unit="loaded" ticks={[1, 5, 10, 15, 20]} lines={[{ way: "search", points: byK }]} here={k} active="search" />
      </div>
    </div>
  );
}

type Way = "all" | "search";
function Curve({ label, unit, ticks, lines, here, active }: { label: string; unit: string; ticks: readonly number[]; lines: readonly { way: Way; points: readonly (readonly [number, number])[] }[]; here: number; active: Way }) {
  const tip = useTooltip();
  const W = 370;
  const H = 190;
  const M = { left: 38, right: 12, top: 10, bottom: 38 };
  const points = lines[0]!.points;
  const [low, high] = [points[0]![0], points.at(-1)![0]];
  const x = (v: number) => M.left + ((v - low) / (high - low)) * (W - M.left - M.right);
  const y = (v: number) => H - M.bottom - v * (H - M.top - M.bottom);
  const names: Readonly<Record<Way, string>> = { all: "all in the prompt", search: "search first" };
  const read = (i: number) => `${points[i]![0]} ${unit}: ${lines.map((l) => `${lines.length > 1 ? `${names[l.way]} ` : ""}${pct(l.points[i]![1], 1)}`).join(", ")}`;
  return (
    <div ref={tip.hostRef} style={{ position: "relative" }}>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Right choice by ${label}. Now at ${read(Math.max(0, points.findIndex(([v]) => v === here)))}`}>
        {[0, 0.5, 1].map((v) => (
          <g key={v}>
            <path className="chart-grid" d={`M${M.left} ${y(v)} H${W - M.right}`} />
            <text className="chart-tick" x={M.left - 6} y={y(v) + 4} textAnchor="end">
              {v * 100}%
            </text>
          </g>
        ))}
        {ticks.map((v) => (
          <text key={v} className="chart-tick" x={x(v)} y={H - M.bottom + 16} textAnchor="middle">
            {v}
          </text>
        ))}
        <text className="chart-ref-text" x={(M.left + W - M.right) / 2} y={H - 4} textAnchor="middle">
          {label}
        </text>
        {lines.map((l) => (
          <g key={l.way} opacity={l.way === active || lines.length === 1 ? 1 : 0.6}>
            <path className="tool-line" data-way={l.way} d={l.points.map(([v, p], i) => `${i ? "L" : "M"}${x(v).toFixed(1)} ${y(p).toFixed(1)}`).join(" ")} />
            <circle className="tool-here-dot" data-way={l.way} cx={x(here)} cy={y(l.points.find(([v]) => v === here)?.[1] ?? 0)} r={4.5} />
          </g>
        ))}
        <rect
          className="chart-hit"
          x={M.left}
          y={M.top}
          width={W - M.left - M.right}
          height={H - M.top - M.bottom}
          onPointerMove={(e) => {
            const box = e.currentTarget.getBoundingClientRect();
            tip.show(read(Math.round(clamp((e.clientX - box.left) / box.width) * (points.length - 1))))(e);
          }}
          onPointerLeave={tip.hide}
        />
      </svg>
      {tip.node}
    </div>
  );
}
