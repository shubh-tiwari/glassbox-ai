import * as React from "react";
import { A2A_VERSION, MCP_VERSION, protocolSteps, type A2aCase, type Actor, type McpCase, type ProtocolStep, type ProtocolView } from "@glassbox/inference-core";
import { Segmented, Slider } from "../components/controls";
import { Lesson, type LessonStep } from "../components/Lesson";
import { PlayerBar, usePlayer } from "../components/motion";
import { VisualizerPage } from "../components/VisualizerPage";
import { EXERCISES } from "../practice-files";
import { agentStage } from "../study/agents";
import { go } from "../study/route";
import "./viz.css";

const STAGE = agentStage("agent-protocols");
const MCP_CASES: readonly { value: McpCase; label: string }[] = [
  { value: "works", label: "All goes well" },
  { value: "toolError", label: "The tool fails" },
  { value: "unknownTool", label: "No such tool" },
  { value: "version", label: "Unknown version" },
  { value: "header", label: "Header changed" },
];
const A2A_CASES: readonly { value: A2aCase; label: string }[] = [
  { value: "asks", label: "It asks back" },
  { value: "complete", label: "Nothing missing" },
  { value: "finished", label: "Write after the end" },
  { value: "oldMethod", label: "Old method name" },
];
interface State {
  view: ProtocolView;
  mcp: McpCase;
  a2a: A2aCase;
}
const START: State = { view: "mcp", mcp: "works", a2a: "asks" };
/** Time for one message: it crosses in the first part, then waits to be read. */
const SECONDS_PER_MESSAGE = 1.7;
const CROSSING = 0.45;

export function ProtocolsPage({ tab }: { tab: string | null }) {
  const [s, setS] = React.useState<State>(START);
  const steps = React.useMemo(() => protocolSteps(s.view, s.mcp, s.a2a), [s.view, s.mcp, s.a2a]);
  const player = usePlayer(steps.length * SECONDS_PER_MESSAGE);
  const clock = player.t * steps.length;
  const index = Math.min(steps.length - 1, Math.max(0, Math.ceil(clock - 1e-6) - 1));
  const crossed = Math.min(1, (clock - index) / CROSSING);
  const step = steps[index]!;
  /** Send message `at` across the wire and stop there. */
  const open = (goal: State, at: string) => {
    const all = protocolSteps(goal.view, goal.mcp, goal.a2a);
    const i = Math.max(0, all.findIndex((x) => x.key === at));
    setS(goal);
    player.show(i / all.length, (i + 1) / all.length);
  };
  // A new case opens at the message where it differs.
  const pickMcp = (mcp: McpCase) => open({ ...s, mcp }, { works: "discover", toolError: "call-bad-reply", unknownTool: "call-bad-reply", version: "version-reply", header: "header-reply" }[mcp]);
  const pickA2a = (a2a: A2aCase) => open({ ...s, a2a }, { asks: "send-reply", complete: "send-reply", finished: "late-reply", oldMethod: "old-reply" }[a2a]);
  const preset = (label: string, view: ProtocolView, at: string, cases: Partial<State> = {}) => {
    const goal: State = { ...START, ...cases, view };
    return { label, run: () => open(goal, at), on: step.key === at && s.view === view && s.mcp === goal.mcp && s.a2a === goal.a2a };
  };

  const lesson: LessonStep[] = [
    {
      title: "Two protocols, two kinds of partner",
      body: (
        <>
          <p>
            <b>MCP</b> (Model Context Protocol) connects an agent to <b>tools and data</b>: a calendar, a database, a weather service.
          </p>
          <p>
            <b>A2A</b> (Agent2Agent) connects it to <b>other agents</b>, which think for themselves and may belong to another company.
          </p>
          <p>Without a shared protocol, every app needs its own code for every tool. Try the two sliders below the messages.</p>
        </>
      ),
      tries: [preset("A tool: MCP", "mcp", "call"), preset("An agent: A2A", "a2a", "send"), preset("Both in one request", "both", "answer")],
      watch: "To a tool you send exact arguments. To an agent you send a sentence.",
    },
    {
      title: "MCP: list the tools, then call one",
      body: (
        <>
          <p>Your agent asks a server what it offers, and gives the list to the model. The model picks a tool. Your agent sends the call and puts the answer in the context.</p>
          <p>
            The server keeps no conversation. Every request says which version it uses. Older guides start with an <code>initialize</code> handshake; the {MCP_VERSION} version removed it.
          </p>
        </>
      ),
      tries: [preset("Discover", "mcp", "discover"), preset("Tool list", "mcp", "list-reply"), preset("Model picks", "mcp", "pick"), preset("Call", "mcp", "call"), preset("Result", "mcp", "call-reply")],
      watch: "Step through in order. The model only sees the tool list and the results, never the protocol.",
    },
    {
      title: "Two ways to fail",
      body: (
        <>
          <p>
            If the tool ran and could not do the job, the answer is a normal result marked <code>isError</code>. Show it to the model: it can often fix the call.
          </p>
          <p>If the request itself was wrong, the answer is a protocol error with a code. That is for your program to handle, not for the model.</p>
        </>
      ),
      tries: [preset("The tool fails", "mcp", "call-bad-reply", { mcp: "toolError" }), preset("No such tool", "mcp", "call-bad-reply", { mcp: "unknownTool" }), preset("Unknown version", "mcp", "version-reply", { mcp: "version" }), preset("Header changed", "mcp", "header-reply", { mcp: "header" })],
      watch: "After “The tool fails”, the model reads the suggestion and calls again with the right city.",
    },
    {
      title: "A2A: hand over a task",
      body: (
        <>
          <p>
            Another agent publishes a <b>card</b> with its skills. You send it a message, and it opens a <b>task</b>. The task has a state: it can work for hours, stop to ask you something, and then finish.
          </p>
          <p>Its result is an artifact. How it got there is its own business.</p>
        </>
      ),
      tries: [preset("The card", "a2a", "card-reply"), preset("It asks back", "a2a", "send-reply"), preset("Same task", "a2a", "more"), preset("Done", "a2a", "more-reply"), preset("Too late", "a2a", "late-reply", { a2a: "finished" })],
      watch: "The taskId ties the messages together. After the task is completed, it never opens again.",
    },
    {
      title: "Trust nobody by default",
      body: (
        <>
          <p>Tool descriptions, tool results and other agents' messages all end up in your model's context. Any of them can carry hidden instructions. Treat them as data, not as orders.</p>
          <p>
            Use a separate token for each server, and never pass one on. Ask a person before any step that spends money, sends something or deletes it.
          </p>
        </>
      ),
      tries: [preset("What the model reads", "both", "list-reply"), preset("Its own token", "both", "call"), preset("A booking", "both", "more")],
      watch: "The Authorization header differs for the two partners. A real app would also ask you to confirm before it books.",
    },
  ];

  return (
    <VisualizerPage
      route="agent-protocols"
      tab={tab}
      name="MCP and A2A"
      title="MCP gives an agent tools. A2A gives it colleagues."
      lede="Follow one request message by message, read the JSON that crosses the wire, and break it to see who notices."
      code={{
        title: "An MCP server and an A2A agent, in plain Python",
        body: (
          <>
            A server that lists and runs tools, a client that agrees on a version, and an agent that works on tasks. There is no library, so nothing is hidden. This is the reference answer to the exercise in the
            Practice tab, so try that first if you want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.agentProtocols}
      questions={STAGE.questions}
      compute={STAGE.compute}
    >
      {(learning) => (
        <>
          <div className="lab" data-learning={learning ? "" : undefined}>
            <aside className="panel controls" aria-label="What to follow">
              <Segmented label="Follow" value={s.view} options={[{ value: "mcp", label: "MCP" }, { value: "a2a", label: "A2A" }, { value: "both", label: "Both" }]} onChange={(view) => {
                  setS((prev) => ({ ...prev, view }));
                  player.show(0, 1);
                }} />
              {s.view !== "a2a" ? <Cases label="The tool server" cases={MCP_CASES} value={s.mcp} onChange={pickMcp} /> : null}
              {s.view !== "mcp" ? <Cases label="The other agent" cases={A2A_CASES} value={s.a2a} onChange={pickA2a} /> : null}
              <div className="tries">
                <button
                  type="button"
                  className="try"
                  onClick={() => {
                    setS(START);
                    player.show(0, 1);
                  }}
                >
                  Reset
                </button>
              </div>
            </aside>

            <section className="viz-main" aria-label="The messages">
              <PlayerBar player={player} label="Follow the messages">
                Message <b>{index + 1}</b> of {steps.length} · pause to read, or click any message
              </PlayerBar>
              <div className="wire">
                <Sequence steps={steps} view={s.view} at={index} crossed={crossed} onPick={(key) => open(s, key)} />
                <Message step={step} index={index} count={steps.length} live={!player.playing} onMove={(d) => open(s, steps[Math.min(steps.length - 1, Math.max(0, index + d))]!.key)} />
              </div>
              <Integrations />
            </section>

            {learning ? <Lesson label="Lesson: MCP and A2A" steps={lesson} onClose={() => go("agent-protocols")} /> : null}
          </div>
          <div className="below">
            <section className="panel" aria-labelledby="pr-compare">
              <h2 id="pr-compare">Which one do I need?</h2>
              <table className="versus">
                <thead>
                  <tr>
                    <td />
                    <th scope="col">MCP</th>
                    <th scope="col">A2A</th>
                  </tr>
                </thead>
                <tbody>
                  {[
                    ["Other side", "a tool or data source", "another agent"],
                    ["You send", "a tool name and exact arguments", "a message in plain words"],
                    ["You get", "a result", "a task, or a direct reply"],
                    ["Who decides how", "your agent", "the other agent"],
                    ["You learn what it offers from", "server/discover, tools/list", "its agent card"],
                    ["Memory between messages", "none in the protocol", "the task and its context"],
                  ].map(([name, a, b]) => (
                    <tr key={name}>
                      <th scope="row">{name}</th>
                      <td>{a}</td>
                      <td>{b}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </section>
            <section className="panel" aria-labelledby="pr-real">
              <h2 id="pr-real">What is real here</h2>
              <dl className="viz-facts">
                <dt>messages</dt>
                <dd>
                  A small server and a small agent run in this page and write the replies. Field names, methods and error codes follow{" "}
                  <a href="https://modelcontextprotocol.io/specification/2026-07-28">MCP {MCP_VERSION}</a> and <a href="https://a2a-protocol.org/latest/specification/">A2A {A2A_VERSION}</a>.
                </dd>
                <dt>invented</dt>
                <dd>The weather service, the restaurant, and the wording of their error messages. The “model” steps are scripted.</dd>
                <dt>left out</dt>
                <dd>Streaming, push notifications, signing in with OAuth, and MCP's resources and prompts. Both protocols still change, so check the version you use.</dd>
              </dl>
            </section>
          </div>
        </>
      )}
    </VisualizerPage>
  );
}

function Cases<T extends string>({ label, cases, value, onChange }: { label: string; cases: readonly { value: T; label: string }[]; value: T; onChange: (value: T) => void }) {
  return (
    <div className="ctl" role="group" aria-label={label}>
      <div className="ctl-head">
        <span>{label}</span>
      </div>
      <div className="tries">
        {cases.map((c) => (
          <button key={c.value} type="button" className="try" aria-pressed={c.value === value} onClick={() => onChange(c.value)}>
            {c.label}
          </button>
        ))}
      </div>
    </div>
  );
}

/* ── Who says what to whom ───────────────────────────────────────────── */

const NAME: Record<Actor, string> = { user: "You", agent: "Your agent", server: "Weather server", remote: "Restaurant's agent" };

function Sequence({ steps, view, at, crossed, onPick }: { steps: readonly ProtocolStep[]; view: ProtocolView; at: number; crossed: number; onPick: (key: string) => void }) {
  const actors: readonly Actor[] = view === "mcp" ? ["user", "agent", "server"] : view === "a2a" ? ["user", "agent", "remote"] : ["user", "agent", "server", "remote"];
  const W = 520;
  const ROW = 34;
  const TOP = 40;
  // The person's lane can be narrow; the wire between the machines needs the room.
  const lanes: Record<Actor, number> = actors.length === 3 ? { user: 46, agent: 232, server: 452, remote: 452 } : { user: 36, agent: 176, server: 322, remote: 452 };
  const H = TOP + steps.length * ROW + 8;
  return (
    <div className="viz-figure">
      <h2 className="viz-figure-title">The messages, in order</h2>
      <svg viewBox={`0 0 ${W} ${H}`} role="group" aria-label="The messages in order. Choose one to read it.">
        <defs>
          {["", "bad"].map((kind) => (
            <marker key={kind} id={`pr-head${kind}`} viewBox="0 0 6 6" refX={5.4} refY={3} markerWidth={7} markerHeight={7} orient="auto">
              <path className="wire-head" data-bad={kind ? "" : undefined} d="M0 0.4 L5.6 3 L0 5.6 Z" />
            </marker>
          ))}
        </defs>
        {actors.map((a) => (
          <g key={a}>
            <text className="wire-actor" x={lanes[a]} y={16} textAnchor="middle">
              {NAME[a]}
            </text>
            <path className="wire-lane" d={`M${lanes[a]} 26 V${H}`} />
          </g>
        ))}
        {steps.map((step, i) => {
          const y = TOP + i * ROW;
          const [x1, x2] = [lanes[step.from], lanes[step.to]];
          const self = step.from === step.to;
          const line = y + 25;
          // The message on its way is drawn up to where it has got; later ones are only hinted at.
          const end = x2 + (x2 > x1 ? -2 : 2);
          const reached = i === at ? x1 + (end - x1) * crossed : end;
          const flying = i === at && crossed < 1;
          return (
            <g
              key={step.key}
              className="wire-step"
              role="button"
              tabIndex={0}
              aria-pressed={i === at}
              aria-label={`${i + 1}. ${self ? NAME[step.from] : `${NAME[step.from]} to ${NAME[step.to]}`}: ${step.label}`}
              data-protocol={step.protocol ?? undefined}
              data-bad={step.bad ? "" : undefined}
              data-ahead={i > at ? "" : undefined}
              onClick={() => onPick(step.key)}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  onPick(step.key);
                }
              }}
            >
              <rect x={0} y={y + 1} width={W} height={ROW - 2} />
              {self ? <circle cx={x1} cy={y + 17} r={4} /> : <path className="wire-line" data-reply={step.reply ? "" : undefined} d={`M${x1} ${line} H${reached}`} markerEnd={flying ? undefined : `url(#pr-head${step.bad ? "bad" : ""})`} />}
              {flying && !self ? <rect className="wire-packet" x={reached - 7} y={line - 5} width={14} height={10} rx={2} /> : null}
              <text className="wire-label" x={self ? x1 + 10 : (x1 + x2) / 2} y={self ? y + 21 : line - 7} textAnchor={self ? "start" : "middle"}>
                {step.label}
              </text>
            </g>
          );
        })}
      </svg>
      <ul className="viz-legend wire-legend">
        {view !== "a2a" ? <li data-wire="MCP">MCP</li> : null}
        {view !== "mcp" ? <li data-wire="A2A">A2A</li> : null}
        <li data-wire="plain">no protocol</li>
        <li data-wire="reply">reply</li>
      </ul>
    </div>
  );
}

function Message({ step, index, count, live, onMove }: { step: ProtocolStep; index: number; count: number; live: boolean; onMove: (by: number) => void }) {
  return (
    <div className="viz-figure wire-message" aria-live={live ? "polite" : "off"}>
      <div className="wire-nav">
        <h2 className="viz-figure-title">
          {index + 1} of {count} {step.protocol ? <span className="tag">{step.protocol}</span> : null}
        </h2>
        <button type="button" className="try" disabled={index === 0} onClick={() => onMove(-1)}>
          ← Back
        </button>
        <button type="button" className="try" disabled={index === count - 1} onClick={() => onMove(1)}>
          Next →
        </button>
      </div>
      <p className="wire-title" data-bad={step.bad ? "" : undefined}>
        {step.from === step.to ? NAME[step.from] : `${NAME[step.from]} → ${NAME[step.to]}`}: {step.label}
      </p>
      <p className="wire-note">{step.note}</p>
      {step.headers ? (
        <>
          <h3>Headers</h3>
          <pre>{Object.entries(step.headers).map(([k, v]) => `${k}: ${v}`).join("\n")}</pre>
        </>
      ) : null}
      {step.body !== undefined ? (
        <>
          <h3>{step.protocol ? "Body" : "From the model"}</h3>
          <pre tabIndex={0}>{JSON.stringify(step.body, null, 2)}</pre>
        </>
      ) : null}
    </div>
  );
}

/* ── Why a shared protocol: M × N against M + N ──────────────────────── */

function Integrations() {
  const [apps, setApps] = React.useState(4);
  const [tools, setTools] = React.useState(6);
  const W = 360;
  const H = 190;
  const ys = (count: number) => Array.from({ length: count }, (_, i) => ((i + 0.5) / count) * (H - 10) + 5);
  const [ay, ty] = [ys(apps), ys(tools)];
  const dots = (
    <>
      {ay.map((y, i) => (
        <circle key={`a${i}`} className="hub-dot" data-kind="app" cx={20} cy={y} r={6} />
      ))}
      {ty.map((y, i) => (
        <rect key={`t${i}`} className="hub-dot" x={W - 26} y={y - 6} width={12} height={12} />
      ))}
    </>
  );
  return (
    <div className="viz-figure">
      <h2 className="viz-figure-title">Why agree on a protocol?</h2>
      <div className="hub-controls">
        <Slider label="Apps (circles)" value={apps} min={1} max={10} onChange={setApps} />
        <Slider label="Tools (squares)" value={tools} min={1} max={10} onChange={setTools} />
      </div>
      <div className="hub">
        <figure>
          <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Without a protocol: ${apps * tools} connections`}>
            {ay.flatMap((a, i) => ty.map((t, j) => <path key={`${i}-${j}`} className="hub-line" data-kind="own" d={`M26 ${a} L${W - 26} ${t}`} />))}
            {dots}
          </svg>
          <figcaption>
            Every pair needs its own code: {apps} × {tools} = <b>{apps * tools}</b> pieces to write.
          </figcaption>
        </figure>
        <figure>
          <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`With a protocol: ${apps + tools} implementations`}>
            {ay.map((a, i) => (
              <path key={i} className="hub-line" d={`M26 ${a} L${W / 2 - 26} ${H / 2}`} />
            ))}
            {ty.map((t, i) => (
              <path key={i} className="hub-line" d={`M${W / 2 + 26} ${H / 2} L${W - 26} ${t}`} />
            ))}
            <rect className="hub-box" x={W / 2 - 26} y={H / 2 - 16} width={52} height={32} />
            <text className="wire-actor" x={W / 2} y={H / 2 + 4} textAnchor="middle">
              MCP
            </text>
            {dots}
          </svg>
          <figcaption>
            Each one speaks the protocol once: {apps} + {tools} = <b>{apps + tools}</b> pieces to write.
          </figcaption>
        </figure>
      </div>
    </div>
  );
}
