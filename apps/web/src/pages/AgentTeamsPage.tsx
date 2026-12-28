import * as React from "react";
import {
  CONTEXT_WINDOW,
  JOB_PARTS,
  needsOf,
  runTeam,
  slipChance,
  STEPS_OF_JOB,
  tallyTeam,
  TEAM_CHANCE,
  TEAM_SIZE_OF,
  TEAM_SIZES,
  TOPICS_OF_JOB,
  type Briefing,
  type JobCut,
  type JobKind,
  type PartState,
  type Reporting,
  type TeamDesign,
  type TeamRun,
  type TeamSpan,
  type TeamTally,
} from "@glassbox/inference-core";
import { Segmented, Slider } from "../components/controls";
import { Lesson, type LessonStep } from "../components/Lesson";
import { PlayerBar, usePlayer } from "../components/motion";
import { useTooltip } from "../components/Tooltip";
import { VisualizerPage } from "../components/VisualizerPage";
import { EXERCISES } from "../practice-files";
import { AGENT_TEAMS_STAGE } from "../study/agent-teams";
import { go } from "../study/route";
import "./viz.css";
import "./agent-teams.css";

const KINDS: Readonly<Record<JobKind, readonly [string, string, string]>> = {
  search: ["Search", "24 questions that have nothing to do with each other", "No part needs another."],
  report: ["Chapters", "8 chapters: find, check, write", "Inside a chapter, each step needs the one before."],
  change: ["One change", "One change to one program, in 24 parts", "Every part builds on the ones before."],
};
const OPEN: TeamDesign = { workers: 4, cut: "step", brief: "line", report: "all", check: false };
const PLAIN: TeamDesign = { workers: 4, cut: "topic", brief: "clear", report: "summary", check: false };
const SEED = 4;
const thousand = (v: number) => `${Math.round(v / 1000)}k`;
const percent = (v: number) => `${Math.round(v * 100)}%`;
const minutes = (seconds: number) => `${(seconds / 60).toFixed(1)} min`;
const nameOf = (part: number) => `${"ABCDEFGH"[Math.floor(part / STEPS_OF_JOB)]}${(part % STEPS_OF_JOB) + 1}`;
const whoIs = (agent: number, workers: number) => (agent ? `worker ${agent}` : workers ? "lead" : "agent");
const same = (a: object, b: object) => JSON.stringify(a) === JSON.stringify(b);

export function AgentTeamsPage({ tab }: { tab: string | null }) {
  const player = usePlayer(14);
  const [design, setDesign] = React.useState<TeamDesign>(OPEN);
  const [kind, setKind] = React.useState<JobKind>("report");
  const [seed, setSeed] = React.useState(SEED);
  const change = (patch: Partial<TeamDesign>) => (player.finish(), setDesign((d) => ({ ...d, ...patch })));

  const run = React.useMemo(() => runTeam(design, kind, seed), [design, kind, seed]);
  const now = player.t * run.seconds;

  const settled = React.useDeferredValue(React.useMemo(() => ({ design, kind }), [design, kind]));
  const sizes = React.useMemo(() => TEAM_SIZES.map((workers) => tallyTeam({ ...settled.design, workers }, settled.kind)), [settled]);
  const mine = sizes[TEAM_SIZES.indexOf(settled.design.workers as (typeof TEAM_SIZES)[number])]!;
  const judged = React.useMemo(() => tallyTeam(settled.design, "report"), [settled.design]);
  const alone = design.workers === 0;

  const preset = (label: string, k: JobKind, patch: Partial<TeamDesign>) => {
    const d = { ...PLAIN, ...patch };
    return { label, run: () => (setDesign(d), setKind(k), setSeed(SEED), player.show(0, 1)), on: same(design, d) && kind === k && seed === SEED };
  };
  const goals = [
    { text: "done within 18 minutes", now: `${judged.minutes.toFixed(1)} min`, ok: judged.minutes <= 18 },
    { text: "at most 265,000 tokens", now: thousand(judged.tokens), ok: judged.tokens <= 265_000 },
    { text: "at least 96% of the parts right", now: `${(judged.right * 100).toFixed(1)}%`, ok: judged.right >= 0.96 },
    { text: "no context above 70,000 tokens", now: thousand(judged.fullest), ok: judged.fullest <= 70_000 },
  ];

  const steps: LessonStep[] = [
    {
      title: "Many hands, more tokens",
      body: (
        <>
          <p>
            Here are 24 questions that have nothing to do with each other. A <b>lead</b> hands them out, and four workers look things up at the same time.
          </p>
          <p>The work itself does not shrink. Each worker also has to read its instructions, and results are written twice: for the lead, and by the lead.</p>
        </>
      ),
      tries: [preset("One agent", "search", { workers: 0 }), preset("4 workers", "search", {})],
      watch: "37.3 minutes become 12.9, not a quarter. The tokens rise from 159k to 230k. And no context gets fuller than 51k, instead of 159k.",
    },
    {
      title: "One thing cannot be split",
      body: (
        <>
          <p>Now the job is one change to one program. Every part builds on the ones before, so the workers stand in line.</p>
          <p>Worse, each only hears a summary of what the others decided. So parts are built that do not fit together. This is a job for one agent.</p>
        </>
      ),
      tries: [preset("One agent", "change", { workers: 0 }), preset("4 workers", "change", {})],
      watch: "The team takes 41.1 minutes instead of 37.3, and 233k tokens instead of 159k. Only 81% of the parts are right, instead of 94%.",
    },
    {
      title: "Where to cut",
      body: (
        <>
          <p>
            Eight chapters, each in three steps: find, check, write. It is tempting to have a finder, a checker and a writer. But then every chapter goes <b>through several hands</b>.
          </p>
          <p>Cut where little has to be passed on: give each worker whole chapters.</p>
        </>
      ),
      tries: [preset("By step", "report", { cut: "step" }), preset("By chapter", "report", {})],
      watch: "By step: 17.1 minutes, and 78% of the parts are right. By chapter, with the same four workers: 12.9 minutes and 90%.",
    },
    {
      title: "Say enough, not everything",
      body: (
        <>
          <p>A worker knows only what it is told. With one line, workers stray into each other's parts: some are done twice, others never.</p>
          <p>Passing everything in both directions is no cure. The lead ends up with all the work in its own context, which the team was meant to avoid.</p>
        </>
      ),
      tries: [preset("One line", "search", { brief: "line" }), preset("Clear brief", "search", {}), preset("Everything, both ways", "search", { brief: "everything", report: "all" })],
      watch: "One line: 71% of the parts are right. A clear brief: 92%. With everything both ways it is 85%, for 409k tokens instead of 230k, and the lead holds 161k.",
    },
    {
      title: "More is not faster",
      body: (
        <>
          <p>
            The lead briefs one worker after the other and reads one report at a time. So each new worker saves <b>less</b> time than the last, but costs the same.
          </p>
          <p>At some size, the last worker gets its brief when the first is already done. Look at the curve below.</p>
        </>
      ),
      tries: [preset("8 workers", "search", { workers: 8 }), preset("12 workers", "search", { workers: 12 }), preset("24 workers", "search", { workers: 24 })],
      watch: "8 workers need 9.0 minutes, 12 need 8.4, and 24 need 9.9. The tokens go from 284k to 339k to 502k.",
    },
  ];

  return (
    <VisualizerPage
      route="agent-teams"
      tab={tab}
      name="Multi-agent teams"
      title="Many agents, one job."
      lede="Split a job among agents. See who works, who waits, and what gets lost on the way between them."
      code={{
        title: "Share out, wait, collect and check, in Python",
        body: (
          <>
            <code>share_out</code> cuts the job, <code>schedule</code> works out who waits for whom, <code>run_team</code> really runs workers side by side, and <code>review</code> finds gaps and double work. This is the reference answer to the
            exercise in the Practice tab, so try that first if you want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.agentTeams}
      questions={AGENT_TEAMS_STAGE.questions}
      compute={AGENT_TEAMS_STAGE.compute}
    >
      {(learning) => (
        <>
          <div className="lab" data-learning={learning ? "" : undefined}>
            <aside className="panel controls" aria-label="The job and the team">
              <Segmented label="Job" value={kind} options={(Object.keys(KINDS) as JobKind[]).map((value) => ({ value, label: KINDS[value][0], title: KINDS[value][1] }))} onChange={(k) => (player.finish(), setKind(k))} />
              <Slider
                label="Workers"
                value={TEAM_SIZES.indexOf(design.workers as (typeof TEAM_SIZES)[number])}
                min={0}
                max={TEAM_SIZES.length - 1}
                display={alone ? "none, one agent" : `${design.workers} and a lead`}
                onChange={(i) => change({ workers: TEAM_SIZES[i]! })}
              />
              <Segmented label="Each worker gets" value={design.cut} options={[{ value: "topic" as JobCut, label: "Whole topics", disabled: alone }, { value: "step" as JobCut, label: "One step", disabled: alone }]} onChange={(cut) => change({ cut })} />
              <Segmented
                label="Is told"
                value={design.brief}
                options={[
                  { value: "line" as Briefing, label: "One line", disabled: alone },
                  { value: "clear" as Briefing, label: "Clear brief", disabled: alone },
                  { value: "everything" as Briefing, label: "All", disabled: alone },
                ]}
                onChange={(brief) => change({ brief })}
              />
              <Segmented label="Reports back" value={design.report} options={[{ value: "summary" as Reporting, label: "A summary", disabled: alone }, { value: "all" as Reporting, label: "Everything", disabled: alone }]} onChange={(report) => change({ report })} />
              <Segmented label="Check at the end" value={design.check ? "yes" : "no"} options={[{ value: "no", label: "No" }, { value: "yes", label: "Yes, and redo" }]} onChange={(v) => change({ check: v === "yes" })} />
              <div className="tries">
                <button type="button" className="try" onClick={() => (setSeed((s) => s + 1), player.show(0, 1))}>
                  New job
                </button>
                <button type="button" className="try" onClick={() => (setDesign(OPEN), setKind("report"), setSeed(SEED), player.show(0, 1))}>
                  Reset
                </button>
              </div>
            </aside>

            <section className="viz-main" aria-label="The team at work">
              <PlayerBar player={player} label="The job">
                {player.t >= 1 ? "Done after" : "After"} <b>{minutes(now)}</b> · {KINDS[kind][1]}
              </PlayerBar>
              <Timeline run={run} workers={design.workers} now={now} />
              <div className="viz-pair">
                <JobFigure run={run} kind={kind} now={now} workers={design.workers} />
                <ContextFigure run={run} now={now} workers={design.workers} />
              </div>
              <dl className="viz-stats">
                <div>
                  <dt>Time</dt>
                  <dd>
                    {mine.minutes.toFixed(1)} min
                    <small>mean of 60 jobs</small>
                  </dd>
                </div>
                <div>
                  <dt>Tokens</dt>
                  <dd>
                    {thousand(mine.tokens)}
                    <small>{(mine.tokens / sizes[0]!.tokens).toFixed(1)}× one agent</small>
                  </dd>
                </div>
                <div data-status={mine.right < 0.9 ? "bad" : undefined}>
                  <dt>Parts right</dt>
                  <dd>
                    {percent(mine.right)}
                    <small>one agent: {percent(sizes[0]!.right)}</small>
                  </dd>
                </div>
                <div data-status={mine.fullest > 150_000 ? "bad" : undefined}>
                  <dt>Fullest context</dt>
                  <dd>
                    {thousand(mine.fullest)}
                    <small>{mine.fullest > CONTEXT_WINDOW ? "does not fit into 200k" : "of 200k"}</small>
                  </dd>
                </div>
              </dl>
              <div className="viz-pair">
                <SizeFigure title="Minutes by team size" sizes={sizes} at={settled.design.workers} value={(t) => t.minutes} show={(v) => `${v.toFixed(1)} min`} tick={String} step={15} least={45} chain />
                <SizeFigure title="Tokens by team size" sizes={sizes} at={settled.design.workers} value={(t) => t.tokens / 1000} show={(v) => `${Math.round(v)}k`} tick={(v) => `${v}k`} step={200} least={600} />
              </div>
            </section>

            {learning ? <Lesson label="Lesson: multi-agent teams" steps={steps} onClose={() => go("agent-teams")} /> : null}
          </div>
          <div className="below">
            <section className="panel" aria-labelledby="tm-goals">
              <h2 id="tm-goals">
                A team worth its price: {goals.filter((g) => g.ok).length} of {goals.length} goals met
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
              <p className="viz-axis-text">Always tested on 60 jobs with 8 chapters, whatever is on screen.</p>
            </section>
            <section className="panel" aria-labelledby="tm-paper">
              <h2 id="tm-paper">
                On paper <span className="tag">calculated</span>
              </h2>
              <dl className="viz-facts">
                <dt>limit</dt>
                <dd>
                  If a tenth of a job must be done by one agent, no team is more than <b>10 times</b> faster
                </dd>
                <dt>talking</dt>
                <dd>
                  If all talk to all, 8 agents have 8 × 7 ÷ 2 = <b>28</b> pairs. With a lead there are 7
                </dd>
                <dt>uneven</dt>
                <dd>8 chapters for 6 workers: two get 2, so it takes nearly as long as with 4</dd>
                <dt>assumed</dt>
                <dd>
                  A part takes 60 to 120 seconds and {thousand(TEAM_SIZE_OF.part)} tokens, instructions {thousand(TEAM_SIZE_OF.setup)}. After one line, {percent(TEAM_CHANCE.astray.line)} of the parts go astray, after a clear brief {percent(TEAM_CHANCE.astray.clear)}. Built
                  on a summary, {percent(TEAM_CHANCE.misfit.summary)} do not fit. Mistakes rise from {percent(slipChance(50_000))} at 50k of context to {percent(slipChance(150_000))} at 150k
                </dd>
                <dt>simplified</dt>
                <dd>Tokens count once, when read or written. Without a cache, each step pays for its whole context again. Waiting, order and contexts are worked out for real</dd>
              </dl>
            </section>
          </div>
        </>
      )}
    </VisualizerPage>
  );
}

/* ── Who does what, when ─────────────────────────────────────────────── */

const [TW, TH, LEFT, TOP, FOOT] = [760, 330, 74, 6, 26];
const ACTS: Readonly<Record<TeamSpan["act"], string>> = { plan: "plans", brief: "hands on", read: "reads", work: "works on", report: "writes its report", check: "checks everything", write: "puts it together" };

function Timeline({ run, workers, now }: { run: TeamRun; workers: number; now: number }) {
  const tip = useTooltip();
  const width = TW - LEFT - 4;
  const x = (t: number) => LEFT + (t / run.seconds) * width;
  const pitch = Math.min(59, (TH - TOP - FOOT) / (workers + 1));
  const y = (agent: number) => TOP + agent * pitch;
  const tall = pitch * (pitch > 20 ? 0.72 : 0.8);
  const { show, hide } = tip;
  const still = React.useMemo(
    () => (
      <>
        {Array.from({ length: workers + 1 }, (_, a) => (
          <g key={a}>
            <rect className="tm-row" x={LEFT} y={y(a)} width={width} height={tall} />
            {pitch >= 12 || a % 4 === 0 ? (
              <text className="tm-who" x={LEFT - 8} y={y(a) + tall / 2 + 4} textAnchor="end">
                {whoIs(a, workers)}
              </text>
            ) : null}
          </g>
        ))}
        {run.messages.map((m, i) => (
          <line key={i} className="tm-message" x1={x(m.sent)} x2={x(m.sent)} y1={y(m.from) + tall / 2} y2={y(m.to) + tall / 2} />
        ))}
        {run.spans.map((s, i) => {
          const look = s.act !== "work" ? "talk" : s.instead !== undefined ? "astray" : s.again ? "again" : "work";
          const w = x(s.to) - x(s.from);
          const text = `${whoIs(s.agent, workers)} ${ACTS[s.act]}${s.part !== undefined ? ` ${nameOf(s.part)}` : ""}${s.instead !== undefined ? `, but should do ${nameOf(s.instead)}` : s.again ? ", again" : ""}: ${Math.round(s.to - s.from)} s, then ${thousand(s.context)} in its context`;
          return (
            <g key={i} onPointerMove={show(text)} onPointerLeave={hide}>
              <rect className="tm-span" data-tm={look} x={x(s.from)} y={y(s.agent)} width={Math.max(w, 1.5)} height={tall} />
              {s.part !== undefined && w > 18 && tall > 10 ? (
                <text className="tm-in" data-tm={look} x={x(s.from) + w / 2} y={y(s.agent) + tall / 2 + 4} textAnchor="middle">
                  {nameOf(s.part)}
                </text>
              ) : null}
            </g>
          );
        })}
      </>
    ),
    // The helpers above depend on these alone.
    [run, workers, show, hide],
  );
  // A letter on its way is drawn a little longer than it takes, or nobody would see it.
  const flight = run.seconds * 0.018;
  const ticks = [0, 0.25, 0.5, 0.75, 1];
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">
        Who does what, when <span className="tag">simulated</span>
      </h2>
      <ul className="viz-legend">
        <li data-tm="work">works on a part</li>
        <li data-tm="talk">plans, reads, writes to others</li>
        <li data-tm="astray">does somebody else's part</li>
        <li data-tm="again">does it again</li>
        <li data-tm="wait">waits</li>
      </ul>
      <svg viewBox={`0 0 ${TW} ${TH}`} role="img" aria-label={`Timeline of ${workers ? `a lead and ${workers} workers` : "one agent"}, ${minutes(run.seconds)} long`}>
        {still}
        <rect className="tm-cover" x={x(now)} y={0} width={Math.max(0, TW - x(now))} height={TH - FOOT} pointerEvents="none" />
        {now < run.seconds ? (
          <>
            <line className="tm-now" x1={x(now)} x2={x(now)} y1={0} y2={TH - FOOT} />
            {run.messages.map((m, i) => {
              const part = (now - m.sent) / flight;
              if (part < 0 || part > 1) return null;
              return <rect key={i} className="tm-letter" x={x(now) - 6} y={y(m.from) + (y(m.to) - y(m.from)) * part + tall / 2 - 4} width={12} height={8} />;
            })}
          </>
        ) : null}
        {ticks.map((f) => (
          <text key={f} className="chart-tick" x={LEFT + f * width} y={TH - 6} textAnchor={f === 0 ? "start" : f === 1 ? "end" : "middle"}>
            {minutes(f * run.seconds)}
          </text>
        ))}
      </svg>
      <p className="viz-axis-text">A letter names the topic, a number the step. Thin lines are messages.</p>
      {tip.node}
    </div>
  );
}

/* ── The job ─────────────────────────────────────────────────────────── */

const WHY: Readonly<Record<PartState, string>> = {
  right: "right",
  missing: "nobody did it",
  slip: "a mistake",
  lost: "lost on the way to the result",
  misfit: "does not fit what came before",
};
const [GW, GH] = [360, 226];

function JobFigure({ run, kind, now, workers }: { run: TeamRun; kind: JobKind; now: number; workers: number }) {
  const tip = useTooltip();
  const cx = (p: number) => 26 + Math.floor(p / STEPS_OF_JOB) * ((GW - 52) / (TOPICS_OF_JOB - 1));
  const cy = (p: number) => 32 + (p % STEPS_OF_JOB) * 74;
  const parts = React.useMemo(
    () =>
      Array.from({ length: JOB_PARTS }, (_, p) => {
        const own = run.spans.filter((s) => s.act === "work" && (s.instead ?? s.part) === p);
        return { first: own.find((s) => !s.again), again: own.find((s) => s.again), extra: run.spans.filter((s) => s.instead !== undefined && s.part === p) };
      }),
    [run],
  );
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">The 24 parts</h2>
      <ul className="viz-legend">
        <li data-tm="right">right</li>
        <li data-tm="wrong">faulty</li>
        <li data-tm="missing">undone</li>
      </ul>
      <svg viewBox={`0 0 ${GW} ${GH}`} role="img" aria-label={`At the end ${percent(run.right)} of the parts are right, ${run.doubled} were done twice`}>
        {Array.from({ length: JOB_PARTS }, (_, p) =>
          needsOf(kind, p).map((q) => {
            // The end of one topic to the start of the next is drawn as a curve between the columns.
            const bend = p - q === 1 && p % STEPS_OF_JOB === 0;
            const mid = (cx(p) + cx(q)) / 2;
            return <path key={`${q} ${p}`} className="tm-need" d={bend ? `M${cx(q)} ${cy(q)}C${mid} ${cy(q)} ${mid} ${cy(p)} ${cx(p)} ${cy(p)}` : `M${cx(q)} ${cy(q)}L${cx(p)} ${cy(p)}`} />;
          }),
        )}
        {parts.map(({ first, again, extra }, p) => {
          const redone = again && now >= again.to;
          const verdict = redone ? run.result[p]! : first && now >= first.to ? run.first[p]! : null;
          const busy = (first && now >= first.from && now < first.to) || (again && now >= again.from && now < again.to);
          const state = busy ? "busy" : verdict === null ? "open" : verdict === "right" ? "right" : verdict === "missing" ? "missing" : "wrong";
          const twice = extra.some((s) => now >= s.to);
          return (
            <g key={p} className="tm-part" data-state={state} onPointerMove={tip.show(`${nameOf(p)}, ${whoIs(run.owner[p]!, workers)}: ${busy ? "at work" : verdict === null ? "to do" : WHY[verdict]}${twice ? ". Also done by somebody else" : ""}`)} onPointerLeave={tip.hide}>
              <rect x={cx(p) - 15} y={cy(p) - 15} width={30} height={30} rx={3} />
              <text x={cx(p)} y={cy(p) + (twice ? 0 : 4)} textAnchor="middle">
                {nameOf(p)}
              </text>
              {twice ? (
                <text className="tm-twice" x={cx(p)} y={cy(p) + 11} textAnchor="middle">
                  twice
                </text>
              ) : null}
            </g>
          );
        })}
      </svg>
      <p className="viz-axis-text">{KINDS[kind][2]} You see the faults, the lead may not.</p>
      {tip.node}
    </div>
  );
}

/* ── How full they are ───────────────────────────────────────────────── */

const MOST = 250_000;
function ContextFigure({ run, now, workers }: { run: TeamRun; now: number; workers: number }) {
  const tip = useTooltip();
  const spans = React.useMemo(() => Array.from({ length: workers + 1 }, (_, a) => run.spans.filter((s) => s.agent === a)), [run, workers]);
  const y = (tokens: number) => GH - 24 - (Math.min(tokens, MOST) / MOST) * (GH - 34);
  const pitch = Math.min(56, (GW - 44) / (workers + 1));
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">What each context holds</h2>
      <ul className="viz-legend">
        <li data-tm="talk">{workers ? "lead" : "the one agent"}</li>
        {workers ? <li data-tm="work">workers</li> : null}
      </ul>
      <svg viewBox={`0 0 ${GW} ${GH}`} role="img" aria-label={`The fullest context reaches ${thousand(run.fullest)} tokens`}>
        {[0, 100_000, 200_000].map((v) => (
          <g key={v}>
            <line className={v === CONTEXT_WINDOW ? "tm-over" : "chart-grid"} x1={40} x2={GW} y1={y(v)} y2={y(v)} />
            <text className="chart-tick" x={34} y={y(v) + 4} textAnchor="end">
              {thousand(v)}
            </text>
          </g>
        ))}
        {spans.map((list, a) => {
          const i = list.findLastIndex((s) => s.from <= now);
          const last = list[i];
          const before = i > 0 ? list[i - 1]!.context : TEAM_SIZE_OF.setup;
          const tokens = last ? before + (last.context - before) * Math.min(1, (now - last.from) / Math.max(last.to - last.from, 1e-9)) : TEAM_SIZE_OF.setup;
          return (
            <g key={a} onPointerMove={tip.show(`${whoIs(a, workers)}: ${thousand(tokens)} tokens. Chance of a mistake in a part: ${percent(slipChance(tokens))}`)} onPointerLeave={tip.hide}>
              <rect className="tm-hit" x={42 + a * pitch} y={0} width={pitch} height={GH} />
              <rect className="tm-bar" data-lead={a ? undefined : ""} x={42 + a * pitch + pitch * 0.12} y={y(tokens)} width={pitch * 0.76} height={y(0) - y(tokens)} />
              <text className="chart-tick" x={42 + a * pitch + pitch / 2} y={GH - 8} textAnchor="middle">
                {a === 0 ? (workers > 8 ? "L" : workers ? "lead" : "agent") : workers <= 12 || a % 4 === 0 ? a : ""}
              </text>
            </g>
          );
        })}
        <line className="tm-soft" x1={40} x2={GW} y1={y(50_000)} y2={y(50_000)} />
        <text className="tm-note" x={GW - 2} y={y(CONTEXT_WINDOW) - 5} textAnchor="end">
          full
        </text>
      </svg>
      <p className="viz-axis-text">Dotted: from 50k on, mistakes get likelier. Workers start fresh, the lead gathers all reports.</p>
      {tip.node}
    </div>
  );
}

/* ── Team size ───────────────────────────────────────────────────────── */

function SizeFigure(p: { title: string; sizes: readonly TeamTally[]; at: number; value: (t: TeamTally) => number; show: (v: number) => string; tick: (v: number) => string; step: number; least: number; chain?: boolean }) {
  const tip = useTooltip();
  const H = 190;
  const top = Math.max(p.least, Math.ceil(Math.max(...p.sizes.map(p.value)) / p.step) * p.step);
  const x = (workers: number) => 50 + (workers / 24) * (GW - 64);
  const y = (v: number) => H - 38 - (v / top) * (H - 54);
  const chain = p.sizes[0]!.chain;
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">
        {p.title} <span className="tag">60 jobs</span>
      </h2>
      <svg viewBox={`0 0 ${GW} ${H}`} role="img" aria-label={p.sizes.map((t, i) => `${TEAM_SIZES[i]} workers: ${p.show(p.value(t))}`).join(", ")}>
        {Array.from({ length: Math.round(top / p.step) + 1 }, (_, i) => i * p.step).map((v) => (
          <g key={v}>
            <line className="chart-grid" x1={44} x2={GW - 8} y1={y(v)} y2={y(v)} />
            <text className="chart-tick" x={38} y={y(v) + 4} textAnchor="end">
              {p.tick(v)}
            </text>
          </g>
        ))}
        {[0, 4, 8, 12, 24].map((n) => (
          <text key={n} className="chart-tick" x={x(n)} y={H - 20} textAnchor="middle">
            {n || "alone"}
          </text>
        ))}
        <text className="chart-tick" x={(44 + GW) / 2} y={H - 4} textAnchor="middle">
          workers
        </text>
        {p.chain ? <line className="tm-soft" x1={44} x2={GW - 8} y1={y(chain)} y2={y(chain)} /> : null}
        <path className="tm-curve" d={p.sizes.map((t, i) => `${i ? "L" : "M"}${x(TEAM_SIZES[i]!).toFixed(1)} ${y(p.value(t)).toFixed(1)}`).join("")} />
        {p.sizes.map((t, i) => (
          <g key={i} onPointerMove={tip.show(`${TEAM_SIZES[i] ? `${TEAM_SIZES[i]} workers` : "One agent"}: ${p.show(p.value(t))}, ${percent(t.right)} right`)} onPointerLeave={tip.hide}>
            <circle className="tm-hit" cx={x(TEAM_SIZES[i]!)} cy={y(p.value(t))} r={10} />
            <circle className="tm-dot" data-on={TEAM_SIZES[i] === p.at ? "" : undefined} cx={x(TEAM_SIZES[i]!)} cy={y(p.value(t))} r={TEAM_SIZES[i] === p.at ? 6 : 4} />
          </g>
        ))}
      </svg>
      <p className="viz-axis-text">{p.chain ? `Dotted: the longest chain of parts that need each other, ${chain.toFixed(1)} min. No team beats it.` : "Everything read or written, by all agents together."}</p>
      {tip.node}
    </div>
  );
}
