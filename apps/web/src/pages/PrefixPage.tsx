import * as React from "react";
import { GiB, KiB, partTokens, PREFIX, PREFIX_TOKEN_BYTES, prefixTree, simulatePrefix, storedInRun, type PartKind, type PrefixDate, type PrefixDesign, type PrefixRequest, type PrefixResult, type PrefixRoute, type PrefixTraffic, type PrefixTree } from "@glassbox/inference-core";
import { Segmented, Slider } from "../components/controls";
import { Lesson, type LessonStep } from "../components/Lesson";
import { useTooltip } from "../components/Tooltip";
import { PlayerBar, usePlayer } from "../components/motion";
import { VisualizerPage } from "../components/VisualizerPage";
import { EXERCISES } from "../practice-files";
import { PREFIX_STAGE } from "../study/prefix";
import { go } from "../study/route";
import "./viz.css";
import "./prefix.css";

interface View extends PrefixDesign {
  readonly kind: PrefixTraffic;
  readonly perSecond: number;
}
const OPEN: View = { kind: "mix", perSecond: 2, reuse: true, date: "top", block: 256, memory: 4, gpus: 1, route: "turn" };
/** What the lesson changes one thing at a time from. */
const GOOD: View = { ...OPEN, date: "end", block: 64, memory: 8 };
const SEED = 1;
const BLOCKS = [16, 64, 256, 1024, 2048];
const MEMORY = [1, 2, 4, 8, 16];
const KINDS: Readonly<Record<PrefixTraffic, string>> = { mix: "Mix", chats: "Chats", documents: "Docs", agents: "Agents" };
const DATES: Readonly<Record<PrefixDate, string>> = { top: "Top, with time", day: "Top, day only", end: "In the question" };
const ROUTES: Readonly<Record<PrefixRoute, string>> = { turn: "Turns", same: "Same start", sameUnlessBusy: "Unless busy" };
const THREAD: Readonly<Record<PrefixRequest["traffic"], (turn: number) => string>> = { chats: (n) => `message ${n} of a chat`, documents: (n) => `question ${n} about a document`, agents: (n) => `step ${n} of an agent` };
const PARTS: Readonly<Record<PartKind, string>> = { instructions: "instructions and tools", date: "date", document: "document", chat: "conversation so far", question: "new message", answer: "answer" };
/** The challenge: always the same traffic, busier than the page opens with. */
const TEST = { kind: "mix", perSecond: 4, seed: SEED } as const;

const same = (a: View, b: View) => (Object.keys(OPEN) as (keyof View)[]).every((k) => a[k] === b[k]);
const count = (x: number) => Math.round(x).toLocaleString("en-US");
const pct = (x: number, digits = 1) => `${(x * 100).toFixed(digits)}%`;
const secs = (s: number) => (s >= 1 ? `${s.toFixed(s >= 10 ? 0 : 1)} s` : `${Math.round(s * 1000)} ms`);
const clock = (at: number) => `09:41:${String(Math.floor(at)).padStart(2, "0")}`;

export function PrefixPage({ tab }: { tab: string | null }) {
  const player = usePlayer(18);
  const [view, setView] = React.useState<View>(OPEN);
  const [seed, setSeed] = React.useState(SEED);
  const change = (patch: Partial<View>) => (player.finish(), setView((v) => ({ ...v, ...patch })));

  const run = React.useMemo(() => simulatePrefix(view, { kind: view.kind, perSecond: view.perSecond, seed }), [view, seed]);
  const tree = React.useMemo(() => prefixTree(run.blocks, view.gpus), [run, view.gpus]);
  // The clock runs until the last prompt is read, so a long line makes for a longer day.
  const length = React.useMemo(() => Math.max(...run.served.map((s) => s.first)), [run]);
  const now = player.t * length;
  /** The request that was being read last. */
  const current = React.useMemo(() => run.served.reduce((best, s, i) => (s.start <= now && (best < 0 || s.start >= run.served[best]!.start) ? i : best), -1), [run, now]);
  // Requests overlap, so a chosen one stays chosen until the clock moves on.
  const [chosen, setChosen] = React.useState({ i: 0, t: -1, run });
  const pick = chosen.t === player.t && chosen.run === run ? chosen.i : Math.max(0, current);
  const request = run.requests[pick]!;
  const served = run.served[pick]!;
  const show = (i: number) => {
    const t = Math.min(1, (run.served[i]!.first + 1e-6) / length);
    setChosen({ i, t, run });
    player.seek(t);
  };

  const test = React.useMemo(() => simulatePrefix(view, TEST), [view.reuse, view.date, view.block, view.memory, view.gpus, view.route]);
  const goals = [
    { text: "at least 78% of prompt tokens reused", now: pct(test.reusedShare), ok: test.reusedShare >= 0.78 },
    { text: "19 of 20 first tokens within 0.7 s", now: secs(test.slowWait), ok: test.slowWait <= 0.7 },
    { text: "at most 16 GiB for blocks, all GPUs together", now: `${view.memory * view.gpus} GiB`, ok: view.memory * view.gpus <= 16 },
    { text: "at least 2 GPUs, so that one may fail", now: String(view.gpus), ok: view.gpus >= 2 },
  ];

  const preset = (label: string, d: Partial<View>) => {
    const goal = { ...GOOD, ...d };
    return { label, run: () => (setView(goal), setSeed(SEED), player.show(0, 1)), on: same(view, goal) && seed === SEED };
  };
  const steps: LessonStep[] = [
    {
      title: "Do not read it twice",
      body: (
        <>
          <p>Before a model writes its first token, it reads the whole prompt and works out keys and values for each token. A chat sends its whole history again with every message, so most of that work was done before.</p>
          <p>
            <b>Prefix caching</b> keeps those keys and values when a request is done. The next prompt that starts the same way picks them up and reads only the rest.
          </p>
        </>
      ),
      tries: [preset("Throw away", { reuse: false }), preset("Keep", {})],
      watch: "Without reuse, the GPU cannot keep up and half of the people wait more than 4.2 s. With it, 81.8% of all prompt tokens are reused, and the typical wait is 65 ms.",
    },
    {
      title: "Only from the very start",
      body: (
        <>
          <p>The values of a token depend on every token before it. So a stored part only fits if everything before it is the same too, down to the last token.</p>
          <p>One line with the time at the top of the prompt changes with each request. Everything after it has to be read again.</p>
        </>
      ),
      tries: [preset("Time at the top", { date: "top" }), preset("Only the day", { date: "day" }), preset("In the question", {})],
      watch: "With the time at the top, nothing is ever reused. With only the day there, 81.9% is. Moving the time into the newest message gives 81.8%, and the model still knows it.",
    },
    {
      title: "Cut into blocks",
      body: (
        <>
          <p>
            Servers do not store single tokens but <b>blocks</b>. The key of a block is a hash of its tokens and of the key before it, so finding a match is a chain of quick lookups.
          </p>
          <p>Only full blocks count. Large ones waste what is left over at the end, small ones mean a longer list to look after.</p>
        </>
      ),
      tries: [preset("2,048 tokens", { block: 2048 }), preset("256", { block: 256 }), preset("16", { block: 16 })],
      watch: "Reuse is 67.6% with blocks of 2,048 tokens, 79.7% with 256 and 82.1% with 16. But the smallest ones make 5,460 different blocks to track instead of 345.",
    },
    {
      title: "What to forget",
      body: (
        <>
          <p>Blocks fill up the memory. The one that has not been used for longest goes first, but always from the end of a chain: without its beginning, a later block is useless.</p>
          <p>So the shared start survives, because someone always needs it, and old chats lose their tails.</p>
        </>
      ),
      tries: [preset("2 GiB", { memory: 2 }), preset("4 GiB", { memory: 4 }), preset("8 GiB", {})],
      watch: "Reuse falls from 81.8% with 8 GiB to 62.6% with 4 and 53.9% with 2. What remains there is mostly the instructions that all prompts share.",
    },
    {
      title: "Send it where its blocks are",
      body: (
        <>
          <p>Every GPU has its own blocks. If requests take turns, a chat often lands on a GPU that has never seen it.</p>
          <p>Always choosing the best match is worse: all prompts share the same start, so they all go to one GPU. The way out: follow the blocks, unless the line there is too long.</p>
        </>
      ),
      tries: [preset("Turns", { gpus: 2, perSecond: 6, block: 256 }), preset("Same start", { gpus: 2, perSecond: 6, block: 256, route: "same" }), preset("Unless busy", { gpus: 2, perSecond: 6, block: 256, route: "sameUnlessBusy" })],
      watch: "At 6 requests a second, turns reuse 60.1%. Same start sends all 240 requests to one GPU, and one in twenty waits over 17 s. Unless busy reuses 72.2%, and that wait is 723 ms.",
    },
  ];

  return (
    <VisualizerPage
      route="prefix-caching"
      tab={tab}
      name="Prefix caching"
      title="Same start, no second reading."
      lede="Prompts repeat themselves: the same instructions, the same document, the same chat. Keep the work for the part they share, and see how little it takes to lose it."
      code={{
        title: "Block keys, a store that forgets, and routing, in Python",
        body: (
          <>
            <code>block_keys</code> chains the hashes, <code>BlockStore</code> finds, holds and drops blocks, <code>choose_server</code> weighs a match against the line, and <code>first_token_seconds</code> and <code>prompt_price</code> say what it
            brings. This is the reference answer to the exercise in the Practice tab, so try that first if you want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.prefixCaching}
      questions={PREFIX_STAGE.questions}
      compute={PREFIX_STAGE.compute}
    >
      {(learning) => (
        <>
          <div className="lab" data-learning={learning ? "" : undefined}>
            <aside className="panel controls" aria-label="The server">
              <Segmented label="Requests" value={view.kind} options={(Object.keys(KINDS) as PrefixTraffic[]).map((value) => ({ value, label: KINDS[value] }))} onChange={(kind) => change({ kind })} />
              <Slider label="Requests per second" value={view.perSecond} min={1} max={6} onChange={(perSecond) => change({ perSecond })} />
              <Segmented label="After an answer, blocks are" value={view.reuse ? "keep" : "drop"} options={[{ value: "drop", label: "Thrown away" }, { value: "keep", label: "Kept" }]} onChange={(v) => change({ reuse: v === "keep" })} />
              <div className="ctl" role="group" aria-label="Date and time in the prompt">
                <div className="ctl-head">
                  <span>Date in the prompt</span>
                </div>
                <div className="tries px-dates">
                  {(Object.keys(DATES) as PrefixDate[]).map((date) => (
                    <button key={date} type="button" className="try" aria-pressed={view.date === date} onClick={() => change({ date })}>
                      {DATES[date]}
                    </button>
                  ))}
                </div>
              </div>
              <Slider label="Tokens per block" value={BLOCKS.indexOf(view.block)} min={0} max={BLOCKS.length - 1} display={count(view.block)} onChange={(i) => change({ block: BLOCKS[i]! })} />
              <Slider label="Memory for blocks, per GPU" value={MEMORY.indexOf(view.memory)} min={0} max={MEMORY.length - 1} display={`${view.memory} GiB`} onChange={(i) => change({ memory: MEMORY[i]! })} />
              <Segmented label="GPUs" value={view.gpus} options={[1, 2, 4].map((value) => ({ value, label: String(value) }))} onChange={(gpus) => change({ gpus })} />
              <Segmented label="Send a request by" value={view.route} options={(Object.keys(ROUTES) as PrefixRoute[]).map((value) => ({ value, label: ROUTES[value], disabled: view.gpus === 1 }))} onChange={(route) => change({ route })} />
              <div className="tries">
                <button type="button" className="try" onClick={() => (setSeed((s) => s + 1), player.show(0, 1))}>
                  New requests
                </button>
                <button type="button" className="try" onClick={() => (setView(OPEN), setSeed(SEED), player.show(0, 1))}>
                  Reset
                </button>
              </div>
            </aside>

            <section className="viz-main" aria-label="Requests and stored blocks">
              <PlayerBar player={player} label="Requests">
                <b>{now.toFixed(1)} s</b> · request {pick + 1} of {run.requests.length}: <b>{count(served.reused)}</b> of {count(served.prompt)} tokens reused
              </PlayerBar>
              <TreeFigure view={view} run={run} tree={tree} now={now} pick={pick} />
              <PromptFigure view={view} request={request} reused={served.reused} prompt={served.prompt} read={Math.min(1, Math.max(0, (now - served.start) / (served.first - served.start)))} wait={served.first - request.at} line={served.start - request.at} />
              <dl className="viz-stats">
                <div data-status={run.reusedShare < 0.5 ? "bad" : undefined}>
                  <dt>Prompt tokens reused</dt>
                  <dd>
                    {pct(run.reusedShare)}
                    <small>of {count(run.served.reduce((s, x) => s + x.prompt, 0))}</small>
                  </dd>
                </div>
                <div data-status={run.typicalWait > 1 ? "bad" : undefined}>
                  <dt>First token after</dt>
                  <dd>
                    {secs(run.typicalWait)}
                    <small>one in twenty: over {secs(run.slowWait)}</small>
                  </dd>
                </div>
                <div>
                  <dt>Price of the prompts</dt>
                  <dd>
                    {pct(run.price, 0)}
                    <small>of the price without reuse</small>
                  </dd>
                </div>
                <div>
                  <dt>Most memory used</dt>
                  <dd>
                    {((run.peakBlocks * view.block * PREFIX_TOKEN_BYTES) / GiB).toFixed(1)} GiB
                    <small>
                      {count(run.blocks.length)} different blocks, {count(run.evicted)} dropped
                    </small>
                  </dd>
                </div>
              </dl>
              <RequestsFigure run={run} now={now} pick={pick} onPick={show} />
            </section>

            {learning ? <Lesson label="Lesson: prefix caching" steps={steps} onClose={() => go("prefix-caching")} /> : null}
          </div>
          <div className="below">
            <section className="panel" aria-labelledby="px-goals">
              <h2 id="px-goals">
                Read less, answer sooner: {goals.filter((g) => g.ok).length} of {goals.length} goals met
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
              <p className="viz-axis-text">Your design is always tested with the mix at 4 requests a second, whatever is playing above. Once it passes, try 1 GPU with 16 GiB: what do you gain, and what do you risk?</p>
            </section>
            <section className="panel" aria-labelledby="px-paper">
              <h2 id="px-paper">
                Size it on paper <span className="tag">calculated</span>
              </h2>
              <dl className="viz-facts">
                <dt>one token</dt>
                <dd>
                  2 × 32 layers × 8 heads × 128 numbers × 2 bytes = <b>{PREFIX_TOKEN_BYTES / KiB} KiB</b>, on an 8B model
                </dd>
                <dt>the start</dt>
                <dd>
                  {count(PREFIX.instructions)} tokens of instructions take {Math.round((PREFIX.instructions * PREFIX_TOKEN_BYTES) / GiB * 1024)} MiB, and are stored once for everyone
                </dd>
                <dt>memory</dt>
                <dd>
                  {view.memory} GiB ÷ {PREFIX_TOKEN_BYTES / KiB} KiB = <b>{count((view.memory * GiB) / PREFIX_TOKEN_BYTES)} tokens</b> on each GPU, or {count((view.memory * GiB) / PREFIX_TOKEN_BYTES / view.block)} blocks
                </dd>
                <dt>left over</dt>
                <dd>About half a block at the end of each prompt is read again: {count(view.block / 2)} tokens</dd>
                <dt>safety</dt>
                <dd>A fast first token tells that someone sent this start before. So share blocks inside one company, not between customers</dd>
                <dt>assumed</dt>
                <dd>
                  A GPU reads {count(PREFIX.readSpeed)} tokens a second, one prompt after another. A reused token costs a tenth of a new one. Lengths and times are made up, but the blocks are matched and dropped for real
                </dd>
              </dl>
            </section>
          </div>
        </>
      )}
    </VisualizerPage>
  );
}

/* ── The tree of stored blocks ───────────────────────────────────────── */

const [TREE_W, TREE_H, TREE_TOP] = [762, 300, 22];

function TreeFigure({ view, run, tree, now, pick }: { view: View; run: PrefixResult; tree: PrefixTree; now: number; pick: number }) {
  const tip = useTooltip();
  const served = run.served[pick]!;
  const longest = React.useMemo(() => Math.max(...run.served.map((s, i) => s.prompt + run.requests[i]!.answer.tokens)), [run]);
  const x = (tokens: number) => (tokens / longest) * TREE_W;
  const row = TREE_H / Math.max(1, tree.rows);
  const gap = Math.min(1.5, row * 0.25);
  const y = (r: number) => TREE_TOP + r * row;
  const read = Math.min(1, Math.max(0, (now - served.start) / (served.first - served.start)));
  const reached = served.reused + (served.prompt - served.reused) * read;

  // The current request on top of the tree: reused in blue, newly read in orange.
  const mine = new Map<number, number>();
  for (const id of served.path) mine.set(tree.runOf[id]!, (mine.get(tree.runOf[id]!) ?? 0) + 1);
  const box = (from: number, to: number, top: number, rows: number) => (to > from ? `M${x(from).toFixed(1)} ${(y(top) + gap / 2).toFixed(2)}H${x(to).toFixed(1)}V${(y(top + rows) - gap / 2).toFixed(2)}H${x(from).toFixed(1)}z` : "");
  let [kept, gone, blue, orange] = ["", "", "", ""];
  tree.runs.forEach((r, i) => {
    const from = r.depth * view.block;
    const n = storedInRun(r, now);
    kept += box(from, from + n * view.block, r.top, r.rows);
    if (n < r.blocks.length && r.stored[0]!.from <= now) gone += box(from + n * view.block, from + r.blocks.length * view.block, r.top, r.rows);
    const part = mine.get(i);
    if (part) {
      const to = from + part * view.block;
      blue += box(from, Math.min(to, served.reused), r.top, r.rows);
      orange += box(Math.max(from, served.reused), Math.min(to, reached), r.top, r.rows);
    }
  });
  const bands = Array.from({ length: view.gpus }, (_, gpu) => {
    const own = tree.runs.filter((r) => r.gpu === gpu);
    return { gpu, top: Math.min(...own.map((r) => r.top)), end: Math.max(...own.map((r) => r.top + r.rows)), any: own.length > 0 };
  });
  const start = view.date === "end" ? 0 : PREFIX.date;
  const used = tree.runs.reduce((sum, r) => sum + storedInRun(r, now), 0);
  const hover = (e: React.PointerEvent<SVGSVGElement>) => {
    const area = e.currentTarget.getBoundingClientRect();
    const [tx, ty] = [((e.clientX - area.left) / area.width) * TREE_W * (longest / TREE_W), (((e.clientY - area.top) / area.height) * (TREE_TOP + TREE_H + 26) - TREE_TOP) / row];
    const hit = tree.runs.find((r) => ty >= r.top && ty < r.top + r.rows && tx >= r.depth * view.block && tx < (r.depth + r.blocks.length) * view.block);
    if (!hit || hit.stored[0]!.from > now) return tip.hide();
    const n = storedInRun(hit, now);
    tip.show(`Tokens ${count(hit.depth * view.block)} to ${count((hit.depth + hit.blocks.length) * view.block)}${view.gpus > 1 ? ` on GPU ${hit.gpu + 1}` : ""}: ${hit.rows === 1 ? "one prompt" : `shared by ${hit.rows} different endings`}, ${n} of ${hit.blocks.length} blocks stored`)(e);
  };
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">
        Stored blocks, from the start of the prompt <span className="tag">simulated</span>
      </h2>
      <ul className="viz-legend">
        <li data-key="weights">reused by this request</li>
        <li data-key="kv">read by this request</li>
        <li data-px="kept">stored</li>
        <li data-px="gone">dropped</li>
      </ul>
      <svg viewBox={`0 0 764 ${TREE_TOP + TREE_H + 26}`} role="img" aria-label={`${count(used)} blocks stored after ${now.toFixed(0)} seconds. ${tree.rows} different prompt endings share their beginnings.`} onPointerMove={hover} onPointerLeave={tip.hide}>
        <rect className="px-field" x={0} y={TREE_TOP} width={TREE_W} height={TREE_H} />
        <path className="px-gone" d={gone} />
        <path className="px-kept" d={kept} />
        <path className="px-new" d={orange} />
        <path className="px-hit" d={blue} />
        {view.reuse ? null : (
          <>
            <path className="px-new" d={`M0 ${TREE_TOP + 130}h${x(reached)}v40h${-x(reached)}z`} />
            <text className="chart-here" x={TREE_W / 2} y={TREE_TOP + 90} textAnchor="middle">
              Nothing is kept. Every prompt is read from the start.
            </text>
          </>
        )}
        {bands.map((b) =>
          b.any && view.gpus > 1 ? (
            <g key={b.gpu}>
              {b.top > 0 ? <path className="px-band" d={`M0 ${y(b.top)}H${TREE_W}`} /> : null}
              <text className="px-label" x={TREE_W - 6} y={y(b.top) + 14} textAnchor="end">
                GPU {b.gpu + 1}
              </text>
            </g>
          ) : null,
        )}
        <path className="px-brace" d={`M${x(start) + 1} 18v-5H${x(start + PREFIX.instructions) - 1}v5`} />
        <text className="chart-tick" x={x(start + PREFIX.instructions / 2)} y={9} textAnchor="middle">
          instructions and tools
        </text>
        <text className="chart-tick" x={x(start + PREFIX.instructions) + 8} y={16}>
          documents and conversations
        </text>
        {Array.from({ length: Math.floor(longest / 2000) + 1 }, (_, i) => i * 2000).map((t) => (
          <text key={t} className="chart-tick" x={Math.max(0, x(t))} y={TREE_TOP + TREE_H + 18} textAnchor={t ? (x(t) > TREE_W - 40 ? "end" : "middle") : "start"}>
            {t ? count(t) : "token 0"}
          </text>
        ))}
      </svg>
      <p className="viz-axis-text" data-steady="">
        Every way a prompt goes on has its own row. What several prompts share is stored once, as a taller box over all their rows. {view.date === "top" && view.reuse ? "Here no two prompts share even the first block, because the time differs." : ""}
      </p>
      {tip.node}
    </div>
  );
}

/* ── One prompt from start to end ────────────────────────────────────── */

function PromptFigure({ view, request, reused, prompt, read, wait, line }: { view: View; request: PrefixRequest; reused: number; prompt: number; read: number; wait: number; line: number }) {
  const W = 762;
  const x = (tokens: number) => (tokens / prompt) * W;
  // Earlier messages, with the dates inside them, count as one piece.
  const pieces: { kind: PartKind; from: number; to: number }[] = [];
  let at = 0;
  request.parts.forEach((p, i) => {
    const later = request.parts.slice(i + 1).some((q) => q.kind === "chat");
    const kind: PartKind = p.kind === "date" && later && i > 0 ? "chat" : p.kind;
    const last = pieces.at(-1);
    if (last?.kind === kind) last.to = at + p.tokens;
    else pieces.push({ kind, from: at, to: at + p.tokens });
    at += p.tokens;
  });
  const reach = reused + (prompt - reused) * read;
  const blocks = Math.floor(prompt / view.block);
  const date = view.date === "day" ? "29 Dec" : clock(request.at);
  const near = pieces.findIndex((p) => p.kind === "date");
  return (
    <div className="viz-figure">
      <h2 className="viz-figure-title">This prompt, up close: {THREAD[request.traffic](request.turn)}</h2>
      <svg viewBox="0 0 764 98" role="img" aria-label={`${pieces.map((p) => `${PARTS[p.kind]} ${count(p.to - p.from)} tokens`).join(", ")}. ${count(reused)} tokens reused, ${count(prompt - reused)} read.`}>
        {pieces.map((p, i) => {
          const wide = x(p.to - p.from);
          return (
            <g key={i}>
              <rect className="px-piece" data-kind={p.kind} x={x(p.from)} y={22} width={Math.max(2.5, wide - 1)} height={24} />
              {wide > PARTS[p.kind].length * 7 + 8 ? (
                <text className="px-name" x={x(p.from) + 7} y={38}>
                  {PARTS[p.kind]}
                </text>
              ) : null}
            </g>
          );
        })}
        {near >= 0 ? (
          <text className="chart-tick" x={near ? W : 0} y={13} textAnchor={near ? "end" : "start"}>
            {near ? `“${date}” and the new message ↓` : `↓ “${date}”`}
          </text>
        ) : null}
        <rect className="px-field" x={0} y={52} width={W} height={24} />
        <rect className="px-hit" x={0} y={52} width={x(reused)} height={24} />
        <rect className="px-new" x={x(reused)} y={52} width={Math.max(0, x(reach - reused))} height={24} />
        {x(view.block) >= 4 ? Array.from({ length: blocks }, (_, i) => <path key={i} className="px-cut" d={`M${x((i + 1) * view.block)} 52v24`} />) : null}
        <text className="chart-tick" x={0} y={93}>
          {reused ? `${count(reused)} reused` : "nothing reused"}
        </text>
        <text className="chart-tick" x={W} y={93} textAnchor="end">
          {count(prompt - reused)} read, {count(prompt % view.block)} of them after the last full block
        </text>
      </svg>
      <p className="viz-axis-text">
        First token after {secs(wait)}: {secs(line)} in line, {secs(wait - line)} of reading. {x(view.block) >= 4 ? "Thin lines are the ends of blocks." : `${count(blocks)} full blocks, too small to draw.`}
      </p>
    </div>
  );
}

/* ── All requests: tokens reused and read, and the wait ──────────────── */

function RequestsFigure({ run, now, pick, onPick }: { run: PrefixResult; now: number; pick: number; onPick: (i: number) => void }) {
  const tip = useTooltip();
  const [left, right] = [52, 760];
  const n = run.requests.length;
  const step = (right - left) / n;
  const most = Math.max(...run.served.map((s) => s.prompt));
  const h = (tokens: number) => (tokens / most) * 110;
  const [LOW, HIGH] = [0.001, 100];
  const wy = (s: number) => 250 - (Math.log10(Math.min(HIGH, Math.max(LOW, s)) / LOW) / Math.log10(HIGH / LOW)) * 90;
  const at = (e: React.PointerEvent<SVGElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    return Math.min(n - 1, Math.max(0, Math.floor(((e.clientX - box.left) / box.width) * n)));
  };
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">
        Every request <span className="tag">click one to go there</span>
      </h2>
      <ul className="viz-legend">
        <li data-key="weights">tokens reused</li>
        <li data-key="kv">tokens read</li>
        <li data-px="dot">wait for the first token</li>
      </ul>
      <svg viewBox="0 0 764 270" role="group" aria-label="All requests in order of arrival">
        {[0, Math.floor(most / 2000) * 1000, Math.floor(most / 2000) * 2000].map((t) => (
          <g key={t}>
            <path className="chart-grid" d={`M${left} ${124 - h(t)}H${right}`} />
            <text className="chart-tick" x={left - 6} y={128 - h(t)} textAnchor="end">
              {count(t)}
            </text>
          </g>
        ))}
        {[0.01, 0.1, 1, 10].map((s) => (
          <g key={s}>
            <path className="chart-grid" d={`M${left} ${wy(s)}H${right}`} />
            <text className="chart-tick" x={left - 6} y={wy(s) + 4} textAnchor="end">
              {s < 1 ? `${s * 1000} ms` : `${s} s`}
            </text>
          </g>
        ))}
        {run.served.map((s, i) => {
          if (s.start > now) return null;
          const x = left + i * step;
          const done = Math.min(1, (now - s.start) / (s.first - s.start));
          const [reused, read] = [h(s.reused), h((s.prompt - s.reused) * done)];
          return (
            <g key={i} className="px-column" data-on={i === pick ? "" : undefined}>
              <rect className="px-hit" x={x} y={124 - reused} width={Math.max(1, step - 1.2)} height={reused} />
              <rect className="px-new" x={x} y={124 - reused - read} width={Math.max(1, step - 1.2)} height={read} />
              {done === 1 ? <circle className="px-wait" cx={x + step / 2} cy={wy(s.first - run.requests[i]!.at)} r={Math.min(3.2, step * 0.42)} /> : null}
            </g>
          );
        })}
        {run.served[pick]!.start <= now ? <path className="px-mark" d={`M${left + (pick + 0.5) * step} 130v8m-4 -4l4 -4l4 4`} /> : null}
        <rect
          className="px-touch"
          x={left}
          y={4}
          width={right - left}
          height={250}
          role="slider"
          tabIndex={0}
          aria-label="Request to look at"
          aria-valuemin={1}
          aria-valuemax={n}
          aria-valuenow={pick + 1}
          aria-valuetext={`Request ${pick + 1}: ${count(run.served[pick]!.reused)} of ${count(run.served[pick]!.prompt)} tokens reused`}
          onClick={(e) => onPick(at(e as unknown as React.PointerEvent<SVGElement>))}
          onKeyDown={(e) => {
            const by = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1 }[e.key];
            if (!by) return;
            e.preventDefault();
            onPick(Math.min(n - 1, Math.max(0, pick + by)));
          }}
          onPointerMove={(e) => {
            const i = at(e);
            const [s, r] = [run.served[i]!, run.requests[i]!];
            if (s.start > now) return tip.hide();
            tip.show(`Request ${i + 1}, ${THREAD[r.traffic](r.turn)}: ${count(s.reused)} of ${count(partTokens(r.parts))} tokens reused, first token after ${secs(s.first - r.at)}`)(e);
          }}
          onPointerLeave={tip.hide}
        />
        <text className="chart-tick" x={left} y={268}>
          in order of arrival →
        </text>
      </svg>
      {tip.node}
    </div>
  );
}
