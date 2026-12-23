import * as React from "react";
import { RAG, simulateRag, type ChunkSize, type RagDesign, type RagLoss, type RagResult, type SearchKind } from "@glassbox/inference-core";
import { Segmented, Slider } from "../components/controls";
import { Lesson, type LessonStep } from "../components/Lesson";
import { useTooltip } from "../components/Tooltip";
import { PlayerBar, usePlayer } from "../components/motion";
import { VisualizerPage } from "../components/VisualizerPage";
import { EXERCISES } from "../practice-files";
import { systemStage } from "../study/systems";
import { go } from "../study/route";
import "./viz.css";

const STAGE = systemStage("rag-system");
const BARE: RagDesign = { chunk: 300, overlap: false, search: "vector", rerank: false, k: 5, mayDecline: false, liveIndex: false };
const FULL: RagDesign = { chunk: 300, overlap: true, search: "hybrid", rerank: true, k: 5, mayDecline: true, liveIndex: true };
const LOAD = { documents: 100_000, exactShare: 0.35, seed: 1 };
type Load = typeof LOAD;
const SIZES = [1000, 10_000, 100_000, 1_000_000];
const KS = [1, 3, 5, 10, 20, 50];
const SEARCH: Record<SearchKind, string> = { vector: "Meaning", keyword: "Keyword", hybrid: "Both" };
const n = (x: number) => x.toLocaleString("en-US");
const pct = (x: number, digits = 0) => `${(x * 100).toFixed(digits)}%`;
const same = (a: object, b: object) => JSON.stringify(a) === JSON.stringify(b);
const LOSS: Record<Exclude<RagLoss, "none" | "absent">, string> = {
  cut: "passage cut in half by chunking",
  search: "search did not find it",
  rank: "found, but ranked below the prompt",
  stale: "answer was out of date",
  read: "in the prompt, but misread",
};

/** Length of the run on screen, and how long one question takes to cross the pipeline. */
const SECONDS = 13;
const TRIP = 2.6;

/** The same run, counting only the first `done` questions. */
function soFar(result: RagResult, done: number): RagResult {
  if (done >= result.questions.length) return result;
  const fates = { right: 0, declinedRightly: 0, declined: 0, wrong: 0 };
  const losses = { none: 0, absent: 0, cut: 0, stale: 0, search: 0, rank: 0, read: 0 };
  for (const q of result.questions.slice(0, done)) {
    fates[q.fate]++;
    losses[q.loss]++;
  }
  return { ...result, fates, losses };
}

export function RagPage({ tab }: { tab: string | null }) {
  const [design, setDesign] = React.useState<RagDesign>(BARE);
  const [load, setLoad] = React.useState<Load>(LOAD);
  const player = usePlayer(SECONDS);
  // A changed setting shows its result at once; new questions and examples are played.
  const change = (patch: Partial<RagDesign>) => {
    setDesign((d) => ({ ...d, ...patch }));
    player.finish();
  };
  const press = (patch: Partial<Load>) => {
    setLoad((l) => ({ ...l, ...patch }));
    if (patch.seed === undefined) player.finish();
    else player.show(0, 1);
  };
  const result = React.useMemo(() => simulateRag(design, load), [design, load]);
  const preset = (label: string, d: RagDesign, l: Partial<Load> = {}) => {
    const goal = { ...LOAD, ...l };
    return { label, run: () => (setDesign(d), setLoad(goal), player.show(0, 1)), on: same(design, d) && same(load, goal) };
  };
  const { fates } = result;
  const done = player.t >= 1 ? RAG.questions : Math.max(0, Math.floor(((player.t * SECONDS - TRIP) / (SECONDS - TRIP)) * RAG.questions));
  const live = React.useMemo(() => soFar(result, done), [result, done]);
  const handled = (fates.right + fates.declinedRightly) / RAG.questions;
  const wrong = fates.wrong / RAG.questions;
  const goals = [
    { text: "at least 90% handled well", now: pct(handled, 1), ok: handled >= 0.9 },
    { text: "at most 6% wrong answers", now: pct(wrong, 1), ok: wrong <= 0.06 },
    { text: "first word within 0.8 s", now: `${(result.firstTokenMs / 1000).toFixed(2)} s`, ok: result.firstTokenMs <= 800 },
    { text: "at most $11 per 1,000 questions", now: `$${result.dollarsPer1000.toFixed(2)}`, ok: result.dollarsPer1000 <= 11 },
  ];

  const OV = { ...BARE, overlap: true };
  const HY: RagDesign = { ...OV, search: "hybrid" };
  const steps: LessonStep[] = [
    {
      title: "Find it, then answer from it",
      body: (
        <>
          <p>
            A model does not know your company's documents. <b>RAG</b> searches them first and puts the best pieces in the prompt. If the right piece never arrives, the model cannot give the right answer,
            however good it is.
          </p>
          <p>The usual first version cuts documents into chunks, searches by meaning with embeddings, and sends the top five.</p>
        </>
      ),
      tries: SIZES.map((documents) => preset(n(documents), BARE, { documents })),
      watch: "A demo on 1,000 documents looks better than the same system on a million. More documents mean more wrong chunks that happen to score well.",
    },
    {
      title: "Do not cut the answer in half",
      body: (
        <>
          <p>
            An answer that sits on a chunk boundary is split, and neither half makes sense alone. With 300-token chunks that hits about one question in five. A little <b>overlap</b> between chunks prevents it.
          </p>
          <p>Size matters too. Small chunks lose their context. Large ones mix several topics, so they match nothing well, and they fill the prompt.</p>
        </>
      ),
      tries: [preset("No overlap", BARE), preset("Overlap", OV), preset("100 tokens", { ...OV, chunk: 100 }), preset("1,000 tokens", { ...OV, chunk: 1000 })],
      watch: "The Chunks box, and then “handled well”. 300 tokens does best here, but the right size depends on your documents.",
    },
    {
      title: "Two searches cover for each other",
      body: (
        <>
          <p>
            Search by <b>meaning</b> knows that “refund” and “money back” are alike. But it blurs exact things together: error codes, names, part numbers. <b>Keyword</b> search is the reverse.
          </p>
          <p>
            <b>Hybrid search</b> runs both and merges the lists by rank. In this library, 35% of questions ask for something exact.
          </p>
        </>
      ),
      tries: [preset("Meaning", OV), preset("Keyword", { ...OV, search: "keyword" }), preset("Both", HY)],
      watch: "The passages the search never finds drop from a quarter of all questions to under 2%.",
    },
    {
      title: "More chunks are not better",
      body: (
        <>
          <p>If the right chunk is ranked ninth, why not send twenty? Because the model has to read them all. It costs more, takes longer, and the answer gets lost among pages of other text.</p>
          <p>
            A <b>reranker</b> is the better fix. It reads the top {RAG.rerankDepth} candidates closely and puts the right one near the top, so a few chunks are enough.
          </p>
        </>
      ),
      tries: [preset("Top 5", HY), preset("Top 20", { ...HY, k: 20 }), preset("Top 50", { ...HY, k: 50 }), preset("Rerank, top 5", { ...HY, rerank: true })],
      watch: "From 5 to 50 chunks, right answers go down and the cost rises more than fivefold. Reranking beats them all for a dollar more.",
    },
    {
      title: "Let it say “I could not find that”",
      body: (
        <>
          <p>Some questions have no answer in the library, and some searches fail. A model that must answer will make something up, and it will sound just as sure as when it is right.</p>
          <p>
            Tell it that “not found” is a good answer. Also keep the index up to date: an old price that was found perfectly is still wrong.
          </p>
        </>
      ),
      tries: [preset("Must answer", { ...HY, rerank: true }), preset("May say not found", { ...HY, rerank: true, mayDecline: true }), preset("+ live index", FULL)],
      watch: "Wrong answers fall from 15% to 8% to 5%. The search is the same in all three.",
    },
  ];

  return (
    <VisualizerPage
      route="rag-system"
      tab={tab}
      name="RAG system"
      title="When the answer is wrong, find where it was lost."
      lede="1,000 questions go through a retrieval system. Each stage loses some of them. Fix the stages one by one until every goal is met."
      code={{
        title: "The whole pipeline, in plain Python",
        body: (
          <>
            Chunking, BM25 keyword search, rank fusion, reranking, a prompt with a budget, and recall to measure it. This is the reference answer to the exercise in the Practice tab, so try that first if you
            want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.ragSystem}
      questions={STAGE.questions}
      compute={STAGE.compute}
    >
      {(learning) => (
        <>
          <div className="lab" data-learning={learning ? "" : undefined}>
            <aside className="panel controls" aria-label="Library and design">
              <Slider label="Documents" value={SIZES.indexOf(load.documents)} min={0} max={SIZES.length - 1} display={n(load.documents)} onChange={(i) => press({ documents: SIZES[i]! })} />
              <Slider label="Questions about exact terms" value={load.exactShare * 100} min={0} max={100} step={5} display={`${Math.round(load.exactShare * 100)}%`} hint="Codes, names and numbers. The rest are about a meaning." onChange={(v) => press({ exactShare: v / 100 })} />
              <Segmented label="Chunk size, tokens" value={design.chunk} options={([100, 300, 1000] as const).map((v: ChunkSize) => ({ value: v, label: n(v) }))} onChange={(chunk) => change({ chunk })} />
              <Segmented label="Search by" value={design.search} options={(["vector", "keyword", "hybrid"] as const).map((v) => ({ value: v, label: SEARCH[v] }))} onChange={(search) => change({ search })} />
              <Slider label="Chunks in the prompt" value={KS.indexOf(design.k)} min={0} max={KS.length - 1} display={`${design.k}`} onChange={(i) => change({ k: KS[i]! })} />
              <div className="ctl" role="group" aria-label="More design choices">
                <div className="ctl-head">
                  <span>More design choices</span>
                </div>
                <div className="tries">
                  {(
                    [
                      ["overlap", "Overlap"],
                      ["rerank", "Reranker"],
                      ["mayDecline", "May say not found"],
                      ["liveIndex", "Live index"],
                    ] as const
                  ).map(([key, label]) => (
                    <button key={key} type="button" className="try" aria-pressed={design[key]} onClick={() => change({ [key]: !design[key] })}>
                      {label}
                    </button>
                  ))}
                </div>
              </div>
              <div className="tries">
                <button type="button" className="try" onClick={() => press({ seed: load.seed + 1 })}>
                  New questions
                </button>
                <button type="button" className="try" onClick={() => (setDesign(BARE), setLoad(LOAD))}>
                  Reset
                </button>
              </div>
            </aside>

            <section className="viz-main" aria-label="The pipeline">
              <PlayerBar player={player} label="Ask the questions">
                <b>{n(done)}</b> of {n(RAG.questions)} questions answered, <b>{n(live.fates.wrong)}</b> wrong
              </PlayerBar>
              <Pipeline design={design} result={live} clock={player.t < 1 ? player.t * SECONDS : null} onChange={change} />
              <Losses result={live} final={result} />
              <RecallChart design={design} load={load} onPick={(k) => change({ k })} />
              <dl className="viz-stats">
                <div data-status={handled < 0.5 ? "bad" : undefined}>
                  <dt>Handled well</dt>
                  <dd>
                    {pct(handled)}
                    <small>right, or rightly “not found”</small>
                  </dd>
                </div>
                <div data-status={wrong > 0.2 ? "bad" : undefined}>
                  <dt>Wrong answers</dt>
                  <dd>
                    {pct(wrong)}
                    <small>that sound just as sure</small>
                  </dd>
                </div>
                <div>
                  <dt>Cost</dt>
                  <dd>
                    ${result.dollarsPer1000.toFixed(2)}
                    <small>per 1,000 questions</small>
                  </dd>
                </div>
                <div>
                  <dt>First word</dt>
                  <dd>
                    {(result.firstTokenMs / 1000).toFixed(2)} s<small>after the question</small>
                  </dd>
                </div>
              </dl>
            </section>

            {learning ? <Lesson label="Lesson: a RAG system" steps={steps} onClose={() => go("rag-system")} /> : null}
          </div>
          <div className="below">
            <section className="panel" aria-labelledby="rg-goals">
              <h2 id="rg-goals">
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
              <p className="viz-axis-text">
                The goals fit {n(LOAD.documents)} documents. Now try a million. Which stage gives way, and what would you add?
              </p>
            </section>
            <section className="panel" aria-labelledby="rg-assumed">
              <h2 id="rg-assumed">What this simulation assumes</h2>
              <dl className="viz-facts">
                <dt>search</dt>
                <dd>
                  Every wrong chunk gets a random score, and the right one a higher score on average. {RAG.lookalikes} chunks per question are about nearly the same thing. A chunk's rank depends on how many
                  others beat it.
                </dd>
                <dt>reading</dt>
                <dd>
                  With the passage in the prompt, the model is right {pct(RAG.readWell)} of the time, less {pct(RAG.lossPer1000, 1)} for every 1,000 tokens of chunks.
                </dd>
                <dt>library</dt>
                <dd>
                  {pct(RAG.unanswerable)} of questions have no answer in it. With a nightly index, {pct(RAG.staleNightly)} of answers are out of date.
                </dd>
                <dt>so</dt>
                <dd>These are round numbers, not measurements of any search engine or model. On your own data, measure each stage; the shape of the problem is the same.</dd>
              </dl>
            </section>
          </div>
        </>
      )}
    </VisualizerPage>
  );
}

/* ── The pipeline, with what each stage loses ────────────────────────── */

function Pipeline({ design, result, clock, onChange }: { design: RagDesign; result: RagResult; clock: number | null; onChange: (patch: Partial<RagDesign>) => void }) {
  const l = result.losses;
  const lost = (count: number, what: string) => (count > 0 ? `${count} ${what}` : `none ${what}`);
  const BAD = 40;
  const W = 176;
  const at = (i: number) => i * (W + 19.5);
  const parts = [
    { id: "docs", x: at(0), y: 0, name: "Documents", value: lost(l.stale, "out of date"), note: design.liveIndex ? "indexed as they change" : "indexed every night", bad: l.stale > BAD / 4, on: design.liveIndex, toggle: () => onChange({ liveIndex: !design.liveIndex }) },
    { id: "chunk", x: at(1), y: 0, name: "Chunks", value: lost(l.cut, "cut in half"), note: `${design.chunk} tokens, ${design.overlap ? "overlap" : "no overlap"}`, bad: l.cut > BAD, on: design.overlap, toggle: () => onChange({ overlap: !design.overlap }) },
    { id: "index", x: at(2), y: 0, name: "Index", value: `${n(result.chunks)} chunks`, note: { vector: "embeddings", keyword: "words", hybrid: "embeddings and words" }[design.search], bad: false },
    { id: "search", x: at(0), y: 156, name: "Search", value: lost(l.search, "not found"), note: { vector: "by meaning only", keyword: "by keyword only", hybrid: "both, merged by rank" }[design.search], bad: l.search > BAD, on: design.search === "hybrid", toggle: () => onChange({ search: design.search === "hybrid" ? "vector" : "hybrid" }) },
    { id: "rerank", x: at(1), y: 156, name: "Reranker", value: design.rerank ? `reads the top ${RAG.rerankDepth}` : "not in use", note: design.rerank ? "adds 0.2 s" : "click to add", bad: false, on: design.rerank, optional: true, toggle: () => onChange({ rerank: !design.rerank }) },
    { id: "prompt", x: at(2), y: 156, name: "Prompt", value: lost(l.rank, "ranked too low"), note: `top ${design.k}: ${n(result.promptTokens)} tokens`, bad: l.rank > BAD },
    { id: "model", x: at(3), y: 156, name: "Model", value: lost(l.read, "misread"), note: design.mayDecline ? "may say “not found”" : "always answers", bad: l.read > BAD, on: design.mayDecline, toggle: () => onChange({ mayDecline: !design.mayDecline }) },
  ];
  const H = 92;
  // One dot for every fifth question, on a lane under the boxes.
  const LANE = 156 + H + 15;
  const FALLS: Partial<Record<RagLoss, number>> = { cut: at(0) + W / 2, search: at(0) + W / 2, rank: at(2) + W / 2, stale: at(3) + W / 2, read: at(3) + W / 2 };
  const dots =
    clock === null
      ? []
      : result.questions.flatMap((q, i) => {
          const f = (clock - (i / RAG.questions) * (SECONDS - TRIP)) / TRIP;
          if (i % 5 !== 0 || f < 0 || f > 1) return [];
          const x = f * (at(3) + W);
          const edge = FALLS[q.loss];
          if (edge === undefined || x < edge) return [{ i, x, y: LANE, lost: false, fade: 1 }];
          const drop = (x - edge) / 90;
          return drop < 1 ? [{ i, x: edge + 14 * drop, y: LANE + 26 * drop ** 2, lost: true, fade: 1 - drop ** 3 }] : [];
        });
  return (
    <div className="viz-figure">
      <h2 className="viz-figure-title">
        The pipeline <span className="tag">simulated</span>
      </h2>
      <svg viewBox="-2 -20 768 316" role="group" aria-label={`The pipeline. ${parts.map((p) => `${p.name}: ${p.value}`).join("; ")}.`}>
        <defs>
          <marker id="rg-head" viewBox="0 0 6 6" refX={5} refY={3} markerWidth={7} markerHeight={7} orient="auto">
            <path className="ah-head" d="M0 0.5 L5.5 3 L0 5.5 Z" />
          </marker>
        </defs>
        <text className="viz-axis-label" x={0} y={-8}>
          AHEAD OF TIME
        </text>
        <text className="viz-axis-label" x={0} y={148}>
          FOR EACH QUESTION
        </text>
        {[0, 1].map((i) => (
          <path key={i} className="ah-wire" d={`M${at(i) + W} ${H / 2} H${at(i + 1) - 2}`} markerEnd="url(#rg-head)" />
        ))}
        <path className="ah-wire" d={`M${at(2) + W / 2} ${H} V124 H${at(0) + W - 26} V152`} markerEnd="url(#rg-head)" />
        {[0, 1, 2].map((i) => (
          <path key={i} className="ah-wire" d={`M${at(i) + W} ${156 + H / 2} H${at(i + 1) - 2}`} markerEnd="url(#rg-head)" />
        ))}
        <path className="lane" d={`M0 ${LANE} H${at(3) + W}`} />
        {dots.map((d) => (
          <circle key={d.i} className="lane-dot" data-lost={d.lost ? "" : undefined} cx={d.x} cy={d.y} r={3.5} opacity={d.fade} />
        ))}
        {parts.map((p) => (
          <g
            key={p.id}
            className="ah-part"
            data-bad={p.bad ? "" : undefined}
            data-off={p.optional && !p.on ? "" : undefined}
            {...(p.toggle
              ? {
                  role: "button",
                  tabIndex: 0,
                  "aria-pressed": p.on,
                  "aria-label": `${p.name}: ${p.value}, ${p.note}`,
                  onClick: p.toggle,
                  onKeyDown: (e: React.KeyboardEvent) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      p.toggle();
                    }
                  },
                }
              : {})}
          >
            <rect x={p.x} y={p.y} width={W} height={H} />
            <text className="ah-name" x={p.x + 13} y={p.y + 27}>
              {p.name}
            </text>
            <text className="ah-value" x={p.x + 13} y={p.y + 51}>
              {p.bad ? "✗ " : ""}
              {p.value}
            </text>
            <text className="ah-note" x={p.x + 13} y={p.y + 72}>
              {p.note}
            </text>
          </g>
        ))}
      </svg>
      <p className="viz-axis-text">
        Numbers count questions out of {n(RAG.questions)}. Each dot is one question in five; it turns red and falls where its answer is lost. Click Documents, Chunks, Search, Reranker or Model to change them.
      </p>
    </div>
  );
}

/* ── What became of the questions, and why ───────────────────────────── */

function Losses({ result, final }: { result: RagResult; final: RagResult }) {
  const tip = useTooltip();
  const { fates, losses } = result;
  const W = 760;
  const total = RAG.questions;
  const groups = [
    { key: "right", label: "right", count: fates.right },
    { key: "rightly", label: "rightly “not found”", count: fates.declinedRightly },
    { key: "missed", label: "“not found”, but it was there", count: fates.declined },
    { key: "wrong", label: "wrong", count: fates.wrong },
  ];
  let x = 0;
  const reasons = (Object.keys(LOSS) as (keyof typeof LOSS)[]).map((key) => ({ key, count: losses[key] }));
  // The scale is set by the finished run, so it holds still while the bars grow.
  const top = Math.max(50, ...reasons.map((r) => final.losses[r.key]));
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">What became of {n(total)} questions</h2>
      <ul className="viz-legend">
        {groups.map((g) => (
          <li key={g.key} data-fate={g.key}>
            {g.label} {g.count}
          </li>
        ))}
      </ul>
      <svg viewBox={`0 0 ${W} 30`} role="img" aria-label={groups.map((g) => `${g.label}: ${g.count}`).join(", ")}>
        {groups.map((g) => {
          const width = (g.count / total) * W;
          const left = x;
          x += width;
          return <rect key={g.key} className="fate-bar" data-fate={g.key} x={left} y={0} width={Math.max(0, width - 2)} height={30} onPointerMove={tip.show(`${g.label}: ${g.count} of ${n(total)}`)} onPointerLeave={tip.hide} />;
        })}
      </svg>
      <h3 className="run-title">Where the answer was lost</h3>
      <ol className="prob-bars loss-bars">
        {reasons.map((r) => (
          <li key={r.key}>
            <span>{LOSS[r.key]}</span>
            <span className="prob-track">
              <span className="prob-after" style={{ width: `${(r.count / top) * 100}%` }} />
            </span>
            <span className="prob-value">{r.count}</span>
          </li>
        ))}
      </ol>
      <p className="viz-axis-text">Another {losses.absent} questions had no answer in the library.</p>
      {tip.node}
    </div>
  );
}

/* ── Recall for each number of chunks ────────────────────────────────── */

function RecallChart({ design, load, onPick }: { design: RagDesign; load: Load; onPick: (k: number) => void }) {
  const tip = useTooltip();
  const kinds = ["vector", "keyword", "hybrid"] as const;
  const curves = React.useMemo(() => kinds.map((search) => ({ search, recall: simulateRag({ chunk: design.chunk, overlap: design.overlap, rerank: design.rerank, liveIndex: false, mayDecline: false, k: 5, search }, load).recall })), [design.chunk, design.overlap, design.rerank, load]);
  const W = 760;
  const H = 230;
  const M = { left: 46, right: 100, top: 14, bottom: 40 };
  const x = (k: number) => M.left + (Math.log(k) / Math.log(50)) * (W - M.left - M.right);
  const y = (v: number) => H - M.bottom - v * (H - M.top - M.bottom);
  const active = curves.find((c) => c.search === design.search)!;
  // Labels sit at the line ends; push them apart when lines finish close together.
  const labels = curves.map((c) => ({ search: c.search, y: y(c.recall[49]!) + 4 })).sort((a, b) => a.y - b.y);
  labels.forEach((l, i) => {
    if (i > 0) l.y = Math.max(l.y, labels[i - 1]!.y + 15);
  });
  const nearest = (event: React.PointerEvent<SVGRectElement> | React.MouseEvent<SVGRectElement>) => {
    const box = event.currentTarget.getBoundingClientRect();
    const k = 50 ** Math.min(1, Math.max(0, (event.clientX - box.left) / box.width));
    return KS.reduce((a, b) => (Math.abs(Math.log(b / k)) < Math.abs(Math.log(a / k)) ? b : a));
  };
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">How often the right chunk is in the prompt</h2>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Recall with ${design.k} chunks: ${curves.map((c) => `${SEARCH[c.search]} ${pct(c.recall[design.k - 1]!)}`).join(", ")}.`}>
        {[0, 0.25, 0.5, 0.75, 1].map((v) => (
          <g key={v}>
            <path className="chart-grid" d={`M${M.left} ${y(v)} H${W - M.right}`} />
            <text className="chart-tick" x={M.left - 8} y={y(v) + 4} textAnchor="end">
              {pct(v)}
            </text>
          </g>
        ))}
        {KS.map((k) => (
          <text key={k} className="chart-tick" x={x(k)} y={H - M.bottom + 17} textAnchor="middle">
            {k}
          </text>
        ))}
        <text className="viz-axis-label" x={M.left} y={H - 5}>
          CHUNKS IN THE PROMPT
        </text>
        {[...curves].sort((a, b) => Number(a === active) - Number(b === active)).map((c) => (
          <path key={c.search} className="chart-line recall-line" data-on={c === active ? "" : undefined} d={c.recall.map((v, i) => `${i ? "L" : "M"}${x(i + 1).toFixed(1)} ${y(v).toFixed(1)}`).join(" ")} />
        ))}
        {labels.map((l) => (
          <text key={l.search} className="chart-here" opacity={l.search === design.search ? 1 : 0.65} x={W - M.right + 9} y={l.y}>
            {SEARCH[l.search]}
          </text>
        ))}
        <circle className="chart-dot" data-series="1" cx={x(design.k)} cy={y(active.recall[design.k - 1]!)} r={6} />
        <rect
          className="chart-hit"
          style={{ cursor: "pointer" }}
          x={M.left}
          y={M.top}
          width={W - M.left - M.right}
          height={H - M.top - M.bottom}
          onClick={(e) => onPick(nearest(e))}
          onPointerMove={(e) => {
            const k = nearest(e);
            tip.show(`Top ${k}: ${curves.map((c) => `${SEARCH[c.search].toLowerCase()} ${pct(c.recall[k - 1]!)}`).join(" · ")}`)(e);
          }}
          onPointerLeave={tip.hide}
        />
      </svg>
      <p className="viz-axis-text">This is recall, measured on questions the library can answer. Click to change the number of chunks.</p>
      {tip.node}
    </div>
  );
}
