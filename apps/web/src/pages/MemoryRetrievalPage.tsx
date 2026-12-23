import * as React from "react";
import { buildIndex, rank, retrieve, terms } from "@glassbox/inference-core";
import expected from "../../../../practice/06-memory-retrieval/expected.json";
import { Slider } from "../components/controls";
import { Lesson, type LessonStep } from "../components/Lesson";
import { PlayerBar, useGlide, usePlayer } from "../components/motion";
import { VisualizerPage } from "../components/VisualizerPage";
import { EXERCISES } from "../practice-files";
import { agentStage } from "../study/agents";
import { go } from "../study/route";
import "./viz.css";

const STAGE = agentStage("memory-retrieval");
const MEMORIES: readonly string[] = expected.memories;
const INDEX = buildIndex(MEMORIES);
const SAMPLES = ["How do I run the tests?", "Which database does staging use?", "When can I deploy?", "Where do I leave my automobile?"];

/** Seconds for scoring one note, for sorting them, and for putting one in the prompt. */
const SCORING = 0.35;
const SORTING = 1.1;
const TAKING = 0.7;

interface State {
  query: string;
  k: number;
  min: number;
}

export function MemoryRetrievalPage({ tab }: { tab: string | null }) {
  const [s, setS] = React.useState<State>({ query: SAMPLES[0]!, k: 3, min: 0 });
  const hits = rank(INDEX, s.query);
  const used = new Set(retrieve(INDEX, s.query, s.k, s.min).map((h) => h.doc));
  const queryTerms = [...new Set(terms(s.query))];
  const known = queryTerms.filter((t) => INDEX.idf.has(t));
  const player = usePlayer(MEMORIES.length * SCORING + SORTING + used.size * TAKING + 0.2);
  const set = (patch: Partial<State>) => {
    setS((prev) => ({ ...prev, ...patch }));
    player.finish();
  };
  /** A new example question is searched step by step; anything else shows its result at once. */
  const ask = (patch: Partial<State> & { query: string }) => {
    setS((prev) => ({ ...prev, ...patch }));
    if (patch.query === s.query) player.finish();
    else player.show(0, 1);
  };
  const clock = player.t >= 1 ? Infinity : player.t * (MEMORIES.length * SCORING + SORTING + used.size * TAKING + 0.2);
  const scored = Math.min(MEMORIES.length, Math.floor(clock / SCORING));
  const sorted = clock >= MEMORIES.length * SCORING + 0.3;
  const kept = hits.filter((h) => used.has(h.doc));
  const taken = Math.min(kept.length, Math.max(0, Math.floor((clock - MEMORIES.length * SCORING - SORTING) / TAKING + 1)));
  const inPrompt = new Set(kept.slice(0, taken).map((h) => h.doc));
  const rows = sorted ? hits : [...hits].sort((a, b) => a.doc - b.doc);
  const list = useGlide<HTMLOListElement>(rows.map((h) => h.doc).join(" "));
  const matching = hits.filter((h) => h.score > 0).length;

  const steps: LessonStep[] = [
    {
      title: "Memory is a search problem",
      body: (
        <>
          <p>
            An agent forgets everything when a conversation ends. To remember, it writes notes to a store. Before answering, it searches the store and puts the best few notes into its prompt. That step is
            called <b>retrieval</b>.
          </p>
          <p>If the search misses the right note, the model never sees it.</p>
        </>
      ),
      tries: SAMPLES.slice(0, 3).map((query) => ({ label: query, run: () => ask({ query, k: 3, min: 0 }), on: s.query === query })),
      watch: "The notes reorder by score. Those marked “in prompt” are what the model gets.",
    },
    {
      title: "Rare words count for more",
      body: (
        <>
          <p>
            “Database” appears in two notes and “staging” in one, so “staging” says more about which note you want. <b>IDF</b> measures this: the fewer notes a word appears in, the higher its weight.
          </p>
          <p className="sum">idf = ln((N + 1) ÷ (df + 1)) + 1</p>
          <p>Very common words like “the” and “does” are dropped altogether.</p>
        </>
      ),
      tries: [
        { label: "database", run: () => ask({ query: "database", k: 3, min: 0 }), on: s.query === "database" },
        { label: "staging database", run: () => ask({ query: "staging database", k: 3, min: 0 }), on: s.query === "staging database" },
      ],
      watch: "With “staging” added, the staging note pulls well ahead of the backup note.",
    },
    {
      title: "The score is an angle",
      body: (
        <>
          <p>
            Each text becomes a vector with one number per word, scaled to length 1. The score is the dot product of the two vectors, or <b>cosine similarity</b>: 1 when they point the same way, 0 when they
            share no words.
          </p>
          <p>Because of the scaling, a long note does not win just by containing more words.</p>
        </>
      ),
      tries: [
        { label: "An exact copy", run: () => ask({ query: MEMORIES[6]!, k: 3, min: 0 }), on: s.query === MEMORIES[6] },
        { label: "One word from it", run: () => ask({ query: "British", k: 3, min: 0 }), on: s.query === "British" },
      ],
      watch: "The exact copy scores 1.00. A single matching word scores much less.",
    },
    {
      title: "How many to keep",
      body: (
        <>
          <p>
            <b>k</b> limits how many notes go into the prompt, and a <b>minimum score</b> removes weak matches. Too few and you miss something. Too many and the model has to read past noise that you pay for
            on every turn.
          </p>
        </>
      ),
      tries: [
        { label: "k = 1", run: () => ask({ query: SAMPLES[0]!, k: 1, min: 0 }), on: s.k === 1 },
        { label: "k = 3", run: () => ask({ query: SAMPLES[0]!, k: 3, min: 0 }), on: s.k === 3 && s.min === 0 },
        { label: "k = 3, score ≥ 0.3", run: () => ask({ query: SAMPLES[0]!, k: 3, min: 0.3 }), on: s.min === 0.3 },
      ],
      watch: "The backup note matches only on “run”. It is noise here, and the minimum score removes it.",
    },
    {
      title: "Words are not meaning",
      body: (
        <>
          <p>
            This method sees words, not what they mean. Ask about an “automobile” and it finds nothing, though there is a note about car parking. It cannot match “deploy” with “deploys” either.
          </p>
          <p>
            <b>Embedding models</b> fix this by placing texts with similar meaning close together. The ranking step is the same cosine. Many systems run both, because keywords are better at exact names
            and codes.
          </p>
        </>
      ),
      tries: [
        { label: "automobile", run: () => ask({ query: SAMPLES[3]!, k: 3, min: 0 }), on: s.query === SAMPLES[3] },
        { label: "car", run: () => ask({ query: "Where do I leave my car?", k: 3, min: 0 }), on: s.query === "Where do I leave my car?" },
      ],
      watch: "“automobile” finds nothing; “car” finds the parking note.",
    },
  ];

  return (
    <VisualizerPage
      route="memory-retrieval"
      tab={tab}
      name="Memory retrieval"
      title="An agent only remembers what its search can find."
      lede="Here are twelve notes an agent has saved. Ask a question to see how each note is scored, why it matched, and which ones reach the model's prompt."
      code={{
        title: "A search engine in about 60 lines, no libraries",
        body: (
          <>
            <code>build_index</code> turns notes into TF-IDF vectors, <code>rank</code> scores them against a question and <code>retrieve</code> picks what goes into the prompt. This is the reference
            answer to the exercise in the Practice tab, so try that first if you want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.memoryRetrieval}
      questions={STAGE.questions}
      compute={STAGE.compute}
    >
      {(learning) => (
        <>
          <div className="lab" data-learning={learning ? "" : undefined}>
            <aside className="panel controls" aria-label="Retrieval settings">
              <div className="ctl">
                <div className="ctl-head">
                  <span>Example questions</span>
                </div>
                <div className="tries" data-stack="">
                  {SAMPLES.map((query) => (
                    <button key={query} type="button" className="try" aria-pressed={s.query === query} onClick={() => ask({ query })}>
                      {query}
                    </button>
                  ))}
                </div>
              </div>
              <Slider label="Keep at most · k" value={s.k} min={1} max={6} onChange={(k) => set({ k })} />
              <Slider label="Minimum score" value={s.min} min={0} max={0.6} step={0.05} display={s.min.toFixed(2)} onChange={(min) => set({ min })} />
              <p className="ctl-hint">The notes are invented for this example. The search is real: type anything.</p>
            </aside>

            <section className="viz-main" aria-label="Retrieval results">
              <PlayerBar player={player} label="Search the notes">
                {!sorted ? (
                  <>
                    Scoring note <b>{Math.min(MEMORIES.length, scored + 1)}</b> of {MEMORIES.length}: how many of the question's words does it share?
                  </>
                ) : taken < kept.length ? (
                  "Sorted by score. The best go into the prompt."
                ) : (
                  <>
                    <b>{kept.length}</b> of {MEMORIES.length} notes reached the prompt.
                  </>
                )}
              </PlayerBar>
              <div className="viz-figure">
                <label className="viz-figure-title" htmlFor="memory-query">
                  Ask the memory store
                </label>
                <input id="memory-query" className="query-input" type="text" value={s.query} maxLength={200} spellCheck={false} onChange={(e) => set({ query: e.target.value })} />
                <p className="query-terms" aria-live="polite">
                  {queryTerms.length === 0
                    ? "Nothing to search for: every word is a stopword."
                    : queryTerms.map((t) => (
                        <span key={t} data-unknown={INDEX.idf.has(t) ? undefined : ""}>
                          {t}
                          <small>{INDEX.idf.has(t) ? `idf ${INDEX.idf.get(t)!.toFixed(2)}` : "in no note"}</small>
                        </span>
                      ))}
                </p>
              </div>
              <div className="viz-figure">
                <h2 className="viz-figure-title">
                  Twelve notes, {sorted ? "best match first" : "in the order they were saved"} <span className="tag">calculated</span>
                </h2>
                <ol className="memory-list" ref={list}>
                  {rows.map((hit) => {
                    const seen = sorted || hit.doc < scored;
                    return (
                    <li key={hit.doc} data-key={hit.doc} data-used={inPrompt.has(hit.doc) ? "" : undefined} data-now={!sorted && hit.doc === scored ? "" : undefined} data-zero={seen && hit.score === 0 ? "" : undefined}>
                      <span className="memory-text">
                        <Marked text={MEMORIES[hit.doc]!} matched={seen ? hit.matched : []} />
                      </span>
                      <span className="viz-meter">
                        <span style={{ width: `${seen ? hit.score * 100 : 0}%` }} />
                      </span>
                      <span className="memory-score">{seen ? hit.score.toFixed(2) : ""}</span>
                      <span className="memory-state">{!seen ? "" : inPrompt.has(hit.doc) ? "✓ in prompt" : hit.score === 0 ? "no match" : used.has(hit.doc) || !sorted ? "match" : "left out"}</span>
                    </li>
                    );
                  })}
                </ol>
              </div>
            </section>

            {learning ? <Lesson label="Lesson: memory retrieval" steps={steps} onClose={() => go("memory-retrieval")} /> : null}
          </div>

          <div className="below">
            <section className="panel" aria-labelledby="mem-why">
              <h2 id="mem-why">Why the top note got its score</h2>
              {hits[0]!.score > 0 ? <ScoreTable query={s.query} doc={hits[0]!.doc} known={known} score={hits[0]!.score} /> : <p className="note">No note shares a word with this question, so every score is 0.</p>}
            </section>
            <section className="panel" aria-labelledby="mem-prompt">
              <h2 id="mem-prompt">What the model receives</h2>
              <pre className="prompt-box">
                {kept.length ? "Relevant notes:\n" : null}
                {kept.map((h) => (
                  <span key={h.doc} data-in={inPrompt.has(h.doc) ? "" : undefined}>{`- ${MEMORIES[h.doc]}\n`}</span>
                ))}
                {`${kept.length ? "\n" : ""}Question: ${s.query}`}
              </pre>
              <p className="note">
                {used.size ? `${used.size} of ${MEMORIES.length} notes included; ${matching - used.size} more matched but were left out.` : "No notes reach the prompt. The model has to answer without memory, or say it does not know."}
              </p>
            </section>
          </div>
        </>
      )}
    </VisualizerPage>
  );
}

/** A note with the words that matched the question highlighted. */
function Marked({ text, matched }: { text: string; matched: readonly string[] }) {
  return <>{text.split(/([A-Za-z0-9]+)/).map((part, i) => (matched.includes(part.toLowerCase()) ? <mark key={i}>{part}</mark> : <React.Fragment key={i}>{part}</React.Fragment>))}</>;
}

function ScoreTable({ query, doc, known, score }: { query: string; doc: number; known: readonly string[]; score: number }) {
  const q = buildQueryVector(query);
  const d = INDEX.vectors[doc]!;
  return (
    <>
      <table className="viz-table" data-plain="">
        <thead>
          <tr>
            <th scope="col">Word</th>
            <th scope="col">Question</th>
            <th scope="col">Note</th>
            <th scope="col">Product</th>
          </tr>
        </thead>
        <tbody>
          {known.map((t) => (
            <tr key={t} data-hidden={d.has(t) ? undefined : ""}>
              <th scope="row">{t}</th>
              <td>{q.get(t)!.toFixed(3)}</td>
              <td>{(d.get(t) ?? 0).toFixed(3)}</td>
              <td>{(q.get(t)! * (d.get(t) ?? 0)).toFixed(3)}</td>
            </tr>
          ))}
          <tr>
            <th scope="row">Score</th>
            <td />
            <td />
            <td>
              <b>{score.toFixed(3)}</b>
            </td>
          </tr>
        </tbody>
      </table>
      <p className="note">Weights in the two unit-length vectors. Words that appear in no note are ignored.</p>
    </>
  );
}

/** The question's unit vector, using the index's idf. */
function buildQueryVector(query: string): Map<string, number> {
  const counts = new Map<string, number>();
  for (const t of terms(query)) if (INDEX.idf.has(t)) counts.set(t, (counts.get(t) ?? 0) + 1);
  const weights = [...counts].map(([t, c]) => [t, c * INDEX.idf.get(t)!] as const);
  const norm = Math.hypot(...weights.map(([, x]) => x));
  return new Map(weights.map(([t, x]) => [t, x / norm]));
}
