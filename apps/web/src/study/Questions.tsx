import * as React from "react";
import { useProgress, type Mark } from "./progress";
import { KIND_HINT, KIND_LABEL, type QKind, type Question } from "./types";

/** A compute question with its numbers filled in for the current settings. */
export interface ResolvedCompute {
  readonly id: string;
  readonly kind: QKind;
  readonly q: string;
  readonly answer: number;
  readonly unit: string;
  readonly tolerance: number;
  readonly working: string;
}

const KINDS: readonly QKind[] = ["concepts", "systems", "theory"];

const showNumber = (x: number) => x.toLocaleString("en-US", { maximumFractionDigits: Number.isInteger(x) ? 0 : 2 });

function MarkButtons({ id }: { id: string }) {
  const [marks, setMark] = useProgress();
  const current = marks[id];
  const toggle = (mark: Mark) => setMark(id, current === mark ? null : mark);
  return (
    <div className="q-marks" role="group" aria-label="Rate your answer">
      <button type="button" aria-pressed={current === "known"} onClick={() => toggle("known")}>
        Got it
      </button>
      <button type="button" aria-pressed={current === "review"} onClick={() => toggle("review")}>
        Review again
      </button>
    </div>
  );
}

export function QuestionCard({ question, where }: { question: Question; where?: React.ReactNode }) {
  const [open, setOpen] = React.useState(false);
  const [marks] = useProgress();
  return (
    <li className="q" data-mark={marks[question.id]}>
      <p className="q-meta">
        <span className="q-kind" data-kind={question.kind}>
          {KIND_LABEL[question.kind]}
        </span>
        {where}
      </p>
      <p className="q-text">{question.q}</p>
      {open ? (
        <div className="q-answer">
          <p>{question.a}</p>
          {question.follow ? (
            <>
              <p className="q-label">Likely follow-ups</p>
              <ul>
                {question.follow.map((f) => (
                  <li key={f}>{f}</li>
                ))}
              </ul>
            </>
          ) : null}
          <MarkButtons id={question.id} />
        </div>
      ) : (
        <button type="button" className="q-reveal" onClick={() => setOpen(true)}>
          Answer it out loud, then show the answer
        </button>
      )}
    </li>
  );
}

export function ComputeCard({ question, where }: { question: ResolvedCompute; where?: React.ReactNode }) {
  const [text, setText] = React.useState("");
  const [result, setResult] = React.useState<"right" | "wrong" | "shown" | null>(null);
  const [marks, setMark] = useProgress();

  // The numbers in the question follow the settings, so an old verdict no longer applies.
  React.useEffect(() => {
    setResult(null);
  }, [question.q, question.answer]);

  const check = (event: React.FormEvent) => {
    event.preventDefault();
    const value = Number(text.replace(/[,\s]/g, ""));
    if (text.trim() === "" || !Number.isFinite(value)) return;
    const right = Math.abs(value - question.answer) <= question.tolerance * Math.abs(question.answer) + 1e-9;
    setResult(right ? "right" : "wrong");
    setMark(question.id, right ? "known" : "review");
  };

  return (
    <li className="q" data-mark={marks[question.id]}>
      <p className="q-meta">
        <span className="q-kind" data-kind={question.kind}>
          {KIND_LABEL[question.kind]}
        </span>
        <span className="q-kind" data-kind="compute">
          Work it out
        </span>
        {where}
      </p>
      <p className="q-text">{question.q}</p>
      <form className="q-compute" onSubmit={check}>
        <input inputMode="decimal" value={text} onChange={(e) => setText(e.target.value)} placeholder="Your answer" aria-label={`Your answer${question.unit ? `, in ${question.unit}` : ""}`} />
        {question.unit ? <span className="q-unit">{question.unit}</span> : null}
        <button type="submit">Check</button>
        <button type="button" onClick={() => setResult("shown")}>
          Show working
        </button>
      </form>
      {result ? (
        <p className="q-verdict" data-result={result} role="status">
          {result === "right" ? "Correct. " : result === "wrong" ? "Not quite. " : ""}
          {question.working} = <b>{showNumber(question.answer)}</b> {question.unit}
        </p>
      ) : null}
    </li>
  );
}

export function QuestionList({ questions, compute }: { questions: readonly Question[]; compute: readonly ResolvedCompute[] }) {
  const [kind, setKind] = React.useState<QKind | "all">("all");
  const count = (k: QKind) => questions.filter((q) => q.kind === k).length + compute.filter((q) => q.kind === k).length;
  const shown = <T extends { kind: QKind }>(list: readonly T[]) => list.filter((q) => kind === "all" || q.kind === kind);
  return (
    <>
      <div className="q-filter" role="group" aria-label="Filter questions by interview type">
        <button type="button" aria-pressed={kind === "all"} onClick={() => setKind("all")}>
          All {questions.length + compute.length}
        </button>
        {KINDS.map((k) => (
          <button key={k} type="button" aria-pressed={kind === k} disabled={count(k) === 0} title={KIND_HINT[k]} onClick={() => setKind(k)}>
            {KIND_LABEL[k]} {count(k)}
          </button>
        ))}
      </div>
      <ol className="q-list">
        {shown(questions).map((q) => (
          <QuestionCard key={q.id} question={q} />
        ))}
        {shown(compute).map((q) => (
          <ComputeCard key={q.id} question={q} />
        ))}
      </ol>
    </>
  );
}
