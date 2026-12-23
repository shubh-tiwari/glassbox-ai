import * as React from "react";
import { LessonEnd } from "./Path";

export interface LessonStep {
  readonly title: string;
  readonly body: React.ReactNode;
  /** Buttons that change the real visualizer. `on` marks the choice that is currently set. */
  readonly tries?: readonly { readonly label: string; readonly run: () => void; readonly on?: boolean }[];
  readonly watch?: string;
}

/** A short lesson shown beside a visualizer. Its buttons drive the same state the controls do. */
export function Lesson({ label, steps, onClose }: { label: string; steps: readonly LessonStep[]; onClose: () => void }) {
  const [at, setAt] = React.useState(0);
  const step = steps[at]!;
  return (
    <aside className="panel lesson" aria-label={label}>
      <header className="lesson-head">
        <span>
          Lesson · {at + 1} / {steps.length}
        </span>
        <button type="button" className="lesson-close" onClick={onClose} aria-label="Close the lesson">
          Close
        </button>
      </header>
      <h2 className="lesson-title">{step.title}</h2>
      <div className="lesson-body">{step.body}</div>
      {step.tries ? (
        <div className="lesson-try">
          <span className="lesson-label">Try it</span>
          <div className="tries">
            {step.tries.map((t) => (
              <button key={t.label} type="button" className="try" aria-pressed={t.on} onClick={t.run}>
                {t.label}
              </button>
            ))}
          </div>
        </div>
      ) : null}
      {step.watch ? (
        <p className="lesson-watch">
          <span className="lesson-label">Watch</span>
          {step.watch}
        </p>
      ) : null}
      <nav className="lesson-nav" aria-label="Lesson steps">
        <button type="button" onClick={() => setAt((i) => i - 1)} disabled={at === 0}>
          ← Back
        </button>
        <span className="lesson-dots">
          {steps.map((item, i) => (
            <button key={item.title} type="button" aria-label={`Step ${i + 1}: ${item.title}`} aria-current={i === at ? "step" : undefined} onClick={() => setAt(i)} />
          ))}
        </span>
        <button type="button" data-primary="" onClick={() => setAt((i) => i + 1)} disabled={at === steps.length - 1}>
          Next →
        </button>
      </nav>
      {at === steps.length - 1 ? <LessonEnd /> : null}
    </aside>
  );
}
