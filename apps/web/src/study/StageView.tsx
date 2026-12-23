import * as React from "react";
import { QuestionList, type ResolvedCompute } from "./Questions";
import type { ComputeQuestion, Stage } from "./types";

export const resolveCompute = <C,>(q: ComputeQuestion<C>, ctx: C): ResolvedCompute => ({
  id: q.id,
  kind: q.kind,
  q: q.q(ctx),
  answer: q.answer(ctx),
  unit: q.unit,
  tolerance: q.tolerance ?? 0.02,
  working: q.working(ctx),
});

export interface StageViewProps<C> {
  readonly stage: Stage<C>;
  readonly ctx: C;
  /** Position in reading order, from 1. */
  readonly index: number;
  readonly total: number;
  readonly onStep: (delta: number) => void;
}

/** Everything about one stage: what it does, its numbers, a thing to try, and what you will be asked. */
export function StageView<C>({ stage, ctx, index, total, onStep }: StageViewProps<C>) {
  const compute = React.useMemo(() => (stage.compute ?? []).map((q) => resolveCompute(q, ctx)), [stage, ctx]);
  return (
    <section className="stage" aria-labelledby="stage-name">
      <header className="stage-head">
        <p className="eyebrow">
          Stage {index} of {total}
        </p>
        <h2 id="stage-name">{stage.name}</h2>
        <p className="stage-role">{stage.role}</p>
        <div className="stage-steps">
          <button type="button" onClick={() => onStep(-1)} disabled={index === 1}>
            ← Previous stage
          </button>
          <button type="button" data-primary="" onClick={() => onStep(1)} disabled={index === total}>
            Next stage →
          </button>
        </div>
      </header>
      <div className="stage-grid">
        <div className="stage-explain">
          <div className="panel">
            <h3>How it works</h3>
            <div className="prose">
              {stage.how(ctx).map((paragraph) => (
                <p key={paragraph}>{paragraph}</p>
              ))}
            </div>
            <h3>
              With the settings above <span className="tag">calculated</span>
            </h3>
            <dl className="facts">
              {stage.facts(ctx).map((fact) => (
                <React.Fragment key={fact.label}>
                  <dt>{fact.label}</dt>
                  <dd>{fact.value}</dd>
                </React.Fragment>
              ))}
            </dl>
            <h3>In current models</h3>
            <div className="prose">
              <p>{stage.now}</p>
            </div>
            {[stage.link, stage.link2].map((link) =>
              link ? (
                <a key={link.href} className="stage-link" href={link.href}>
                  {link.label} →
                </a>
              ) : null,
            )}
          </div>
          {stage.mini ? (
            <div className="panel" key={stage.id}>
              {stage.mini(ctx)}
            </div>
          ) : null}
        </div>
        <div className="panel stage-interview">
          <h3>What you will be asked</h3>
          <QuestionList key={stage.id} questions={stage.questions} compute={compute} />
        </div>
      </div>
    </section>
  );
}
