import * as React from "react";
import { ComputeCard, QuestionCard, type ResolvedCompute } from "../study/Questions";
import { resolveCompute } from "../study/StageView";
import { AGENT_STAGES } from "../study/agents";
import { PARAMETER_STAGE } from "../study/architecture";
import { IMAGE_TRACK, defaultImageCtx } from "../study/image";
import { useProgress } from "../study/progress";
import { BATCHING_STAGE } from "../study/serving";
import { SYSTEM_STAGES } from "../study/systems";
import { TRAINING_STAGES } from "../study/training";
import { TEXT_TRACK, defaultTextCtx } from "../study/text";
import { KIND_HINT, KIND_LABEL, type QKind, type Question, type Track } from "../study/types";
import "../study/study.css";

type TrackId = "text" | "image" | "training" | "agents" | "systems";
const TRACK_LABEL: Record<TrackId, string> = { text: "Text", image: "Image", training: "Training", agents: "Agents", systems: "System design" };

interface Item {
  readonly id: string;
  readonly kind: QKind;
  readonly track: TrackId;
  /** Where the question is explained. */
  readonly href: string;
  readonly stageName: string;
  readonly talk?: Question;
  readonly compute?: ResolvedCompute;
}

function itemsOf<C>(track: Track<C>, ctx: C): Item[] {
  return track.stages.flatMap((stage) => [
    ...stage.questions.map((q): Item => ({ id: q.id, kind: q.kind, track: track.id, href: `#/${track.id}/${stage.id}`, stageName: stage.name, talk: q })),
    ...(stage.compute ?? []).map((q): Item => ({ id: q.id, kind: q.kind, track: track.id, href: `#/${track.id}/${stage.id}`, stageName: stage.name, compute: resolveCompute(q, ctx) })),
  ]);
}

const PAGE_ITEMS: readonly Item[] = [{ stage: PARAMETER_STAGE, track: "text" as const }, { stage: BATCHING_STAGE, track: "text" as const }, ...TRAINING_STAGES.map((stage) => ({ stage, track: "training" as const })), ...AGENT_STAGES.map((stage) => ({ stage, track: "agents" as const })), ...SYSTEM_STAGES.map((stage) => ({ stage, track: "systems" as const }))].flatMap(({ stage, track }) => {
  const where = { track, href: `#/${stage.id}`, stageName: stage.name };
  return [...stage.questions.map((q): Item => ({ id: q.id, kind: q.kind, talk: q, ...where })), ...stage.compute.map((q): Item => ({ id: q.id, kind: q.kind, compute: q, ...where }))];
});

/** Numeric questions here use each track's default settings; the numbers are stated in the question. */
const ALL: readonly Item[] = [...itemsOf(TEXT_TRACK, defaultTextCtx()), ...itemsOf(IMAGE_TRACK, defaultImageCtx()), ...PAGE_ITEMS];

type Status = "all" | "new" | "review" | "known";
const STATUS_LABEL: Record<Status, string> = { all: "All", new: "Not answered", review: "Review again", known: "Got it" };

function Filter<T extends string>({ label, value, options, onChange }: { label: string; value: T; options: readonly { value: T; label: string; title?: string }[]; onChange: (value: T) => void }) {
  return (
    <div className="q-filter" role="group" aria-label={label}>
      <span className="q-filter-name">{label}</span>
      {options.map((o) => (
        <button key={o.value} type="button" aria-pressed={o.value === value} title={o.title} onClick={() => onChange(o.value)}>
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function PracticePage() {
  const [marks] = useProgress();
  const [track, setTrack] = React.useState<"all" | TrackId>("all");
  const [kind, setKind] = React.useState<QKind | "all">("all");
  const [status, setStatus] = React.useState<Status>("all");

  const inScope = ALL.filter((item) => (track === "all" || item.track === track) && (kind === "all" || item.kind === kind));
  const shown = inScope.filter((item) => status === "all" || (status === "new" ? !marks[item.id] : marks[item.id] === status));
  const known = inScope.filter((item) => marks[item.id] === "known").length;
  const review = inScope.filter((item) => marks[item.id] === "review").length;

  return (
    <>
      <header className="page-head">
        <p className="eyebrow">Questions</p>
        <h1>Every question on the site, in one list.</h1>
        <p className="lede">Answer out loud before you reveal anything, then rate yourself. Your ratings stay in this browser. Each question links back to the page that explains it.</p>
      </header>
      <section className="panel practice-bar">
        <Filter label="Track" value={track} onChange={setTrack} options={[{ value: "all", label: "All" }, ...(["text", "image", "training", "agents", "systems"] as const).map((t) => ({ value: t, label: TRACK_LABEL[t] }))]} />
        <Filter
          label="Interview"
          value={kind}
          onChange={setKind}
          options={[{ value: "all", label: "All" }, ...(["concepts", "systems", "theory"] as const).map((k) => ({ value: k, label: KIND_LABEL[k], title: KIND_HINT[k] }))]}
        />
        <Filter label="Status" value={status} onChange={setStatus} options={(["all", "new", "review", "known"] as const).map((s) => ({ value: s, label: STATUS_LABEL[s] }))} />
        <div className="practice-progress">
          <div className="meter" role="img" aria-label={`${known} of ${inScope.length} marked got it, ${review} to review`}>
            <span data-mark="known" style={{ flexGrow: known }} />
            <span data-mark="review" style={{ flexGrow: review }} />
            <span style={{ flexGrow: inScope.length - known - review }} />
          </div>
          <p>
            <b>{known}</b> of {inScope.length} got it · <b>{review}</b> to review · {inScope.length - known - review} not answered
          </p>
        </div>
      </section>
      {shown.length === 0 ? (
        <p className="practice-empty">No questions match these filters.</p>
      ) : (
        <ol className="q-list practice-list">
          {shown.map((item) => {
            const where = (
              <a className="q-where" href={item.href}>
                {TRACK_LABEL[item.track]} · {item.stageName} →
              </a>
            );
            return item.talk ? <QuestionCard key={item.id} question={item.talk} where={where} /> : <ComputeCard key={item.id} question={item.compute!} where={where} />;
          })}
        </ol>
      )}
    </>
  );
}
