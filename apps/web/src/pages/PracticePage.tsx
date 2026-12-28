import * as React from "react";
import { TOPICS, TOPIC_OF_PAGE } from "../catalog";
import { QuestionStrip } from "../components/Path";
import { ComputeCard, QuestionCard, type ResolvedCompute } from "../study/Questions";
import { resolveCompute } from "../study/StageView";
import { AGENT_STAGES } from "../study/agents";
import { PARAMETER_STAGE } from "../study/architecture";
import { IMAGE_TRACK, defaultImageCtx } from "../study/image";
import { useProgress } from "../study/progress";
import { BATCHING_STAGE } from "../study/serving";
import { VISION_LANGUAGE_STAGE } from "../study/vision-language";
import { FORGETTING_STAGE } from "../study/forgetting";
import { SPLIT_SERVING_STAGE } from "../study/split-serving";
import { AGENT_TEAMS_STAGE } from "../study/agent-teams";
import { COMPUTER_USE_STAGE } from "../study/computer-use";
import { STATE_SPACE_STAGE } from "../study/state-space";
import { MANY_GPUS_STAGE } from "../study/many-gpus";
import { DISTILLATION_STAGE } from "../study/distillation";
import { PLANNING_STAGE } from "../study/planning";
import { LONG_CONTEXT_STAGE } from "../study/long-context";
import { SCALING_STAGE } from "../study/scaling";
import { GRPO_STAGE } from "../study/grpo";
import { STRUCTURED_STAGE } from "../study/structured";
import { TOKENIZER_STAGE } from "../study/tokenizer";
import { RLHF_STAGE } from "../study/rlhf";
import { PREFIX_STAGE } from "../study/prefix";
import { RATE_LIMIT_STAGE } from "../study/rate-limit";
import { OPTIMIZERS_STAGE } from "../study/optimizers";
import { QUANTIZATION_STAGE } from "../study/quantization";
import { TOOLS_STAGE } from "../study/tools";
import { DATABASE_STAGE } from "../study/database";
import { MOE_STAGE } from "../study/moe";
import { QLORA_STAGE } from "../study/qlora";
import { INJECTION_STAGE } from "../study/injection";
import { QUEUES_STAGE } from "../study/queues";
import { BACKPROP_STAGE } from "../study/backprop";
import { ROPE_STAGE } from "../study/rope";
import { SPECULATIVE_STAGE } from "../study/speculative";
import { CACHING_STAGE } from "../study/caching";
import { SYSTEM_STAGES } from "../study/systems";
import { TRAINING_STAGES } from "../study/training";
import { TEXT_TRACK, defaultTextCtx } from "../study/text";
import { KIND_HINT, KIND_LABEL, type QKind, type Question, type Track } from "../study/types";
import "../study/study.css";

interface Item {
  readonly id: string;
  readonly kind: QKind;
  /** The page this question belongs to, such as "kv-cache". */
  readonly page: string;
  /** Where the question is explained. */
  readonly href: string;
  readonly where: string;
  readonly talk?: Question;
  readonly compute?: ResolvedCompute;
}

const TOPIC_NAME = new Map(TOPICS.map((t) => [t.id, t.name]));
const PAGE_NAME = new Map(TOPICS.flatMap((t) => t.items.map((item) => [item.href.slice(2), item.name] as const)));
const PAGE_ORDER = [...PAGE_NAME.keys()];

/** Stages of the two maps that have a page of their own; every other stage belongs to its map. */
const PAGE_OF_STAGE: Readonly<Record<string, string>> = {
  "text/attention": "attention",
  "text/kv": "kv-cache",
  "text/sample": "sampling",
  "text/serve": "gpu-memory",
  "image/step": "diffusion-sampler",
  "image/cfg": "diffusion-sampler",
  "image/train": "diffusion-training",
  "image/schedule": "diffusion-training",
};

function item(page: string, href: string, name: string) {
  const at = { page, href, where: `${TOPIC_NAME.get(TOPIC_OF_PAGE[page]!)} · ${name}` };
  return {
    talk: (q: Question): Item => ({ id: q.id, kind: q.kind, talk: q, ...at }),
    compute: (q: ResolvedCompute): Item => ({ id: q.id, kind: q.kind, compute: q, ...at }),
  };
}

function itemsOf<C>(track: Track<C>, ctx: C): Item[] {
  return track.stages.flatMap((stage) => {
    const own = PAGE_OF_STAGE[`${track.id}/${stage.id}`];
    const make = own ? item(own, `#/${own}`, PAGE_NAME.get(own)!) : item(track.id, `#/${track.id}/${stage.id}`, stage.name);
    return [...stage.questions.map(make.talk), ...(stage.compute ?? []).map((q) => make.compute(resolveCompute(q, ctx)))];
  });
}

const PAGE_ITEMS = [PARAMETER_STAGE, VISION_LANGUAGE_STAGE, FORGETTING_STAGE, SPLIT_SERVING_STAGE, AGENT_TEAMS_STAGE, COMPUTER_USE_STAGE, STATE_SPACE_STAGE, MANY_GPUS_STAGE, DISTILLATION_STAGE, PLANNING_STAGE, LONG_CONTEXT_STAGE, SCALING_STAGE, GRPO_STAGE, STRUCTURED_STAGE, TOKENIZER_STAGE, RLHF_STAGE, PREFIX_STAGE, RATE_LIMIT_STAGE, OPTIMIZERS_STAGE, QUANTIZATION_STAGE, TOOLS_STAGE, DATABASE_STAGE, MOE_STAGE, QLORA_STAGE, INJECTION_STAGE, QUEUES_STAGE, ROPE_STAGE, BATCHING_STAGE, SPECULATIVE_STAGE, ...TRAINING_STAGES, BACKPROP_STAGE, ...AGENT_STAGES, ...SYSTEM_STAGES, CACHING_STAGE].flatMap((stage) => {
  const make = item(stage.id, `#/${stage.id}`, PAGE_NAME.get(stage.id)!);
  return [...stage.questions.map(make.talk), ...stage.compute.map(make.compute)];
});

/** In the order of the flow. Numeric questions use each track's default settings; the numbers are stated in the question. */
const ALL: readonly Item[] = [...itemsOf(TEXT_TRACK, defaultTextCtx()), ...itemsOf(IMAGE_TRACK, defaultImageCtx()), ...PAGE_ITEMS].sort((a, b) => PAGE_ORDER.indexOf(a.page) - PAGE_ORDER.indexOf(b.page));

/** `choice` is a topic, a page, or null for every question. */
const questionsAbout = (choice: string | null) => ALL.filter((q) => choice === null || q.page === choice || TOPIC_OF_PAGE[q.page] === choice);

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

export function PracticePage({ about }: { about: string | null }) {
  // An address nobody recognises shows everything.
  const choice = about !== null && questionsAbout(about).length > 0 ? about : null;
  const [marks] = useProgress();
  const [kind, setKind] = React.useState<QKind | "all">("all");
  const [status, setStatus] = React.useState<Status>("all");

  const inScope = questionsAbout(choice).filter((item) => kind === "all" || item.kind === kind);
  const shown = inScope.filter((item) => status === "all" || (status === "new" ? !marks[item.id] : marks[item.id] === status));
  const known = inScope.filter((item) => marks[item.id] === "known").length;
  const review = inScope.filter((item) => marks[item.id] === "review").length;

  return (
    <>
      <QuestionStrip choice={choice} count={(id) => questionsAbout(id).length} />
      <header className="page-head">
        <h1>Every question on the site, in one list.</h1>
        <p className="lede">Answer out loud before you reveal anything, then rate yourself. Your ratings stay in this browser. Each question links back to the page that explains it.</p>
      </header>
      <section className="panel practice-bar">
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
                {item.where} →
              </a>
            );
            return item.talk ? <QuestionCard key={item.id} question={item.talk} where={where} /> : <ComputeCard key={item.id} question={item.compute!} where={where} />;
          })}
        </ol>
      )}
    </>
  );
}
