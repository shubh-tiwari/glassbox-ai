import * as React from "react";
import { TOPICS, TOPIC_OF_PAGE, type CatalogItem } from "../catalog";
import { HomeFlow } from "../pages/HomeFlow";
import { withTransition } from "../study/route";
import { useCurrentInView } from "./useCurrentInView";

const ALL: readonly (CatalogItem & { topic: string })[] = TOPICS.flatMap((topic) => topic.items.map((item) => ({ ...item, topic: topic.name })));
const TABS = ["learn", "code", "practice"];
const hrefOf = (page: string) => `#/${page}`;

/** Someone who is reading lessons wants the next lesson, so links keep the open tab. */
const keepTab = (href: string, tab: string | null) => (tab !== null && TABS.includes(tab) ? `${href}/${tab}` : href);

/**
 * The home page's flow in one slim strip, shown above every other page.
 * Choosing a step opens its first page. "Expand flow" swaps the strip for the illustrated flow, in place.
 */
export function PathStrip({ page, tab, expanded, onExpand }: { page: string; tab: string | null; expanded: boolean; onExpand: (expanded: boolean) => void }) {
  const topic = TOPICS.find((t) => t.id === TOPIC_OF_PAGE[page]);
  const row = useCurrentInView<HTMLOListElement>(`${topic?.id} ${expanded}`);
  return (
    <nav className="path" data-expanded={expanded ? "" : undefined} aria-label="Topics and their pages">
      <div className="path-top">
        <ol ref={row} className="path-steps" hidden={expanded}>
          {TOPICS.map((t, i) => (
            <li key={t.id}>
              <a href={keepTab(t.items[0]!.href, tab)} aria-current={t === topic ? "step" : undefined}>
                <span>{i + 1}</span>
                {t.name}
              </a>
            </li>
          ))}
        </ol>
        {topic ? (
          <button type="button" className="path-expand" aria-expanded={expanded} aria-label={expanded ? "Collapse flow" : "Expand flow"} onClick={() => withTransition(() => onExpand(!expanded))}>
            <span>{expanded ? "Collapse" : "Expand"} </span>flow {expanded ? "↑" : "↓"}
          </button>
        ) : null}
      </div>
      {expanded ? <HomeFlow selected={topic?.id ?? null} hrefOf={(t) => keepTab(t.items[0]!.href, tab)} /> : null}
      {topic ? (
        <ul key={topic.id} className="path-pages" aria-label={topic.name}>
          {topic.items.map((item) => (
            <li key={item.href}>
              <a href={keepTab(item.href, tab)} title={item.blurb} aria-current={item.href === hrefOf(page) ? "page" : undefined}>
                {item.name}
              </a>
            </li>
          ))}
        </ul>
      ) : null}
    </nav>
  );
}

/**
 * The same strip on the Questions page, where it is a filter: a list of questions has no order,
 * so there are no arrows, and choosing a step shows its questions without leaving the page.
 * `choice` is a topic ("inference"), a page ("kv-cache") or null for everything.
 */
export function QuestionStrip({ choice, count }: { choice: string | null; count: (choice: string | null) => number }) {
  const topic = TOPICS.find((t) => t.id === choice || t.id === TOPIC_OF_PAGE[choice ?? ""]);
  const row = useCurrentInView<HTMLUListElement>(topic?.id);
  const link = (id: string | null, name: string, current: boolean) => (
    <a href={id ? `#/questions/${id}` : "#/questions"} aria-current={current ? "true" : undefined}>
      {name} <small>{count(id)}</small>
    </a>
  );
  return (
    <nav className="path" aria-label="Choose questions by topic">
      <ul ref={row} className="path-steps" data-filter="">
        <li>{link(null, "All", !topic)}</li>
        {TOPICS.map((t) => (
          <li key={t.id}>{link(t.id, t.name, t === topic)}</li>
        ))}
      </ul>
      {topic ? (
        <ul key={topic.id} className="path-pages" aria-label={topic.name}>
          <li>{link(topic.id, "All", choice === topic.id)}</li>
          {topic.items.map((item) => {
            const id = item.href.slice(2);
            return <li key={id}>{link(id, item.name, choice === id)}</li>;
          })}
        </ul>
      ) : null}
    </nav>
  );
}

interface Neighbour {
  readonly name: string;
  readonly href: string;
  readonly topic: string;
}

/** The pages before and after this one, in the order of the flow. The last page leads to the questions. */
export function neighbours(page: string, tab: string | null): { previous: Neighbour | null; next: Neighbour | null } {
  const at = ALL.findIndex((item) => item.href === hrefOf(page));
  if (at < 0) return { previous: null, next: null };
  const link = (item: (typeof ALL)[number] | undefined) => (item ? { name: item.name, topic: item.topic, href: keepTab(item.href, tab) } : null);
  return { previous: link(ALL[at - 1]), next: link(ALL[at + 1]) ?? { name: "Questions", topic: "Test yourself", href: "#/questions" } };
}

/** Lets a lesson end with a link to the next one. */
export const NextPage = React.createContext<Neighbour | null>(null);

/** The last button of a lesson: on to the next page. */
export function LessonEnd() {
  const next = React.useContext(NextPage);
  return next ? (
    <a className="lesson-next" href={next.href}>
      Next: {next.name} →
    </a>
  ) : null;
}

export function Pager({ page, tab }: { page: string; tab: string | null }) {
  const { previous, next } = neighbours(page, tab);
  if (!next) return null;
  return (
    <nav className="pager" aria-label="Previous and next page">
      {previous ? (
        <a href={previous.href} rel="prev">
          <span>← {previous.topic}</span>
          {previous.name}
        </a>
      ) : (
        <span />
      )}
      <a href={next.href} rel="next">
        <span>{next.topic} →</span>
        {next.name}
      </a>
    </nav>
  );
}
