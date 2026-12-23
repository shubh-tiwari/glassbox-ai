import * as React from "react";
import { TOPICS, TOPIC_OF_PAGE, type CatalogItem } from "../catalog";

const ALL: readonly (CatalogItem & { topic: string })[] = TOPICS.flatMap((topic) => topic.items.map((item) => ({ ...item, topic: topic.name })));
const TABS = ["learn", "code", "practice"];
/** The two maps have stages instead of tabs. */
const NO_TABS = ["#/text", "#/image"];
const hrefOf = (page: string) => `#/${page}`;

/** Someone who is reading lessons wants the next lesson, so links keep the open tab. */
const keepTab = (href: string, tab: string | null) => (tab !== null && TABS.includes(tab) && !NO_TABS.includes(href) ? `${href}/${tab}` : href);

/**
 * The home page's flow in one slim strip, shown above every other page.
 * Choosing a step lists its pages without leaving the page you are on.
 */
export function PathStrip({ page, tab }: { page: string; tab: string | null }) {
  const here = TOPIC_OF_PAGE[page] ?? null;
  const [open, setOpen] = React.useState(here);
  React.useEffect(() => setOpen(here), [here, page]);
  const topic = TOPICS.find((t) => t.id === open);
  return (
    <nav className="path" aria-label="Topics and their pages">
      <ol className="path-steps">
        {TOPICS.map((t, i) => (
          <li key={t.id}>
            <button type="button" aria-expanded={t.id === open} data-here={t.id === here ? "" : undefined} onClick={() => setOpen(t.id === open ? here : t.id)}>
              <span>{i + 1}</span>
              {t.name}
            </button>
          </li>
        ))}
      </ol>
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
