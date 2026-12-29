import * as React from "react";
import { TOPICS, TOPIC_OF_PAGE } from "../catalog";
import { NextPage, Pager, PathStrip, neighbours } from "../components/Path";
import { HomePage } from "../pages/HomePage";
import { useRoute } from "../study/route";
import { loadPage, loadedPage, pageId, type PageId } from "./pages";

type Theme = "dark" | "light";

/** Fetches the page an address names before it is shown, so the old page stays until the new one is there. */
const prepare = (name: string): Promise<void> | null => {
  const id = pageId(name);
  return id && !loadedPage(id) ? loadPage(id) : null;
};

/** Stands in for a page that is not there yet: on a first visit, or when it could not be fetched. */
function Fetching({ id, onReady }: { id: PageId; onReady: () => void }) {
  const [failed, setFailed] = React.useState(false);
  React.useEffect(() => {
    loadPage(id).then(onReady, () => setFailed(true));
  }, [id, onReady]);
  return (
    <div className="fetching" role="status">
      {failed ? (
        <>
          <p>This page could not be loaded. Check your connection.</p>
          {/* Browsers may remember that a file failed, so start afresh. */}
          <button type="button" onClick={() => window.location.reload()}>
            Try again
          </button>
        </>
      ) : null}
    </div>
  );
}

export function App() {
  const [theme, setTheme] = React.useState<Theme>("dark");
  const route = useRoute(prepare);
  const [, redraw] = React.useReducer((n: number) => n + 1, 0);
  // Kept here so the flow stays the way it was left while moving between pages.
  const [expanded, setExpanded] = React.useState(false);
  // "#kv-cache" is an older address that still works.
  const id = pageId(route.page);
  const page = id ?? "home";
  const Page = id ? loadedPage(id) : undefined;
  // On the Questions page the address may name a topic or a page to filter by.
  const about = page === "questions" ? (route.stage ?? "") : page;
  const topic = TOPIC_OF_PAGE[about] ?? TOPICS.find((t) => t.id === about)?.id ?? null;

  const next = React.useMemo(() => neighbours(page, route.stage).next, [page, route.stage]);

  // A new page starts at its top; moving between tabs or stages of one page does not jump.
  React.useEffect(() => {
    if (page !== "home") window.scrollTo(0, 0);
  }, [page]);

  return (
    <div className="iso shell" data-theme={theme}>
      <header className="topbar">
        {/* Home opens at the step you are in. */}
        <a className="brand" href={topic ? `#/topic/${topic}` : "#/"}>
          GLASSBOX
        </a>
        <nav aria-label="Site">
          <a href={topic ? `#/topic/${topic}` : "#/"} aria-current={page === "home" ? "page" : undefined}>
            Topics
          </a>
          <a href="#/questions" aria-current={page === "questions" ? "page" : undefined}>
            Questions
          </a>
        </nav>
        <button type="button" className="theme" onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}>
          {theme === "dark" ? "Light" : "Dark"} theme
        </button>
      </header>
      <main>
        {page === "home" ? <HomePage focus={route.page === "topic" ? route.stage : null} /> : null}
        {page !== "home" && page !== "questions" ? <PathStrip page={page} tab={route.stage} expanded={expanded} onExpand={setExpanded} /> : null}
        <NextPage.Provider value={next}>
          {Page ? <Page key={page} route={route.stage} /> : null}
          {id && !Page ? <Fetching key={id} id={id} onReady={redraw} /> : null}
        </NextPage.Provider>
        <Pager page={page} tab={route.stage} />
      </main>
    </div>
  );
}
