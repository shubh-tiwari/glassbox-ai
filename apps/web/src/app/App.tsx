import * as React from "react";
import { TOPICS, TOPIC_OF_PAGE } from "../catalog";
import { HomePage } from "../pages/HomePage";
import { ImageMapPage } from "../pages/ImageMapPage";
import { KvCachePage } from "../pages/KvCachePage";
import { PracticePage } from "../pages/PracticePage";
import { TextMapPage } from "../pages/TextMapPage";
import { useRoute } from "../study/route";

type Theme = "dark" | "light";

const PAGES = ["text", "image", "kv-cache", "questions"] as const;

export function App() {
  const [theme, setTheme] = React.useState<Theme>("dark");
  const route = useRoute();
  // "#kv-cache" and "#/practice" are older addresses that still work.
  const name = route.page === "practice" ? "questions" : route.page;
  const page = PAGES.find((p) => p === name) ?? "home";
  const topic = page === "home" ? (route.page === "topic" ? route.stage : null) : (TOPIC_OF_PAGE[page] ?? null);

  // A new page starts at its top; moving between tabs or stages of one page does not jump.
  React.useEffect(() => {
    if (page !== "home") window.scrollTo(0, 0);
  }, [page]);

  return (
    <div className="iso shell" data-theme={theme}>
      <header className="topbar">
        <a className="brand" href="#/">
          GLASSBOX
        </a>
        <nav aria-label="Topics">
          {TOPICS.map((t) => (
            <a key={t.id} href={`#/topic/${t.id}`} aria-current={t.id === topic ? "true" : undefined}>
              {t.name}
            </a>
          ))}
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
        {page === "text" ? <TextMapPage stage={route.stage} /> : null}
        {page === "image" ? <ImageMapPage stage={route.stage} /> : null}
        {page === "kv-cache" ? <KvCachePage tab={route.stage} /> : null}
        {page === "questions" ? <PracticePage /> : null}
      </main>
      <footer className="foot">
        Every number is calculated from formulas in <code>@glassbox/inference-core</code> that are covered by tests; none is measured on hardware. Model shapes come from published configurations; no weights are
        loaded.
      </footer>
    </div>
  );
}
