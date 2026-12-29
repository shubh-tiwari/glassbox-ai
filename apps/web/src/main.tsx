import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./app/App";
import { loadPage, pageId } from "./app/pages";
import "./app/page-styles";
import "./app/styles.css";

// After a new version goes live, the files an open tab still points to are gone. Reload once to get the new ones.
window.addEventListener("vite:preloadError", () => {
  const last = Number(sessionStorage.getItem("reloaded") ?? 0);
  if (!navigator.onLine || Date.now() - last < 30_000) return;
  sessionStorage.setItem("reloaded", String(Date.now()));
  window.location.reload();
});

// Pointing at a link, or touching it, starts fetching its page, so it is often there by the time of the click.
const fetchAhead = (event: Event) => {
  const href = event.target instanceof Element ? event.target.closest("a")?.getAttribute("href") : null;
  const id = href?.startsWith("#/") ? pageId(href.slice(2).split("/")[0]!) : null;
  if (id) loadPage(id).catch(() => {});
};
for (const type of ["pointerover", "pointerdown", "focusin"]) document.addEventListener(type, fetchAhead, { passive: true });

const root = document.getElementById("root");
if (!root) throw new Error("#root missing from index.html");
createRoot(root).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
