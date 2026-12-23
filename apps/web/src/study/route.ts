import * as React from "react";
import { flushSync } from "react-dom";

export interface Route {
  readonly page: string;
  readonly stage: string | null;
}

/** "#/text/attention" → { page: "text", stage: "attention" }. The old "#kv-cache" link still works. */
function parse(hash: string): Route {
  const [page = "", stage] = hash.replace(/^#\/?/, "").split("/");
  return { page, stage: stage || null };
}

/** The home page also answers to "#/topic/agents"; choosing a step there is not a change of page. */
const pageOf = (hash: string) => parse(hash).page.replace(/^topic$/, "");

/** Where the browser supports it, the large flow and the slim strip turn into each other. */
export const withTransition = (update: () => void) => {
  if ("startViewTransition" in document && !window.matchMedia("(prefers-reduced-motion: reduce)").matches) document.startViewTransition(() => flushSync(update));
  else update();
};

const subscribe = (listener: () => void) => {
  let shown = pageOf(window.location.hash);
  const onChange = () => {
    const page = pageOf(window.location.hash);
    const moved = page !== shown;
    shown = page;
    if (moved) withTransition(listener);
    else listener();
  };
  window.addEventListener("hashchange", onChange);
  return () => window.removeEventListener("hashchange", onChange);
};

export function useRoute(): Route {
  const hash = React.useSyncExternalStore(subscribe, () => window.location.hash);
  return React.useMemo(() => parse(hash), [hash]);
}

export const go = (page: string, stage?: string) => {
  window.location.hash = stage ? `#/${page}/${stage}` : `#/${page}`;
};
