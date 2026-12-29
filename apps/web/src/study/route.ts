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

/** Gets a page ready to show. Null if it already is. */
type Prepare = (page: string) => Promise<void> | null;

/** The address that is on screen. It follows the real one as soon as that page is ready. */
let shown = window.location.hash;

const subscribeTo = (prepare: Prepare) => (listener: () => void) => {
  const show = () => {
    const moved = pageOf(window.location.hash) !== pageOf(shown);
    const update = () => {
      shown = window.location.hash;
      listener();
    };
    if (moved) withTransition(update);
    else update();
  };
  const onChange = () => {
    const wanted = window.location.hash;
    const wait = prepare(parse(wanted).page);
    if (!wait) {
      delete document.documentElement.dataset.fetching;
      return show();
    }
    // Someone may have gone elsewhere in the meantime. If it failed, the page itself says so.
    const done = () => {
      if (window.location.hash === wanted) show();
    };
    document.documentElement.dataset.fetching = "";
    wait.then(done, done).finally(() => {
      if (window.location.hash === wanted) delete document.documentElement.dataset.fetching;
    });
  };
  window.addEventListener("hashchange", onChange);
  // The address may have changed between the first drawing and now.
  if (window.location.hash !== shown) onChange();
  return () => window.removeEventListener("hashchange", onChange);
};

export function useRoute(prepare: Prepare): Route {
  const subscribe = React.useMemo(() => subscribeTo(prepare), [prepare]);
  const hash = React.useSyncExternalStore(subscribe, () => shown);
  return React.useMemo(() => parse(hash), [hash]);
}

export const go = (page: string, stage?: string) => {
  window.location.hash = stage ? `#/${page}/${stage}` : `#/${page}`;
};
