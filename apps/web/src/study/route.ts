import * as React from "react";

export interface Route {
  readonly page: string;
  readonly stage: string | null;
}

/** "#/text/attention" → { page: "text", stage: "attention" }. The old "#kv-cache" link still works. */
function parse(hash: string): Route {
  const [page = "", stage] = hash.replace(/^#\/?/, "").split("/");
  return { page, stage: stage || null };
}

const subscribe = (listener: () => void) => {
  window.addEventListener("hashchange", listener);
  return () => window.removeEventListener("hashchange", listener);
};

export function useRoute(): Route {
  const hash = React.useSyncExternalStore(subscribe, () => window.location.hash);
  return React.useMemo(() => parse(hash), [hash]);
}

export const go = (page: string, stage?: string) => {
  window.location.hash = stage ? `#/${page}/${stage}` : `#/${page}`;
};
