import * as React from "react";

/** On a narrow screen the row of topics scrolls by itself. Bring the current topic into view, without moving the page. */
export function useCurrentInView<T extends HTMLElement>(current: unknown): React.RefObject<T | null> {
  const row = React.useRef<T>(null);
  React.useLayoutEffect(() => {
    const at = row.current?.querySelector("[aria-current]")?.getBoundingClientRect();
    if (!row.current || !at) return;
    const box = row.current.getBoundingClientRect();
    row.current.scrollLeft += at.left + at.width / 2 - (box.left + box.width / 2);
  }, [current]);
  return row;
}
