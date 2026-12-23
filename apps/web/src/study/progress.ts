import * as React from "react";

/** How the reader rated their own answer. Kept in this browser only. */
export type Mark = "known" | "review";

const KEY = "glassbox-progress-v1";
type Marks = Readonly<Record<string, Mark>>;

function load(): Marks {
  try {
    const parsed: unknown = JSON.parse(window.localStorage.getItem(KEY) ?? "{}");
    return parsed && typeof parsed === "object" ? (parsed as Marks) : {};
  } catch {
    return {};
  }
}

let marks: Marks = load();
const listeners = new Set<() => void>();

function setMark(id: string, mark: Mark | null) {
  const next: Record<string, Mark> = { ...marks };
  if (mark) next[id] = mark;
  else delete next[id];
  marks = next;
  try {
    window.localStorage.setItem(KEY, JSON.stringify(marks));
  } catch {
    // Storage can be unavailable (private mode); marks then last for this visit only.
  }
  listeners.forEach((listener) => listener());
}

const subscribe = (listener: () => void) => {
  listeners.add(listener);
  return () => void listeners.delete(listener);
};

export function useProgress(): readonly [Marks, typeof setMark] {
  return [React.useSyncExternalStore(subscribe, () => marks), setMark] as const;
}
