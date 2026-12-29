export interface PythonError {
  readonly type: string;
  readonly message: string;
  readonly text: string;
}

export interface CheckResult {
  readonly name: string;
  readonly case: string;
  readonly state: "passed" | "failed" | "waiting" | "skipped";
  readonly detail: string;
  /** The line of the reader's code where it went wrong, such as "cell 3, line 5". */
  readonly where?: string;
}

export type ToWorker =
  | { type: "start"; files: Record<string, string>; interrupt: Uint8Array | null }
  | { type: "run"; code: string; label: string }
  | { type: "check"; names: readonly string[] };

export type FromWorker =
  | { type: "loading"; what: string }
  | { type: "ready" }
  | { type: "started" }
  | { type: "text"; text: string }
  | { type: "figure"; svg: string }
  | { type: "ran"; ms: number; value: string | null; error: PythonError | null }
  | { type: "checked"; results: readonly CheckResult[]; stopped: boolean; problem: string }
  | { type: "broken"; message: string };
