import * as React from "react";
import { CodeFile } from "../components/CodeFile";
import type { Exercise, ExerciseFiles } from "../practice-files";

/** The notebook brings an editor along, so it is only fetched for the Practice tab. */
const Notebook = React.lazy(() => import("./Notebook"));

/** An exercise on the Practice tab: as a notebook, and as files for those who prefer their own editor. */
export function PracticeNotebook({ exercise, files }: { exercise: Exercise; files: ExerciseFiles }) {
  const dir = `practice/${exercise.folder}`;
  return (
    <>
      <React.Suspense fallback={<p className="note">Opening the notebook…</p>}>
        <Notebook key={exercise.folder} files={{ ...exercise, ...files }} />
      </React.Suspense>
      <details className="code-more">
        <summary>Rather use your own editor? The same exercise as files</summary>
        <div className="practice-files">
          <p className="note">
            They are in <code>{dir}</code>. First-time setup is in <code>practice/README.md</code>.
          </p>
          <CodeFile path={`${dir}/starter.py`} text={files.starter} note="fill in the TODOs" />
          <CodeFile path={`${dir}/${exercise.testFile}`} text={files.tests} />
        </div>
      </details>
    </>
  );
}
