import type * as React from "react";
import { useExerciseFiles, type Exercise } from "../practice-files";
import { QuestionList, type ResolvedCompute } from "../study/Questions";
import type { Question } from "../study/types";
import { CodeFile } from "./CodeFile";
import { Markdown } from "./Markdown";
import { Tabs } from "./Tabs";
import "../study/study.css";

const TAB_IDS = ["visualize", "learn", "code", "practice"] as const;
const TAB_LABEL = { visualize: "Visualize", learn: "Learn", code: "Code", practice: "Practice" } as const;

interface Props {
  /** The page's address: "attention" for #/attention. */
  route: string;
  tab: string | null;
  name: string;
  title: string;
  lede: React.ReactNode;
  code: { title: string; body: React.ReactNode };
  exercise: Exercise;
  questions: readonly Question[];
  compute?: readonly ResolvedCompute[];
  /** The visualizer itself. `learning` is true on the Learn tab, where a lesson sits beside it. */
  children: (learning: boolean) => React.ReactNode;
}

/** The frame every visualizer page shares: a heading and four tabs — Visualize, Learn, Code, Practice. */
export function VisualizerPage({ route, tab: requested, name, title, lede, code, exercise, questions, compute = [], children }: Props) {
  const tab = TAB_IDS.find((id) => id === requested) ?? "visualize";
  const tabs = TAB_IDS.map((id) => ({ id, label: TAB_LABEL[id], href: id === "visualize" ? `#/${route}` : `#/${route}/${id}` }));
  const dir = `practice/${exercise.folder}`;
  const { files, failed } = useExerciseFiles(exercise, tab === "code" || tab === "practice");
  return (
    <div className="page">
      <header className="page-head">
        <h1>{title}</h1>
        <p className="lede">{lede}</p>
      </header>
      <Tabs tabs={tabs} active={tab} label={`${name}: ways to study it`} />

      {tab === "code" ? (
        <section className="tab-body" aria-label="Code">
          <div className="tab-intro">
            <h2>{code.title}</h2>
            <p>{code.body}</p>
          </div>
          {files ? <CodeFile path={`${dir}/solution.py`} text={files.solution} /> : null}
        </section>
      ) : null}

      {failed && !files && (tab === "code" || tab === "practice") ? <p className="note">The files could not be loaded. Check your connection and open this tab again.</p> : null}

      {tab === "practice" && files ? (
        <section className="tab-body" aria-label="Practice">
          <div className="practice-grid">
            <div className="panel">
              <Markdown text={files.readme} />
            </div>
            <div className="practice-files">
              <CodeFile path={`${dir}/starter.py`} text={files.starter} note="fill in the TODOs" />
              <details className="code-more">
                <summary>What the tests check: {exercise.testFile}</summary>
                <CodeFile path={`${dir}/${exercise.testFile}`} text={files.tests} />
              </details>
              <p className="note">
                {files.tests.includes("expected.json") ? (
                  <>
                    The numbers the tests expect are read from <code>expected.json</code>, and the site's own formulas are tested against that same file, so your Python should produce the numbers this page
                    shows.{" "}
                  </>
                ) : null}
                First-time setup is in <code>practice/README.md</code>.
              </p>
            </div>
          </div>
          {questions.length + compute.length > 0 ? (
            <div className="panel stage-interview">
              <h2>Questions on this topic</h2>
              <QuestionList questions={questions} compute={compute} />
            </div>
          ) : null}
        </section>
      ) : null}

      {tab === "visualize" || tab === "learn" ? children(tab === "learn") : null}
    </div>
  );
}
