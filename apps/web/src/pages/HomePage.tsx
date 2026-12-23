import * as React from "react";
import { TOPICS } from "../catalog";

/** The front page: every topic, what is built in it, and what comes next. */
export function HomePage({ focus }: { focus: string | null }) {
  React.useEffect(() => {
    if (focus) document.getElementById(`topic-${focus}`)?.scrollIntoView({ block: "start" });
    else window.scrollTo(0, 0);
  }, [focus]);

  const built = TOPICS.reduce((sum, topic) => sum + topic.items.length, 0);
  return (
    <>
      <header className="page-head">
        <p className="eyebrow">Glassbox</p>
        <h1>See how generative models and agents work. Then build the pieces yourself.</h1>
        <p className="lede">
          Each page is something you operate, not a diagram to read: change a setting and watch the mechanism respond. A page can also carry a short lesson, the code behind it, and an exercise to run
          on your own machine. {built} pages are built so far; the rest are listed under each topic.
        </p>
      </header>
      {TOPICS.map((topic, i) => (
        <section key={topic.id} id={`topic-${topic.id}`} className="topic" aria-labelledby={`topic-${topic.id}-name`}>
          <header className="topic-head">
            <p className="eyebrow">Topic {i + 1}</p>
            <h2 id={`topic-${topic.id}-name`}>{topic.name}</h2>
            <p>{topic.about}</p>
          </header>
          <div className="topic-body">
            {topic.items.length ? (
              <ul className="cards">
                {topic.items.map((item) => (
                  <li key={item.href}>
                    <a className="card" href={item.href}>
                      <span className="card-kind">{item.kind}</span>
                      <span className="card-name">{item.name}</span>
                      <span className="card-blurb">{item.blurb}</span>
                      <span className="card-has">{item.has.join(" · ")}</span>
                    </a>
                  </li>
                ))}
              </ul>
            ) : (
              <p className="topic-empty">Nothing built here yet.</p>
            )}
            <p className="topic-next">
              <span>Next</span> {topic.next.join(" · ")}
            </p>
          </div>
        </section>
      ))}
    </>
  );
}
