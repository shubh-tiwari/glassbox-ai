import * as React from "react";
import { TOPICS } from "../catalog";
import { HomeFlow } from "./HomeFlow";

/** The front page: the flow is the navigation, and the pages of the chosen topic open below it. */
export function HomePage({ focus }: { focus: string | null }) {
  React.useEffect(() => {
    window.scrollTo(0, 0);
  }, []);
  const topic = TOPICS.find((t) => t.id === focus) ?? TOPICS[0]!;
  return (
    <div className="home">
      <h1 className="unseen">Glassbox: see how generative models and agents work</h1>
      <HomeFlow selected={topic.id} />
      <section className="home-pages" aria-labelledby="home-topic">
        <h2 id="home-topic" className="unseen">
          {topic.name}
        </h2>
        <ul key={topic.id} className="cards">
          {topic.items.map((item) => (
            <li key={item.href}>
              <a className="card" href={item.href}>
                <span className="card-name">{item.name}</span>
                <span className="card-blurb">{item.blurb}</span>
              </a>
            </li>
          ))}
          {topic.next.map((item) => (
            <li key={item.name}>
              <div className="card" data-planned="">
                <span className="card-soon">Upcoming</span>
                <span className="card-name">{item.name}</span>
                <span className="card-blurb">{item.blurb}</span>
              </div>
            </li>
          ))}
        </ul>
      </section>
    </div>
  );
}
