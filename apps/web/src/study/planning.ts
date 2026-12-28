import type { AgentStage } from "./agents";

export const PLANNING_STAGE: Omit<AgentStage, "id"> & { readonly id: "planning" } = {
  id: "planning",
  name: "Planning and reflection",
  questions: [
    {
      id: "pl-1",
      kind: "concepts",
      q: "When should an agent write a plan first, and when should it just act step by step?",
      a: "Plan when the order of steps matters, when steps are expensive or cannot be undone, or when somebody should approve the work before it starts. Act step by step when the task is short, or when nobody can know the next step before seeing the last result, as in searching for a bug. Most real agents mix both: a short plan, then steps, and a new plan when something unexpected happens. The plan also keeps a long task on track once early messages have left the context.",
      follow: ["Where would you keep the plan? (In a list outside the chat that is shown to the model at each step.)"],
    },
    {
      id: "pl-2",
      kind: "systems",
      q: "Your agent plans well, but fails as soon as a tool returns something unexpected. What do you change?",
      a: "Give every step an expected result, and compare it with what really came back. If they differ, stop and plan again with the new fact, instead of going on. Keep what is finished, so that it is not done twice. Set a limit on the number of new plans and hand over to a person after that. And tell the agent what may be left out and what may not, because dropping a step silently is worse than reporting that it failed.",
      follow: ["How do you test this? (Make tools fail on purpose, at every step.)"],
    },
    {
      id: "pl-3",
      kind: "concepts",
      q: "Does it help to ask a model to check its own answer?",
      a: "Sometimes. It finds slips that are easy to see, such as a missing part or a wrong format. But the same model with the same information often believes its own mistake, and it may also change a right answer because it was asked to doubt it. Checks with new information work much better: running the tests, a compiler, a calculation, looking the source up again. If only a model can judge, use a fresh context with clear criteria and without the reasoning that led to the answer.",
      follow: ["How would you measure whether the check is worth it? (Count wrong answers it repaired against right ones it broke.)"],
    },
    {
      id: "pl-4",
      kind: "systems",
      q: "An agent writes lessons from its failures into a memory for next time. What can go wrong?",
      a: "It may write down a wrong cause, and then repeat it forever. Lessons also go out of date: the closed road opens again. And the list grows until the useful line is lost among others. So store facts with their date and source, prefer what a check has confirmed, let entries expire, and remove those that are never used. Lessons can also carry an attack if they come from text the agent has read, so treat them as data.",
      follow: ["The road is open again. How would the agent ever find out? (Try old lessons again from time to time.)"],
    },
    {
      id: "pl-5",
      kind: "theory",
      q: "Why do agents that are right 95% of the time at each step still fail on long tasks?",
      a: "Because the steps multiply. With 20 steps and 95% each, only 36% of the runs have no mistake. It gets better only if mistakes are noticed and repaired. If a check catches 90% of them, each step fails with 0.5%, and 90% of the runs succeed. That is why a cheap and reliable check after each step often brings more than a better model, and why it helps to make steps that can be undone.",
      follow: ["What if a mistake is found only at the end? (Then everything that was built on it must be done again as well.)"],
    },
  ],
  compute: [
    { id: "pl-c1", kind: "theory", q: "An agent does 20 steps, and each is right with 95%. In what percentage of runs is every step right?", answer: 0.95 ** 20 * 100, unit: "%", tolerance: 0.02, working: `0.95²⁰ = ${(0.95 ** 20 * 100).toFixed(1)}%.` },
    { id: "pl-c2", kind: "systems", q: "A plan takes 1,200 tokens. The agent needs a first plan and, on average, a new one for 1 in 5 of its 15 steps. How many tokens does it save compared with a new plan before each of the 15 steps?", answer: 15 * 1200 - 4 * 1200, unit: "tokens", tolerance: 0.01, working: "1 + 15 ÷ 5 = 4 plans take 4,800 tokens. 15 plans take 18,000. The difference is 13,200." },
  ],
};
