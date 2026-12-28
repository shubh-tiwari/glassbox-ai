import type { AgentStage } from "./agents";

export const AGENT_TEAMS_STAGE: Omit<AgentStage, "id"> & { readonly id: "agent-teams" } = {
  id: "agent-teams",
  name: "Multi-agent teams",
  questions: [
    {
      id: "tm-1",
      kind: "concepts",
      q: "When is a team of agents better than one agent, and when is it worse?",
      a: "It is better when the job falls into parts that do not need each other, such as searching many sources, and when all of it together would not fit well into one context. Then the parts run at once, and each worker keeps a clean context. It is worse when the parts depend on each other, as in most code changes: workers wait, and each makes small decisions that the others do not know about. A team also uses more tokens, so the result must be worth it. Start with one agent, and split only when you can say what the split buys.",
      follow: ["How would you find out whether it pays? (Run both on the same jobs and compare results, time and tokens.)"],
    },
    {
      id: "tm-2",
      kind: "systems",
      q: "You are the lead. What has to be in the brief for a worker?",
      a: "The goal and what it is for, the exact limits of its part, and what belongs to others, so that nothing is done twice. What is already known, with links to files instead of long copies. Which tools and sources to use, and how much effort is right. And the form of the answer: how long, which fields, and what to say when something was not found. The worker has seen nothing of the conversation so far. If a person new to the job could not start with this brief, a worker cannot either.",
      follow: ["What do you leave out? (Everything the worker does not need. It fills its context and distracts it.)"],
    },
    {
      id: "tm-3",
      kind: "systems",
      q: "Workers send short summaries, and details get lost. Full reports fill up the lead. What do you do?",
      a: "Send the summary and store the rest. The worker writes its full result to a file or a database and returns a short summary with a link. The lead reads the summary and opens the full text only where it needs to. Ask for fixed fields, such as findings, sources, open questions and doubts, because free summaries tend to leave out exactly the doubts. If one worker needs another's result, give it the link, so that nothing passes through a summary of a summary.",
      follow: ["How would you notice that a summary left out something important? (Check a sample against the full reports.)"],
    },
    {
      id: "tm-4",
      kind: "theory",
      q: "Why does a team of 20 agents not finish 20 times as fast?",
      a: "First, some of the work cannot be split: the plan, the final text, and any chain of parts that need each other. By Amdahl's law, if a share s must be done one after the other, the speed-up stays below 1/s. Second, all wait for the slowest worker. Third, coordination grows: the lead briefs and reads one after the other, and if everybody talks to everybody, there are n(n − 1)/2 pairs. So the time falls, reaches a minimum, and rises again.",
      follow: ["How can the lead become less of a bottleneck? (Workers share results through files, or there are leads for parts of the job.)"],
    },
    {
      id: "tm-5",
      kind: "systems",
      q: "Several agents work on the same code at the same time. How do you keep them from breaking each other's work?",
      a: "Agree on what they share before they start: interfaces, names, data formats. One agent should do that part first. Then give each agent its own files and its own copy of the code, such as a git worktree, so that nobody changes a file under another's hands. Merge often and in small pieces, and run all tests after each merge, because two changes can be right alone and wrong together. If two parts keep causing conflicts, they are really one part and belong to one agent.",
      follow: ["Tests pass for each agent but fail after merging. What do you look at first? (What both assumed about the shared part.)"],
    },
  ],
  compute: [
    { id: "tm-c1", kind: "theory", q: "12 agents can all write to each other. How many pairs could be talking?", answer: 66, unit: "pairs", tolerance: 0.001, working: "12 × 11 ÷ 2 = 66. With a lead in the middle, there are only 11." },
    { id: "tm-c2", kind: "systems", q: "A job is 2,160 seconds of work that splits perfectly. For each worker, the lead needs 15 seconds, one after the other. The time is 15 × n + 2,160 ÷ n. For which number of workers n is it shortest?", answer: 12, unit: "workers", tolerance: 0.01, working: "The best n is √(2,160 ÷ 15) = √144 = 12. Then it takes 180 + 180 = 360 seconds." },
  ],
};
