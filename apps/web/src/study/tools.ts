import { toolRunTurns } from "@glassbox/inference-core";
import type { AgentStage } from "./agents";

const run = 0.95 ** 10;
const allTools = toolRunTurns(Array.from({ length: 10 }, () => [0]), [30_000], "front", 0, 0).reduce((sum, turn) => sum + turn.cost, 0);

export const TOOLS_STAGE: Omit<AgentStage, "id"> & { readonly id: "tool-selection" } = {
  id: "tool-selection",
  name: "Tool selection",
  questions: [
    {
      id: "tool-1",
      kind: "concepts",
      q: "Why does an agent get worse when you connect more tools, even if it never uses them?",
      a: "The definition of every tool is in the prompt, so the model reads all of them before each step. More tools means more that look alike, so it picks the wrong one more often. It also means more tokens, which cost money, add delay, and leave less room for the task itself. Connecting tools just in case is not free.",
      follow: ["How would you find out which tools you can remove? (Log which are used, and which are picked by mistake.)"],
    },
    {
      id: "tool-2",
      kind: "systems",
      q: "Design tool use for an agent that is connected to 2,000 tools.",
      a: "Keep a handful of tools that nearly every task needs in the prompt. Put the rest in an index, and give the agent one more tool that searches it. Load the best few definitions, added at the end of the prompt so the cache survives. Search by words and by meaning together, since names need exact words and requests rarely use them. Measure two things apart: is the right tool among those loaded, and does the model then pick it? They have different fixes.",
      follow: ["The search finds nothing. What should the agent do?", "Who may use which tool, and where is that checked? (In code, before the search shows it.)"],
    },
    {
      id: "tool-3",
      kind: "concepts",
      q: "What makes a good tool description?",
      a: "Write it for someone who has never seen your system. Say what the tool does, when to use it, and when another one fits better. Use the words a user would use. Give it a name that starts with the app or area, and inputs with clear names, such as user_id and not user. Then test it: collect real requests with the right tool for each, and check the choice again after every change of a word.",
    },
    {
      id: "tool-4",
      kind: "systems",
      q: "You load only the tools each step needs. Tokens per step fall, but the bill goes up. Why?",
      a: "Tool definitions stand at the front of the prompt. When the list changes, everything after it is new for the prompt cache, including the whole conversation. You swapped many cheap cached tokens for fewer full-price ones. Keep the front of the prompt fixed and add new definitions at the end. If your provider cannot do that, choose the tools once at the start of a run and leave them alone.",
      follow: ["Which other small change can break the cache? (A date or an id at the top of the prompt, or tools in a different order.)"],
    },
    {
      id: "tool-5",
      kind: "systems",
      q: "An agent picks the right tool 95% of the time. Is that good enough?",
      a: "It depends on how many steps in a row must be right, and what a mistake does. Ten steps at 95% are all right only 60% of the time. So make mistakes cheap: check inputs before running, return errors that say what to do instead, and let the agent look at the result and try again. Tools that cannot be undone, such as a payment, need a person or a rule in front of them.",
      follow: ["What should the agent do when no tool fits? (Say so. Test this on purpose, since models like to pick something.)"],
    },
  ],
  compute: [
    { id: "tool-c1", kind: "systems", q: "An agent picks the right tool 95% of the time, and a task takes 10 steps. How often is the whole run right, in percent?", answer: run * 100, unit: "%", tolerance: 0.02, working: `0.95¹⁰ = ${(run * 100).toFixed(1)}%.` },
    { id: "tool-c2", kind: "systems", q: "Your tools take 30,000 tokens and are sent in each of 10 steps. A cached token costs a tenth. How many full-price tokens do the definitions cost in one run?", answer: allTools, unit: "tokens", tolerance: 0.01, working: `The first step pays for all: 30,000. The other nine read the cache: 9 × 3,000 = 27,000. Together ${allTools.toLocaleString("en-US")}.` },
  ],
};
