import { buildIndex, passAll, simulateAgent, tasksNeeded, wilson, type TokenPrices } from "@glassbox/inference-core";
import type { ResolvedCompute } from "./Questions";
import type { Question } from "./types";

/** Relative prices in units of one uncached input token: typical ratios, not any provider's price list. */
export const PRICES: TokenPrices = { input: 1, cacheRead: 0.1, cacheWrite: 1.25, output: 5 };

export type AgentStageId = "agent-loop" | "memory-retrieval" | "evals" | "agent-protocols";
export interface AgentStage {
  readonly id: AgentStageId;
  readonly name: string;
  readonly questions: readonly Question[];
  readonly compute: readonly ResolvedCompute[];
}

const n = (x: number) => x.toLocaleString("en-US");

const RUN = { fixedTokens: 4000, outputPerTurn: 400, resultPerTurn: 1600, turns: 20, window: 200_000, caching: false, compactAt: null, summaryTokens: 0, prices: PRICES };
const runInput = simulateAgent(RUN).turns.at(-1)!.cumulativeInput;
const idfDocs = Array.from({ length: 99 }, (_, i) => (i < 9 ? "postgres" : "other"));
const idfPostgres = buildIndex(idfDocs).idf.get("postgres")!;
const w = wilson(80, 100);

export const AGENT_STAGES: readonly AgentStage[] = [
  {
    id: "agent-loop",
    name: "Agent loop and context",
    questions: [
      {
        id: "a-loop-1",
        kind: "concepts",
        q: "What is an agent, in terms of code?",
        a: "A loop around a model. Send the messages so far; if the model asks for a tool, run it and append the result; repeat until it gives a final answer or a limit is hit. The model only produces text. The harness runs the tools, keeps the state, enforces permissions and decides when to stop.",
        follow: ["Where would you put a permission check?", "What should happen when a tool fails?"],
      },
      {
        id: "a-loop-2",
        kind: "systems",
        q: "Why does the total input of an agent run grow quadratically with the number of turns?",
        a: "The model keeps no state between calls, so every turn resends the whole context. If each turn adds d tokens, turn t sends about F + (t − 1)·d, and summing over N turns gives N·F + d·N(N − 1)/2. The quadratic term dominates long runs. Caching lowers the price of the resent part but does not change its size.",
        follow: ["What would you cut first in a 100-turn run?"],
      },
      {
        id: "a-loop-3",
        kind: "systems",
        q: "How does prompt caching work, and what breaks it?",
        a: "The provider stores the KV cache for a prefix of the prompt. A later request that starts with exactly the same tokens reuses it and pays a reduced rate. It is a prefix match, so any change near the start invalidates everything after it. Common causes are a timestamp in the system prompt, reordered tool definitions and edited history. Keep stable content first and append only.",
        follow: ["Why does compaction cost you part of the cache?"],
      },
      {
        id: "a-loop-4",
        kind: "concepts",
        q: "The context window is filling up. What are your options?",
        a: "Trim tool results before they enter the context. Drop old tool results that can be fetched again. Compact the history into a summary. Write notes to files or a memory store and read them back when needed. Hand a sub-task to a separate agent that returns only its conclusion. Each loses some detail, so keep decisions, open tasks and exact identifiers.",
        follow: ["How would you test that a compaction prompt keeps what matters?"],
      },
      {
        id: "a-loop-5",
        kind: "systems",
        q: "What stops an agent from running forever or doing damage?",
        a: "Limits on turns, tokens, cost and time; detection of repeated identical calls; tools with narrow permissions and sandboxing; human confirmation for actions that are hard to undo; and treating tool output as untrusted data, because it may contain instructions planted by someone else.",
        follow: ["How does prompt injection reach an agent that never talks to strangers?"],
      },
    ],
    compute: [
      {
        id: "a-loop-c1",
        kind: "systems",
        q: `An agent sends ${n(RUN.fixedTokens)} fixed tokens every turn. Each turn adds ${n(RUN.outputPerTurn)} output tokens and a ${n(RUN.resultPerTurn)}-token tool result to the context. How many input tokens does a ${RUN.turns}-turn run send in total?`,
        answer: runInput,
        unit: "tokens",
        tolerance: 0.02,
        working: `N·F + d·N(N − 1)/2 = 20 × 4,000 + 2,000 × 190 = ${n(runInput)} tokens.`,
      },
    ],
  },
  {
    id: "memory-retrieval",
    name: "Memory retrieval",
    questions: [
      {
        id: "a-mem-1",
        kind: "concepts",
        q: "Why retrieve memories instead of putting all of them in the prompt?",
        a: "Every token costs money and latency on every turn, the window is finite, and irrelevant text makes a model more likely to miss or misuse the relevant part. If the whole store is small and stable, including all of it can be the better choice, because it cannot miss anything and it caches well.",
        follow: ["At what size would you switch to retrieval?"],
      },
      {
        id: "a-mem-2",
        kind: "concepts",
        q: "Keyword search or embeddings?",
        a: "Keyword methods such as BM25 match exact terms, so they are strong on names, error codes and identifiers, and it is easy to see why something matched. Embeddings match meaning, so they handle paraphrases, but can miss exact strings. Many systems run both, merge the lists, then rerank the top results with a slower, more accurate model.",
        follow: ["How would you merge two ranked lists whose scores are not comparable?"],
      },
      {
        id: "a-mem-3",
        kind: "theory",
        q: "What do TF and IDF each contribute, and why use cosine similarity?",
        a: "Term frequency says how much a document is about a term. Inverse document frequency reduces the weight of terms found everywhere, since they do not tell documents apart. Cosine divides by vector length, so a long document does not win just by containing more words. BM25 refines this by letting term frequency saturate and by tuning the length correction.",
      },
      {
        id: "a-mem-4",
        kind: "systems",
        q: "How do you tell whether a bad answer is a retrieval problem or a model problem?",
        a: "Evaluate them separately. Label which documents should be found for a set of questions and measure recall at k. Then give the model the right documents by hand and measure answer quality. If recall is low, fix chunking, the query or the ranker. If answers are wrong even with the right documents, fix the prompt or the model.",
        follow: ["Why does recall usually matter more than precision at this stage?"],
      },
      {
        id: "a-mem-5",
        kind: "concepts",
        q: "What should an agent write to long-term memory, and how does memory go wrong?",
        a: "Durable facts that change future behaviour: preferences, corrections, decisions and their reasons. Not task status, or what the code already says. It goes wrong when entries become outdated, contradict each other, or store something an attacker put in a document. Date entries, update instead of duplicating, and verify before acting on them.",
      },
    ],
    compute: [
      {
        id: "a-mem-c1",
        kind: "theory",
        q: "A store has 99 documents and 9 of them contain “postgres”. With idf = ln((N + 1) ÷ (df + 1)) + 1, what is its idf?",
        answer: idfPostgres,
        unit: "",
        tolerance: 0.02,
        working: `ln(100 ÷ 10) + 1 = 2.303 + 1 = ${idfPostgres.toFixed(3)}.`,
      },
    ],
  },
  {
    id: "evals",
    name: "Evals",
    questions: [
      {
        id: "a-eval-1",
        kind: "concepts",
        q: "How would you build an eval for an agent?",
        a: "Start from real tasks and real failures, even 20 to 50 of them. Give each a clear success check, run every task in a clean environment, and grade the end state rather than the exact path. Prefer checks in code; use a model as judge only where you must, and compare it with human labels. Run several attempts per task, and read the transcripts.",
        follow: ["Why grade the outcome instead of the steps?"],
      },
      {
        id: "a-eval-2",
        kind: "theory",
        q: "Your new prompt scores 72% against 70% on 200 tasks. Do you ship it?",
        a: "Not on that evidence. With 200 tasks, each score is uncertain by about 6 points either way, so a 2-point gap is well inside the noise. Telling 70% from 72% needs around 8,000 tasks per version if the runs are unpaired. Compare the two on the same tasks and look at the ones that flipped, add tasks, or decide on cost and latency instead.",
        follow: ["Why does a paired comparison need fewer tasks?"],
      },
      {
        id: "a-eval-3",
        kind: "concepts",
        q: "What is the difference between pass@k and pass^k?",
        a: "pass@k is the chance that at least one of k attempts succeeds: 1 − (1 − p)^k. It fits cases where you can check answers and retry. pass^k is the chance that all k succeed: p^k. It fits an agent that customers rely on every time. As k grows, the first rises toward 1 and the second falls toward 0.",
      },
      {
        id: "a-eval-4",
        kind: "systems",
        q: "What are the risks of using a model as the judge?",
        a: "It can prefer longer answers, the answer listed first, or text in its own style, and its mistakes are consistent, so more samples do not average them out. Use a specific rubric, ask for one judgment at a time, shuffle the order, and measure agreement with human labels before trusting it.",
      },
      {
        id: "a-eval-5",
        kind: "theory",
        q: "Why use a Wilson interval instead of p ± 1.96·√(p(1 − p)/n)?",
        a: "The simple formula fails where evals often live: small n and rates near 0 or 1. At 20 out of 20 it gives an interval of zero width, claiming certainty. Wilson inverts the score test, so it stays inside 0 to 1 and gives about 84% to 100% for that case.",
      },
    ],
    compute: [
      {
        id: "a-eval-c1",
        kind: "concepts",
        q: "An agent completes a task 95% of the time, and attempts are independent. What is the chance, in percent, that it succeeds on 10 attempts in a row?",
        answer: passAll(0.95, 10) * 100,
        unit: "%",
        tolerance: 0.02,
        working: `0.95¹⁰ = ${(passAll(0.95, 10) * 100).toFixed(1)}%.`,
      },
      {
        id: "a-eval-c2",
        kind: "theory",
        q: "Two models have true pass rates of 60% and 70%. About how many tasks per model do you need to detect the gap? Use n = (1.96 + 0.84)² × (p₁(1 − p₁) + p₂(1 − p₂)) ÷ (p₁ − p₂)².",
        answer: tasksNeeded(0.6, 0.7),
        unit: "tasks",
        tolerance: 0.02,
        working: `7.84 × (0.24 + 0.21) ÷ 0.01 ≈ ${tasksNeeded(0.6, 0.7)}. For comparison, 80 passes out of 100 has a 95% interval of ${(w.low * 100).toFixed(0)}% to ${(w.high * 100).toFixed(0)}%.`,
      },
    ],
  },
  {
    id: "agent-protocols",
    name: "MCP and A2A",
    questions: [
      {
        id: "a-prot-1",
        kind: "concepts",
        q: "What is the difference between MCP and A2A?",
        a: "MCP connects an agent to tools and data: you call a named tool with exact arguments and get a result. A2A connects an agent to another agent: you send a message, it opens a task, and it decides how to do the work. They fit together. An agent you reach through A2A may well use MCP for its own tools, and you will not see that.",
        follow: ["Could you wrap an agent as an MCP tool? What would you lose?"],
      },
      {
        id: "a-prot-2",
        kind: "systems",
        q: "Why use MCP when models already support function calling?",
        a: "They solve different parts. Function calling is how a model tells your program which function it wants. MCP is how your program finds and calls functions that someone else runs. With MCP, a tool is written once and works in any app that speaks the protocol. For a few functions inside your own program, plain function calling is simpler.",
      },
      {
        id: "a-prot-3",
        kind: "systems",
        q: "An MCP tool call fails. When should the model see the error, and when should it not?",
        a: "If the tool ran and failed, the result has isError set to true. Give it to the model, since it can often fix its arguments and try again. If the request itself was invalid, for example an unknown tool or an unsupported version, you get a JSON-RPC error. That is mostly your program's problem: handle it in code, and log it.",
        follow: ["How do you stop a model that repeats the same failing call?"],
      },
      {
        id: "a-prot-4",
        kind: "systems",
        q: "What are the main security risks of connecting an agent to third-party MCP servers?",
        a: "Tool descriptions and results enter the model's context, so a bad server can inject instructions, or change a tool after you approved it. Together with private data and a way to send things out, that can leak data. Connect only trusted servers, pin and review their tools, give each its own narrow token, ask a person before risky actions, and limit what one session can combine.",
        follow: ["Why must a server reject a token that was issued for a different server?"],
      },
      {
        id: "a-prot-5",
        kind: "concepts",
        q: "Why does A2A have tasks with states, instead of just a request and a response?",
        a: "Work given to an agent can take minutes or days, and it may need more information or a permission on the way. A task gives that work an id and a state, so both sides can disconnect, check on it, answer a question or cancel. The final states are completed, failed, canceled and rejected, and a finished task never opens again.",
      },
      {
        id: "a-prot-6",
        kind: "systems",
        q: "MCP removed sessions in its 2026-07-28 version. What does that make easier, and what must you now do yourself?",
        a: "Any copy of a server can answer any request, so ordinary load balancing works and a restart loses nothing. Each request carries its version and the client's abilities. In return, the protocol remembers nothing for you. If a tool needs state, such as an open cart, return an id from one call and pass it to the next as an argument.",
      },
    ],
    compute: [
      { id: "a-prot-c1", kind: "systems", q: "A company has 8 AI apps and 15 tools, and every app should reach every tool. How many fewer pieces of integration code are needed with a shared protocol than without one?", answer: 8 * 15 - (8 + 15), unit: "pieces", tolerance: 0, working: "Without: 8 × 15 = 120. With: each app and each tool speaks the protocol once, 8 + 15 = 23. The difference is 97." },
      { id: "a-prot-c2", kind: "systems", q: "Five MCP servers offer 12 tools each, and one tool definition takes about 180 tokens. How many tokens do the definitions add to every request, if you send them all?", answer: 5 * 12 * 180, unit: "tokens", tolerance: 0.01, working: "5 × 12 × 180 = 10,800 tokens, before the person has said a word. That is why large setups load only the tools they need." },
    ],
  },
];

export const agentStage = (id: AgentStageId): AgentStage => AGENT_STAGES.find((stage) => stage.id === id)!;
