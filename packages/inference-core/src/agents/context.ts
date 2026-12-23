/** Relative prices, in units of one uncached input token. */
export interface TokenPrices {
  readonly input: number;
  readonly cacheRead: number;
  readonly cacheWrite: number;
  readonly output: number;
}

export interface AgentRunInput {
  /** System prompt + tool definitions + the task: sent on every turn, never changes. */
  readonly fixedTokens: number;
  /** Tokens the model writes per turn (reasoning plus a tool call). */
  readonly outputPerTurn: number;
  /** Tokens the tool result adds to the context per turn. */
  readonly resultPerTurn: number;
  readonly turns: number;
  /** The model's context window. */
  readonly window: number;
  readonly caching: boolean;
  /** Compact when the context would exceed this share of the window; null = never. */
  readonly compactAt: number | null;
  /** Size of the summary that replaces the history on compaction. */
  readonly summaryTokens: number;
  readonly prices: TokenPrices;
}

export interface AgentTurn {
  readonly turn: number;
  /** Everything sent to the model this turn. */
  readonly input: number;
  readonly fixed: number;
  /** Earlier turns' outputs and tool results (or their summary). */
  readonly history: number;
  /** Part of the input added since the previous turn. */
  readonly added: number;
  readonly cacheRead: number;
  readonly cacheWrite: number;
  readonly output: number;
  readonly compacted: boolean;
  readonly cost: number;
  readonly cumulativeCost: number;
  readonly cumulativeInput: number;
}

export interface AgentRun {
  readonly turns: readonly AgentTurn[];
  /** The turn at which the context no longer fit, if any. Later turns are not run. */
  readonly failedAt: number | null;
}

/**
 * Token accounting for a tool-using agent loop.
 * Each turn the model is sent the whole context so far, writes an output, and the harness appends a tool result.
 * With prompt caching, the part of the context that was already sent last turn is read from cache.
 */
export function simulateAgent(run: AgentRunInput): AgentRun {
  const turns: AgentTurn[] = [];
  let history = 0;
  let cachedPrefix = 0; // tokens of the current context already written to cache
  let cumulativeCost = 0;
  let cumulativeInput = 0;
  for (let turn = 1; turn <= run.turns; turn++) {
    let compacted = false;
    if (run.compactAt !== null && run.fixedTokens + history > run.compactAt * run.window && history > run.summaryTokens) {
      history = run.summaryTokens;
      cachedPrefix = Math.min(cachedPrefix, run.fixedTokens); // only the untouched prefix is still cached
      compacted = true;
    }
    const input = run.fixedTokens + history;
    if (input + run.outputPerTurn > run.window) return { turns, failedAt: turn };
    const cacheRead = run.caching ? cachedPrefix : 0;
    const cacheWrite = run.caching ? input - cachedPrefix : 0;
    const cost = run.caching ? cacheRead * run.prices.cacheRead + cacheWrite * run.prices.cacheWrite + run.outputPerTurn * run.prices.output : input * run.prices.input + run.outputPerTurn * run.prices.output;
    cumulativeCost += cost;
    cumulativeInput += input;
    turns.push({ turn, input, fixed: run.fixedTokens, history, added: input - cachedPrefix, cacheRead, cacheWrite, output: run.outputPerTurn, compacted, cost, cumulativeCost, cumulativeInput });
    cachedPrefix = input;
    history += run.outputPerTurn + run.resultPerTurn;
  }
  return { turns, failedAt: null };
}
