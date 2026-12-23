"""An agent loop, and what it costs to run. Fill in every TODO, then run pytest."""

# Relative prices, in units of one uncached input token. Typical ratios; real prices vary by provider.
PRICES = {"input": 1.0, "cache_read": 0.1, "cache_write": 1.25, "output": 5.0}


def run_agent(model, tools, task, max_turns=10):
    """Run a tool-using agent until the model gives a final answer.

    `model(messages)` returns {"tool": name, "args": {...}} to call a tool, or {"answer": text} to finish.
    `tools` maps a tool name to a Python function.
    Returns (answer, messages). The answer is None if the model never finished within max_turns.
    """
    # TODO 1. Start the message list with the task as a user message.
    # TODO 2. Up to max_turns times: call model(messages) and append its reply as an assistant message.
    # TODO 3. If the reply has an "answer", return it with the messages.
    # TODO 4. Otherwise run the tool with call_tool and append the result as a tool message.
    # TODO 5. If the turns run out, return None with the messages.
    raise NotImplementedError("run_agent")


def call_tool(tools, name, args):
    """Run one tool and return its result as text. A failure becomes text too, so the model can react to it."""
    # TODO 6. Unknown tool name: return a string starting with "error:".
    # TODO 7. Call the tool with its arguments and return the result as a string.
    #         If the tool raises, return "error: ..." instead of crashing the loop.
    raise NotImplementedError("call_tool")


def simulate(fixed, output_per_turn, result_per_turn, turns, window, caching=False, compact_at=None, summary_tokens=0, prices=PRICES):
    """Token accounting for an agent loop. Returns (rows, failed_at).

    fixed            tokens sent on every turn: system prompt, tool definitions, the task
    output_per_turn  tokens the model writes each turn
    result_per_turn  tokens each tool result adds to the context
    window           the model's context window
    caching          if True, the part of the context already sent last turn is read from cache
    compact_at       replace the history with a summary when the context passes this share of the window
    Each row has: turn, input, history, cache_read, cache_write, compacted, cost, cumulative_cost.
    failed_at is the turn whose context no longer fit, or None.
    """
    # TODO 8. Each turn the context is fixed + history. Stop (return rows, turn) if context + output does not fit the window.
    # TODO 9. Without caching, the turn costs context × input price + output × output price.
    # TODO 10. With caching, tokens sent last turn are read from cache; only the rest is written to it.
    # TODO 11. Before a turn, if compact_at is set and the context has passed that share of the window,
    #          replace the history with the summary. Only the fixed prefix is still cached after that.
    # TODO 12. After a turn, the history grows by the output and the tool result.
    raise NotImplementedError("simulate")
