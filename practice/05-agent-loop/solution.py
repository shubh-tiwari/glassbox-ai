"""An agent loop, and what it costs to run. Reference answer."""

# Relative prices, in units of one uncached input token. Typical ratios; real prices vary by provider.
PRICES = {"input": 1.0, "cache_read": 0.1, "cache_write": 1.25, "output": 5.0}


def run_agent(model, tools, task, max_turns=10):
    """Run a tool-using agent until the model gives a final answer.

    `model(messages)` returns {"tool": name, "args": {...}} to call a tool, or {"answer": text} to finish.
    `tools` maps a tool name to a Python function.
    Returns (answer, messages). The answer is None if the model never finished within max_turns.
    """
    messages = [{"role": "user", "content": task}]
    for _ in range(max_turns):
        reply = model(messages)  # the model sees everything so far, every turn
        messages.append({"role": "assistant", **reply})
        if "answer" in reply:
            return reply["answer"], messages
        result = call_tool(tools, reply["tool"], reply.get("args", {}))
        messages.append({"role": "tool", "name": reply["tool"], "content": result})
    return None, messages


def call_tool(tools, name, args):
    """Run one tool and return its result as text. A failure becomes text too, so the model can react to it."""
    if name not in tools:
        return f"error: unknown tool {name!r}"
    try:
        return str(tools[name](**args))
    except Exception as error:
        return f"error: {error}"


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
    rows = []
    history = 0  # earlier outputs and tool results, or their summary
    cached = 0  # tokens of the current context that are already in the cache
    total = 0.0
    for turn in range(1, turns + 1):
        compacted = False
        if compact_at is not None and fixed + history > compact_at * window and history > summary_tokens:
            history = summary_tokens
            cached = min(cached, fixed)  # the summary is new text, so only the fixed prefix is still cached
            compacted = True
        context = fixed + history
        if context + output_per_turn > window:
            return rows, turn
        if caching:
            cache_read, cache_write = cached, context - cached
            cost = cache_read * prices["cache_read"] + cache_write * prices["cache_write"] + output_per_turn * prices["output"]
        else:
            cache_read, cache_write = 0, 0
            cost = context * prices["input"] + output_per_turn * prices["output"]
        total += cost
        rows.append({"turn": turn, "input": context, "history": history, "cache_read": cache_read, "cache_write": cache_write, "compacted": compacted, "cost": cost, "cumulative_cost": total})
        cached = context
        history += output_per_turn + result_per_turn
    return rows, None
