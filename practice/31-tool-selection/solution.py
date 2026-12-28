"""Find the right few tools, turn scores into a choice, and count what a run costs."""

import math

CACHED_PRICE = 0.1  # a token read from the prompt cache costs a tenth of a new one


def shortlist(scores, k):
    """Names of the best `k` tools, best first.

    `scores` maps a tool name to its score. Tools with score 0 are left out. Ties keep the order of `scores`.
    """
    found = [name for name, score in scores.items() if score > 0]
    return sorted(found, key=lambda name: -scores[name])[:k]


def found_at_k(cases, k):
    """Of the requests that need a tool: the share whose right tool is in the shortlist.

    `cases` is a list of (scores, right). `right` is a tool name, or None if no tool fits.
    """
    needing = [(scores, right) for scores, right in cases if right is not None]
    return sum(right in shortlist(scores, k) for scores, right in needing) / len(needing)


def chances(scores, temperature, no_tool):
    """Chance of each loaded tool, and of using none (the key None).

    `scores` maps the loaded tools to their scores. `no_tool` is the fixed score of "no tool".
    """
    options = {**scores, None: no_tool}
    best = max(options.values())
    weights = {name: math.exp((score - best) / temperature) for name, score in options.items()}
    total = sum(weights.values())
    return {name: weight / total for name, weight in weights.items()}


def chance_of_run(right):
    """The chance that every step is right. `right` lists the chance of each step."""
    return math.prod(right)


def merge(tools, members, name):
    """Replace the tools named in `members` with one tool.

    `tools` is a list of (name, description). The new tool stands where the first member stood.
    Its description is the descriptions of the members, in order, joined by a space.
    """
    joined = " ".join(description for tool, description in tools if tool in members)
    result = []
    for tool, description in tools:
        if tool not in members:
            result.append((tool, description))
        elif (name, joined) not in result:
            result.append((name, joined))
    return result


def cost_in_front(steps, sizes, base, per_step):
    """Cost of a run in full-price tokens, with the definitions in front of the conversation.

    `steps` lists the tool names loaded in each step. `sizes` maps a name to its tokens.
    The prompt of step i (from 0) is: definitions, then `base` tokens, then i * `per_step` tokens.
    What it shares with the prompt before, from the start on, costs CACHED_PRICE per token.
    """
    total, before, sent_before = 0, None, 0
    for i, names in enumerate(steps):
        sent = sum(sizes[name] for name in names) + base + i * per_step
        cached = 0
        if names == before:
            cached = sent_before
        elif before is not None:
            for name, old in zip(names, before):
                if name != old:
                    break
                cached += sizes[name]
        total += sent - cached + cached * CACHED_PRICE
        before, sent_before = names, sent
    return total


def cost_at_end(steps, sizes, base, per_step):
    """Cost of a run in full-price tokens, with new definitions added after the conversation.

    Same arguments as above. A definition is added once and stays. All of the prompt before is cached.
    """
    total, loaded, sent_before = 0, set(), 0
    for i, names in enumerate(steps):
        loaded.update(names)
        sent = sum(sizes[name] for name in loaded) + base + i * per_step
        total += sent - sent_before + sent_before * CACHED_PRICE
        sent_before = sent
    return total
