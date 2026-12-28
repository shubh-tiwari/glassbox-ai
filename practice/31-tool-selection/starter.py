"""Find the right few tools, turn scores into a choice, and count what a run costs.

Fill in every TODO, then run pytest.
"""

import math  # noqa: F401 (you will need it)

CACHED_PRICE = 0.1  # a token read from the prompt cache costs a tenth of a new one


def shortlist(scores, k):
    """Names of the best `k` tools, best first.

    `scores` maps a tool name to its score. Tools with score 0 are left out. Ties keep the order of `scores`.
    """
    # TODO 1. sorted() keeps the order of equal items.
    raise NotImplementedError("shortlist")


def found_at_k(cases, k):
    """Of the requests that need a tool: the share whose right tool is in the shortlist.

    `cases` is a list of (scores, right). `right` is a tool name, or None if no tool fits.
    """
    # TODO 2. Leave out the requests that need no tool. They would make the result look better or worse.
    raise NotImplementedError("found_at_k")


def chances(scores, temperature, no_tool):
    """Chance of each loaded tool, and of using none (the key None).

    `scores` maps the loaded tools to their scores. `no_tool` is the fixed score of "no tool".
    """
    # TODO 3. Subtract the best score before math.exp, or a small temperature overflows.
    raise NotImplementedError("chances")


def chance_of_run(right):
    """The chance that every step is right. `right` lists the chance of each step."""
    # TODO 4. One line.
    raise NotImplementedError("chance_of_run")


def merge(tools, members, name):
    """Replace the tools named in `members` with one tool.

    `tools` is a list of (name, description). The new tool stands where the first member stood.
    Its description is the descriptions of the members, in order, joined by a space.
    """
    # TODO 5. Do not change the list you were given.
    raise NotImplementedError("merge")


def cost_in_front(steps, sizes, base, per_step):
    """Cost of a run in full-price tokens, with the definitions in front of the conversation.

    `steps` lists the tool names loaded in each step. `sizes` maps a name to its tokens.
    The prompt of step i (from 0) is: definitions, then `base` tokens, then i * `per_step` tokens.
    What it shares with the prompt before, from the start on, costs CACHED_PRICE per token.
    """
    # TODO 6. The same tools as before: the whole earlier prompt is cached.
    # TODO 7. Other tools: only the definitions before the first difference are.
    raise NotImplementedError("cost_in_front")


def cost_at_end(steps, sizes, base, per_step):
    """Cost of a run in full-price tokens, with new definitions added after the conversation.

    Same arguments as above. A definition is added once and stays. All of the prompt before is cached.
    """
    # TODO 8. Keep a set of the tools that are already in the prompt.
    raise NotImplementedError("cost_at_end")
