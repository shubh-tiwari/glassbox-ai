"""Speculative decoding: a small model guesses, a large model checks, and the odds stay the same.

Fill in every TODO, then run pytest. Tokens are numbers from 0. Odds are lists with one number per token.
"""


def draw(odds, u):
    """The first index whose running total passes u, a random number from 0 to 1. Given, no need to change it."""
    total, last = 0.0, 0
    for i, chance in enumerate(odds):
        if chance <= 0:
            continue
        total += chance
        last = i
        if u < total:
            return i
    return last


def keep_chance(large, draft, token):
    """The chance of keeping a guess: large odds ÷ draft odds of that token, at most 1."""
    # TODO 1.
    raise NotImplementedError("keep_chance")


def leftover(large, draft):
    """The odds to draw from after a rejection. If nothing is left over, return the large odds."""
    # TODO 2. large − draft for every token, never below 0.
    # TODO 3. Divide by the sum, so that the odds add up to 1.
    raise NotImplementedError("leftover")


def speculate(large_model, draft_model, context, k, rng):
    """One round. Returns the new tokens, between 1 and k + 1 of them.

    A model is a function: it takes a list of tokens and returns the odds of the next one.
    `context` is the list of tokens so far. Do not change it. rng is a random.Random.
    """
    # TODO 4. Guess k tokens with draft_model and draw(odds, rng.random()). Each guess sees the ones before it.
    #         Remember the draft odds of every step: the check needs them.
    # TODO 5. Check from left to right. Keep a guess if rng.random() < keep_chance(...).
    # TODO 6. At the first rejection, draw a token from leftover(...), add it, and return.
    # TODO 7. If every guess passed, add one bonus token drawn from the large model.
    raise NotImplementedError("speculate")


def tokens_per_round(a, k):
    """Average tokens from one round when every guess survives with chance a (0 to 1, both possible)."""
    # TODO 8. 1 + a + a² + … + aᵏ
    raise NotImplementedError("tokens_per_round")


def speedup(a, k, draft_cost):
    """Times faster than one token per large pass. draft_cost is one draft pass, as a share of a large one."""
    # TODO 9. Tokens per round ÷ time per round, with a large pass taking 1.
    raise NotImplementedError("speedup")


def best_k(a, draft_cost, most=20):
    """The number of guesses from 0 to `most` with the best speed-up. Ties go to fewer guesses."""
    # TODO 10.
    raise NotImplementedError("best_k")
