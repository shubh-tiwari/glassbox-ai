"""Speculative decoding: a small model guesses, a large model checks, and the odds stay the same.

Reference answer. Tokens are numbers from 0. Odds are lists with one number per token.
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
    return min(1.0, large[token] / draft[token])


def leftover(large, draft):
    """The odds to draw from after a rejection. If nothing is left over, return the large odds."""
    gap = [max(0.0, p - q) for p, q in zip(large, draft)]
    total = sum(gap)
    return [g / total for g in gap] if total > 0 else list(large)


def speculate(large_model, draft_model, context, k, rng):
    """One round. Returns the new tokens, between 1 and k + 1 of them.

    A model is a function: it takes a list of tokens and returns the odds of the next one.
    `context` is the list of tokens so far. Do not change it. rng is a random.Random.
    """
    guesses = []
    for _ in range(k):
        odds = draft_model(context + [token for token, _ in guesses])
        guesses.append((draw(odds, rng.random()), odds))
    new = []
    for token, odds in guesses:  # a real model computes all the large odds in one pass
        large = large_model(context + new)
        if rng.random() >= keep_chance(large, odds, token):
            return new + [draw(leftover(large, odds), rng.random())]
        new.append(token)
    return new + [draw(large_model(context + new), rng.random())]


def tokens_per_round(a, k):
    """Average tokens from one round when every guess survives with chance a (0 to 1, both possible)."""
    return sum(a**i for i in range(k + 1))


def speedup(a, k, draft_cost):
    """Times faster than one token per large pass. draft_cost is one draft pass, as a share of a large one."""
    return tokens_per_round(a, k) / (1 + k * draft_cost)


def best_k(a, draft_cost, most=20):
    """The number of guesses from 0 to `most` with the best speed-up. Ties go to fewer guesses."""
    return max(range(most + 1), key=lambda k: speedup(a, k, draft_cost))
