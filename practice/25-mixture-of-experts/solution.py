"""A mixture-of-experts layer in parts, in NumPy.

Reference answer. Shapes: x is [tokens, size], R is [size, experts].
"""

import math

import numpy as np


def softmax(scores):
    """Odds along the last axis."""
    e = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def route(x, R, active, bonus=None):
    """Choose `active` experts for every token. Returns (chosen, weights), both [tokens, active].

    chosen lists expert numbers, best first. Ties go to the lower number.
    `bonus` ([experts], see nudge) is added to the scores when choosing, but not when weighting.
    weights: softmax over the scores of the chosen experts only.
    """
    scores = x @ R
    ranked = scores if bonus is None else scores + bonus
    chosen = np.argsort(-ranked, axis=1, kind="stable")[:, :active]
    return chosen, softmax(np.take_along_axis(scores, chosen, axis=1))


def room_for(tokens, active, experts, factor):
    """Places at each expert: an even share of all requests times `factor`, rounded up."""
    return math.ceil(round(tokens * active / experts * factor, 9))


def admit(chosen, experts, room):
    """Which requests find a place? Returns a boolean array with the shape of `chosen`.

    Tokens arrive in order, and each asks its experts best first. A full expert turns it away.
    """
    load = [0] * experts
    kept = np.zeros(chosen.shape, dtype=bool)
    for token, row in enumerate(chosen):
        for k, expert in enumerate(row):
            if load[expert] < room:
                load[expert] += 1
                kept[token, k] = True
    return kept


def moe(x, R, experts, active, room, bonus=None):
    """The whole layer. `experts` is a list of functions, each from [n, size] to [n, size].

    Every token gets the weighted sum of its experts' answers. Where it was turned away, that expert adds nothing,
    and the other weights stay as they are. Call each expert at most once, and not at all without tokens.
    """
    chosen, weights = route(x, R, active, bonus)
    kept = admit(chosen, len(experts), room)
    out = np.zeros_like(x, dtype=float)
    for number, expert in enumerate(experts):
        tokens, k = np.nonzero((chosen == number) & kept)
        if len(tokens):
            out[tokens] += weights[tokens, k, None] * expert(x[tokens])
    return out


def extra_loss(scores, chosen):
    """A loss that is large when popular experts are also the ones the router likes. 1 when all is even.

    experts × Σ over experts of (share of requests it got) × (its mean odds over all tokens).
    The odds are a softmax over all experts.
    """
    experts = scores.shape[1]
    share = np.bincount(chosen.ravel(), minlength=experts) / chosen.size
    return float(experts * (share * softmax(scores).mean(axis=0)).sum())


def nudge(bonus, chosen, rate):
    """The bonus for the next step: + rate for experts with less than an even share of the requests, − rate for more.

    Return a new array.
    """
    load = np.bincount(chosen.ravel(), minlength=len(bonus))
    return bonus + rate * np.sign(chosen.size / len(bonus) - load)
