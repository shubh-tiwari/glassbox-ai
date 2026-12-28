"""A mixture-of-experts layer in parts, in NumPy.

Fill in every TODO, then run pytest. Shapes: x is [tokens, size], R is [size, experts].
"""

import math  # noqa: F401 (you will need it)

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
    # TODO 1. scores = x @ R. Rank them with the bonus, if there is one.
    # TODO 2. np.argsort(-ranked, axis=1, kind="stable") puts the best first.
    # TODO 3. np.take_along_axis picks the scores of the chosen experts.
    raise NotImplementedError("route")


def room_for(tokens, active, experts, factor):
    """Places at each expert: an even share of all requests times `factor`, rounded up."""
    # TODO 4. Use round(value, 9) before rounding up, so that 30.000000001 does not become 31.
    raise NotImplementedError("room_for")


def admit(chosen, experts, room):
    """Which requests find a place? Returns a boolean array with the shape of `chosen`.

    Tokens arrive in order, and each asks its experts best first. A full expert turns it away.
    """
    # TODO 5. Count the tokens at every expert as you go.
    raise NotImplementedError("admit")


def moe(x, R, experts, active, room, bonus=None):
    """The whole layer. `experts` is a list of functions, each from [n, size] to [n, size].

    Every token gets the weighted sum of its experts' answers. Where it was turned away, that expert adds nothing,
    and the other weights stay as they are. Call each expert at most once, and not at all without tokens.
    """
    # TODO 6. Route and admit.
    # TODO 7. For every expert, find its tokens: np.nonzero((chosen == number) & kept) gives (tokens, k).
    # TODO 8. Run the expert on those rows only, and add weight * answer to the output.
    raise NotImplementedError("moe")


def extra_loss(scores, chosen):
    """A loss that is large when popular experts are also the ones the router likes. 1 when all is even.

    experts × Σ over experts of (share of requests it got) × (its mean odds over all tokens).
    The odds are a softmax over all experts.
    """
    # TODO 9. np.bincount(..., minlength=experts) counts the requests.
    raise NotImplementedError("extra_loss")


def nudge(bonus, chosen, rate):
    """The bonus for the next step: + rate for experts with less than an even share of the requests, − rate for more.

    Return a new array.
    """
    # TODO 10. np.sign gives +1, 0 or -1.
    raise NotImplementedError("nudge")
