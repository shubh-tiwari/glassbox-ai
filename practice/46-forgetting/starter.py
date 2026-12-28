"""Forgetting: find the weights that matter, hold them, mix in old examples, and measure what got lost.

Fill in every TODO, then run pytest.
The model is linear, so that you can see every step: prediction = x @ w, with x of shape (examples, weights).
The loss is the mean squared error. On the page, the same ideas protect a small network.
"""

import numpy as np


def importance(slopes):
    """How much each weight matters for the old task. Returns an array (weights,).

    slopes: (examples, weights), how much the answer to each old example changes with each weight.
    Importance is the mean of the squared slopes over the examples.
    """
    # TODO 1. Slopes with opposite signs must not cancel out.
    raise NotImplementedError("importance")


def pull(w, start, matters, strength):
    """The penalty for leaving the old weights. Returns (cost, gradient for w).

    cost = strength * sum of matters * (w - start) ** 2
    """
    # TODO 2.
    raise NotImplementedError("pull")


def finetune(start, new, old=None, matters=None, strength=0.0, steps=2000, rate=0.05):
    """Learn a new task with plain gradient descent. Returns the new weights and leaves `start` as it is.

    new: a pair (x, y). old: None, or a pair (x, y) with a few old examples.
    loss = mean squared error on new + mean squared error on old (if given) + the pull (if matters is given)
    Each mean is taken on its own, so a few old examples weigh as much as many new ones.
    """
    # TODO 3. The gradient of a mean squared error is 2 / n * x.T @ (x @ w - y).
    raise NotImplementedError("finetune")


def mix(start, trained, share):
    """Go only a part of the way: share 0 gives the old weights, 1 the trained ones."""
    # TODO 4.
    raise NotImplementedError("mix")


def keep_sample(stream, size, random):
    """Keep `size` examples of a stream, so that each one had the same chance to stay. Returns a list.

    You do not know how long the stream is, and may not store more than `size` of its items.
    random: a np.random.Generator. random.integers(n) gives a whole number from 0 to n - 1.
    """
    # TODO 5. The first `size` items are kept. Item number n (counting from 1) then gets a random place from 0 to n - 1.
    #         If there is such a place among the kept ones, it replaces what is there.
    raise NotImplementedError("keep_sample")


def mean_forgetting(table):
    """How much was lost over a sequence of tasks. table[t][k] is the score on task k after learning task t.

    For every task but the last: its best score from the time it was learned until just before the last task, minus
    its score at the very end. Returns the mean. It is negative if old tasks got better.
    """
    # TODO 6. Task k was learned in row k. What came before that does not count.
    raise NotImplementedError("mean_forgetting")
