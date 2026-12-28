"""Forgetting: find the weights that matter, hold them, mix in old examples, and measure what got lost.

Reference answer.
The model is linear, so that you can see every step: prediction = x @ w, with x of shape (examples, weights).
The loss is the mean squared error. On the page, the same ideas protect a small network.
"""

import numpy as np


def importance(slopes):
    """How much each weight matters for the old task. Returns an array (weights,).

    slopes: (examples, weights), how much the answer to each old example changes with each weight.
    Importance is the mean of the squared slopes over the examples.
    """
    return (slopes**2).mean(axis=0)


def pull(w, start, matters, strength):
    """The penalty for leaving the old weights. Returns (cost, gradient for w).

    cost = strength * sum of matters * (w - start) ** 2
    """
    away = w - start
    return strength * (matters * away**2).sum(), 2 * strength * matters * away


def finetune(start, new, old=None, matters=None, strength=0.0, steps=2000, rate=0.05):
    """Learn a new task with plain gradient descent. Returns the new weights and leaves `start` as it is.

    new: a pair (x, y). old: None, or a pair (x, y) with a few old examples.
    loss = mean squared error on new + mean squared error on old (if given) + the pull (if matters is given)
    Each mean is taken on its own, so a few old examples weigh as much as many new ones.
    """
    w = np.array(start, dtype=float)
    for _ in range(steps):
        gradient = np.zeros_like(w)
        for x, y in (new, old) if old is not None else (new,):
            gradient += 2 / len(y) * x.T @ (x @ w - y)
        if matters is not None:
            gradient += pull(w, start, matters, strength)[1]
        w -= rate * gradient
    return w


def mix(start, trained, share):
    """Go only a part of the way: share 0 gives the old weights, 1 the trained ones."""
    return start + share * (trained - start)


def keep_sample(stream, size, random):
    """Keep `size` examples of a stream, so that each one had the same chance to stay. Returns a list.

    You do not know how long the stream is, and may not store more than `size` of its items.
    random: a np.random.Generator. random.integers(n) gives a whole number from 0 to n - 1.
    """
    kept = []
    for n, item in enumerate(stream, start=1):
        if len(kept) < size:
            kept.append(item)
            continue
        place = random.integers(n)
        if place < size:
            kept[place] = item
    return kept


def mean_forgetting(table):
    """How much was lost over a sequence of tasks. table[t][k] is the score on task k after learning task t.

    For every task but the last: its best score from the time it was learned until just before the last task, minus
    its score at the very end. Returns the mean. It is negative if old tasks got better.
    """
    table = np.asarray(table, dtype=float)
    last = len(table) - 1
    return float(np.mean([table[k:last, k].max() - table[last, k] for k in range(last)]))
