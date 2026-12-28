"""Turn gradients into steps: momentum, AdamW, clipping and a learning-rate schedule, in NumPy.

Reference answer.
Weights and gradients are arrays of the same shape. Never change an array you were given: return new ones.
"""

import math

import numpy as np


def momentum_step(w, g, m, rate, beta=0.9):
    """One step with momentum. Returns (new weights, new m).

    m = beta * m + g, then the weights move by -rate * m. Before the first step, m is all zeros.
    """
    m = beta * m + g
    return w - rate * m, m


def adamw_step(w, g, m, v, t, rate, beta1=0.9, beta2=0.999, eps=1e-8, decay=0.0):
    """One AdamW step. Returns (new weights, new m, new v). t is the number of this step: 1, 2, 3, ...

    m is a running mean of the gradients, v of their squares. Both start at zero, so they are too small at first:
    divide by 1 - beta1**t and 1 - beta2**t before using them (but return them without that).
    Decay shrinks the old weights by rate * decay * w, and never enters m or v.
    """
    m = beta1 * m + (1 - beta1) * g
    v = beta2 * v + (1 - beta2) * g * g
    mean = m / (1 - beta1**t)
    square = v / (1 - beta2**t)
    return w - rate * mean / (np.sqrt(square) + eps) - rate * decay * w, m, v


def clip(grads, limit):
    """Shrink a list of gradients so that their combined length is at most `limit`. Returns (new list, old length).

    The length counts all numbers in all arrays together. All arrays shrink by the same factor, so the direction stays.
    If the length is not finite (a NaN or infinity), return None instead of the list: this step must be skipped.
    """
    length = math.sqrt(sum(float(np.sum(g * g)) for g in grads))
    if not math.isfinite(length):
        return None, length
    factor = min(1.0, limit / length) if length > 0 else 1.0
    return [g * factor for g in grads], length


def learning_rate(step, steps, warmup, peak, floor=0.0):
    """The rate for a step, counted from 1.

    It rises in a straight line and reaches `peak` at step `warmup`. Then it follows half a cosine wave down to
    `floor` at the last step.
    """
    if step <= warmup:
        return peak * step / warmup
    along = (step - warmup) / (steps - warmup)
    return floor + (peak - floor) * (1 + math.cos(math.pi * along)) / 2


def train(weights, gradients, steps, warmup, peak, limit=math.inf, decay=0.0):
    """Train a list of weight arrays with AdamW, clipping and the schedule. Returns the new list.

    gradients(weights) gives a list of gradients. When clip says to skip, keep the weights, m, v and AdamW's own
    step count t as they are. The schedule always moves on.
    """
    m = [np.zeros_like(w) for w in weights]
    v = [np.zeros_like(w) for w in weights]
    t = 0
    for step in range(1, steps + 1):
        grads, _ = clip(gradients(weights), limit)
        if grads is None:
            continue
        t += 1
        rate = learning_rate(step, steps, warmup, peak)
        done = [adamw_step(*parts, t, rate, decay=decay) for parts in zip(weights, grads, m, v)]
        weights, m, v = (list(column) for column in zip(*done))
    return weights
