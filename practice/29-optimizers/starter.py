"""Turn gradients into steps: momentum, AdamW, clipping and a learning-rate schedule, in NumPy.

Fill in every TODO, then run pytest.
Weights and gradients are arrays of the same shape. Never change an array you were given: return new ones.
"""

import math  # you will need it

import numpy as np  # noqa: F401 (you will need it)


def momentum_step(w, g, m, rate, beta=0.9):
    """One step with momentum. Returns (new weights, new m).

    m = beta * m + g, then the weights move by -rate * m. Before the first step, m is all zeros.
    """
    # TODO 1. With beta = 0 this must be plain SGD.
    raise NotImplementedError("momentum_step")


def adamw_step(w, g, m, v, t, rate, beta1=0.9, beta2=0.999, eps=1e-8, decay=0.0):
    """One AdamW step. Returns (new weights, new m, new v). t is the number of this step: 1, 2, 3, ...

    m is a running mean of the gradients, v of their squares. Both start at zero, so they are too small at first:
    divide by 1 - beta1**t and 1 - beta2**t before using them (but return them without that).
    Decay shrinks the old weights by rate * decay * w, and never enters m or v.
    """
    # TODO 2. m = beta1 * m + (1 - beta1) * g, and the same for v with g * g.
    # TODO 3. The step is rate * mean / (sqrt(square) + eps), using the corrected values.
    # TODO 4. Take off the decay as well.
    raise NotImplementedError("adamw_step")


def clip(grads, limit):
    """Shrink a list of gradients so that their combined length is at most `limit`. Returns (new list, old length).

    The length counts all numbers in all arrays together. All arrays shrink by the same factor, so the direction stays.
    If the length is not finite (a NaN or infinity), return None instead of the list: this step must be skipped.
    """
    # TODO 5. length = the square root of the sum of all squares.
    # TODO 6. Gradients that are short enough stay as they are.
    raise NotImplementedError("clip")


def learning_rate(step, steps, warmup, peak, floor=0.0):
    """The rate for a step, counted from 1.

    It rises in a straight line and reaches `peak` at step `warmup`. Then it follows half a cosine wave down to
    `floor` at the last step.
    """
    # TODO 7. Warm-up: peak * step / warmup. It must also work with warmup = 0.
    # TODO 8. After it: how far along are you, from 0 to 1? Then (1 + cos(pi * that)) / 2 goes from 1 to 0.
    raise NotImplementedError("learning_rate")


def train(weights, gradients, steps, warmup, peak, limit=math.inf, decay=0.0):
    """Train a list of weight arrays with AdamW, clipping and the schedule. Returns the new list.

    gradients(weights) gives a list of gradients. When clip says to skip, keep the weights, m, v and AdamW's own
    step count t as they are. The schedule always moves on.
    """
    # TODO 9. Keep one m and one v for every array.
    raise NotImplementedError("train")
