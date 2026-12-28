"""Scaling laws: predict the loss, divide a budget, fit the law to small runs, and pay for the model's whole life.

Reference answer.
A law is a dict with five numbers: loss = floor + a / n**alpha + b / d**beta, for n parameters reading d tokens.
"""

import numpy as np

# The published re-fit of the Chinchilla runs (Besiroglu et al. 2024). Given.
CHINCHILLA = {"floor": 1.8172, "a": 482.01, "alpha": 0.3478, "b": 2085.43, "beta": 0.3658}

# Training reads a token with about 6 operations per parameter, writing one takes 2. Given.
TRAIN_FLOP, WRITE_FLOP = 6, 2

# Assumed prices: $2 per GPU hour, 4e14 useful operations a second in training, 1e14 when writing. Given.
GPU_HOUR, TRAIN_SPEED, WRITE_SPEED = 2.0, 4e14, 1e14

# How many passes over the same text are still worth something (Muennighoff et al. 2023). Given.
REPEAT_LIMIT = 15.4


def loss(law, n, d):
    """The loss of n parameters that read d tokens. Works on numbers and on NumPy arrays."""
    return law["floor"] + law["a"] / np.power(n, law["alpha"]) + law["b"] / np.power(d, law["beta"])


def best_split(law, budget):
    """The size n and tokens d with the lowest loss for this many operations, if there is always new text.

    budget = TRAIN_FLOP * n * d. At the best split, one more parameter and one more token help equally:
    alpha * a / n**alpha == beta * b / d**beta.
    """
    alpha, beta = law["alpha"], law["beta"]
    n = ((alpha * law["a"]) / (beta * law["b"]) * (budget / TRAIN_FLOP) ** beta) ** (1 / (alpha + beta))
    return n, budget / (TRAIN_FLOP * n)


def _solve(x, y, losses):
    """Least squares for losses = floor + a * x + b * y, with a and b at least zero. Returns (floor, a, b, error)."""
    columns = [np.ones_like(x), x, y]
    best = None
    for keep in ([0, 1, 2], [0, 1], [0, 2]):
        A = np.stack([columns[k] for k in keep], axis=1)
        found, *_ = np.linalg.lstsq(A, losses, rcond=None)
        full = np.zeros(3)
        full[keep] = found
        if full[1] < 0 or full[2] < 0:
            continue
        error = float(np.sum((losses - A @ found) ** 2))
        if best is None or error < best[3]:
            best = (full[0], full[1], full[2], error)
    return best


def fit(sizes, tokens, losses):
    """Fit all five numbers of a law to runs. Returns a law.

    For fixed exponents the other three numbers follow from least squares. So search the exponents: start with a
    coarse grid and keep narrowing it around the best pair. Scale n and d down first, or the numbers get tiny.
    """
    sizes, tokens, losses = (np.asarray(v, dtype=float) for v in (sizes, tokens, losses))
    n0, d0 = sizes.min(), tokens.min()
    best = (np.inf, 0.4, 0.4, 0.0, 0.0, 0.0)
    half = 0.35
    for _ in range(14):
        _, mid_alpha, mid_beta, *_ = best
        for alpha in np.maximum(0.02, mid_alpha + np.linspace(-half, half, 13)):
            for beta in np.maximum(0.02, mid_beta + np.linspace(-half, half, 13)):
                floor, a, b, error = _solve((sizes / n0) ** -alpha, (tokens / d0) ** -beta, losses)
                if error < best[0]:
                    best = (error, alpha, beta, floor, a, b)
        half /= 2
    _, alpha, beta, floor, a, b = best
    return {"floor": floor, "a": a * n0**alpha, "alpha": alpha, "b": b * d0**beta, "beta": beta}


def worth(read, text):
    """What reading `read` tokens is worth in new tokens, when only `text` tokens of different text exist.

    The first pass is worth all of it. After that, each pass is worth a little less:
    text * (1 + REPEAT_LIMIT * (1 - exp(-(passes - 1) / REPEAT_LIMIT))), with passes = read / text.
    """
    if read <= text:
        return read
    return text * (1 + REPEAT_LIMIT * (1 - np.exp(-(read / text - 1) / REPEAT_LIMIT)))


def tokens_to_reach(law, target, n, text=np.inf):
    """How many tokens must a model of n parameters read to reach the target loss? np.inf if it never does."""
    left = target - law["floor"] - law["a"] / n ** law["alpha"]
    if left <= 0:
        return np.inf
    needed = (law["b"] / left) ** (1 / law["beta"])  # in new tokens
    if needed <= text:
        return needed
    rest = 1 - (needed / text - 1) / REPEAT_LIMIT
    return np.inf if rest <= 0 else text * (1 - REPEAT_LIMIT * np.log(rest))


def life_dollars(n, d, written):
    """Training on d tokens plus writing `written` tokens, in dollars."""
    training = TRAIN_FLOP * n * d / TRAIN_SPEED / 3600 * GPU_HOUR
    writing = WRITE_FLOP * n * written / WRITE_SPEED / 3600 * GPU_HOUR
    return training + writing


def cheapest_size(law, target, sizes, written, text=np.inf):
    """Of these sizes, the one that reaches the target loss for the least money over its whole life."""
    costs = [life_dollars(n, tokens_to_reach(law, target, n, text), written) for n in sizes]
    return sizes[int(np.argmin(costs))]
