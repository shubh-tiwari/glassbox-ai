"""State space models: read a text into a few numbers, one token at a time or all at once.

Reference answer.
xs has the shape (tokens, cells): what each token would write into each cell (B @ x in the formulas).
keep has the shape (tokens, cells): how much of its old value a cell keeps when it reads this token, from 0 to 1.
Every token changes the state like this, starting from zeros:  h = keep * h + (1 - keep) * x
"""

import numpy as np


def keep_table(speeds, choosy, important, step=0.01):
    """How much every cell keeps at every token. Returns an array (tokens, cells).

    speeds: one number per cell. A cell keeps e^(-1 / speed), so 37% is left after `speed` tokens.
    choosy: one boolean per cell. At a token that is not important, such a cell uses `step` instead of 1 in the formula.
    important: one boolean per token.
    """
    speeds, choosy, important = np.asarray(speeds, dtype=float), np.asarray(choosy), np.asarray(important)
    steps = np.where(choosy[None, :] & ~important[:, None], step, 1.0)
    return np.exp(-steps / speeds)


def read(xs, keep):
    """Read token by token. Returns the state after every token, an array (tokens, cells)."""
    h = np.zeros(xs.shape[1])
    states = np.empty(xs.shape)
    for t in range(len(xs)):
        h = keep[t] * h + (1 - keep[t]) * xs[t]
        states[t] = h
    return states


def influence(keep):
    """With which weight does each token stand in the final state? Returns an array (tokens, cells).

    The final state is (influence(keep) * xs).sum(axis=0). A token's weight is what was taken in, times all that was
    kept since.
    """
    after = np.ones_like(keep)
    after[:-1] = np.cumprod(keep[::-1], axis=0)[::-1][1:]
    return (1 - keep) * after


def join(first, second):
    """Two stretches of text as one. A stretch is a pair (keep, add): it turns every h into keep * h + add."""
    return first[0] * second[0], first[1] * second[0] + second[1]


def read_in_rounds(xs, keep):
    """The same states as read, in few rounds. Returns (states, number of rounds).

    Start with every token as a stretch of its own. In round r = 0, 1, 2, ... join every place i >= 2**r with the
    stretch that ends 2**r places before it, all at the same time. Stop when every stretch begins at the first token.
    No loop over tokens: work on whole arrays.
    """
    kept, added = keep.copy(), (1 - keep) * xs
    gap, rounds = 1, 0
    while gap < len(xs):
        new_kept, new_added = join((kept[:-gap], added[:-gap]), (kept[gap:], added[gap:]))
        kept = np.concatenate([kept[:gap], new_kept])
        added = np.concatenate([added[:gap], new_added])
        gap, rounds = gap * 2, rounds + 1
    return added, rounds


def convolve(xs, keep):
    """The same states as read, for cells that treat every token alike. keep has the shape (cells,).

    Then the state is a convolution of xs with the weights (1 - keep) * keep ** (0, 1, 2, ...). Use the Fourier
    transform: np.fft.rfft with n = 2 * tokens, so that the end does not wrap around to the start.
    """
    tokens = len(xs)
    weights = (1 - keep) * keep ** np.arange(tokens)[:, None]
    n = 2 * tokens
    return np.fft.irfft(np.fft.rfft(xs, n, axis=0) * np.fft.rfft(weights, n, axis=0), n, axis=0)[:tokens]


def fit_readout(states, answers, values, ridge=1e-6):
    """Find out what a state still knows: the best linear readout by least squares.

    states: (texts, cells), the final state of many texts. answers: (texts,), a number from 0 to values - 1 for each.
    Returns weights (cells + 1, values), for states with a column of ones added at the end.
    Solve (S.T @ S + ridge * identity) W = S.T @ Y, where Y has a 1 at the answer of each text and 0 elsewhere.
    """
    s = np.column_stack([states, np.ones(len(states))])
    y = np.eye(values)[answers]
    return np.linalg.solve(s.T @ s + ridge * np.eye(s.shape[1]), s.T @ y)


def answer(states, weights):
    """The answer with the highest score for each state. Returns an array (texts,) of whole numbers."""
    return np.argmax(np.column_stack([states, np.ones(len(states))]) @ weights, axis=1)
