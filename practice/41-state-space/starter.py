"""State space models: read a text into a few numbers, one token at a time or all at once.

Fill in every TODO, then run pytest.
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
    # TODO 1. First build an array (tokens, cells) with the steps, 1 or `step`. np.where helps.
    raise NotImplementedError("keep_table")


def read(xs, keep):
    """Read token by token. Returns the state after every token, an array (tokens, cells)."""
    # TODO 2.
    raise NotImplementedError("read")


def influence(keep):
    """With which weight does each token stand in the final state? Returns an array (tokens, cells).

    The final state is (influence(keep) * xs).sum(axis=0). A token's weight is what was taken in, times all that was
    kept since.
    """
    # TODO 3. Go backwards, or use np.cumprod on the reversed array. The last token has nothing after it.
    raise NotImplementedError("influence")


def join(first, second):
    """Two stretches of text as one. A stretch is a pair (keep, add): it turns every h into keep * h + add."""
    # TODO 4. Put the result of the first into the second, and sort it into a part with h and a part without.
    raise NotImplementedError("join")


def read_in_rounds(xs, keep):
    """The same states as read, in few rounds. Returns (states, number of rounds).

    Start with every token as a stretch of its own. In round r = 0, 1, 2, ... join every place i >= 2**r with the
    stretch that ends 2**r places before it, all at the same time. Stop when every stretch begins at the first token.
    No loop over tokens: work on whole arrays.
    """
    # TODO 5. Use join on slices of the arrays. Take care not to change an array that you still need in this round.
    raise NotImplementedError("read_in_rounds")


def convolve(xs, keep):
    """The same states as read, for cells that treat every token alike. keep has the shape (cells,).

    Then the state is a convolution of xs with the weights (1 - keep) * keep ** (0, 1, 2, ...). Use the Fourier
    transform: np.fft.rfft with n = 2 * tokens, so that the end does not wrap around to the start.
    """
    # TODO 6.
    raise NotImplementedError("convolve")


def fit_readout(states, answers, values, ridge=1e-6):
    """Find out what a state still knows: the best linear readout by least squares.

    states: (texts, cells), the final state of many texts. answers: (texts,), a number from 0 to values - 1 for each.
    Returns weights (cells + 1, values), for states with a column of ones added at the end.
    Solve (S.T @ S + ridge * identity) W = S.T @ Y, where Y has a 1 at the answer of each text and 0 elsewhere.
    """
    # TODO 7.
    raise NotImplementedError("fit_readout")


def answer(states, weights):
    """The answer with the highest score for each state. Returns an array (texts,) of whole numbers."""
    # TODO 8.
    raise NotImplementedError("answer")
