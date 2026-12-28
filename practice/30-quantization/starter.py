"""Running a rounded model: levels, codes, scales per row, rounding for the answers, calibration, whole-number layers, speed.

Fill in every TODO, then run pytest.
"""

from typing import NamedTuple

import numpy as np


class Grid(NamedTuple):
    """Evenly spaced levels. The code c, from 0 to top, stands for step * (c - zero)."""

    step: float
    zero: int
    top: int


def level_grid(low, high, bits, shifted):
    """The grid for numbers between low and high.

    shifted: codes from 0 to 2**bits - 1. Widen the range so that it contains 0, let the lowest code stand for
    the low end, and round `zero` to a whole number, so that 0 itself is stored exactly.
    not shifted: levels reach equally far on both sides of 0. With h = 2**(bits - 1) - 1, zero is h and top is 2 * h.
    A range of zero width gets step 1.
    """
    # TODO 1. The two cases return Grid(step, zero, top).
    raise NotImplementedError("level_grid")


def to_codes(x, grid):
    """The code of the nearest level for every number. Numbers outside the range get the outermost code."""
    # TODO 2. np.round, then np.clip, then whole numbers.
    raise NotImplementedError("to_codes")


def from_codes(codes, grid):
    """The numbers that the codes stand for."""
    # TODO 3. One line.
    raise NotImplementedError("from_codes")


def quantize_rows(weights, bits):
    """Round a matrix, every row on its own symmetric grid. Returns the rounded matrix."""
    # TODO 4. Go row by row: reach, grid, codes, numbers.
    raise NotImplementedError("quantize_rows")


def round_for_answers(weights, bits, examples):
    """Round a matrix so that weights @ x changes little for the examples (one per row). This is the core of GPTQ.

    H = examples.T @ examples / count, plus 1% of the mean of its diagonal on the diagonal. Start with its inverse, P.
    The grids are those of quantize_rows. Then for every input i, in order:
      1. round column i, and note the error e = before - after, one number per row
      2. the columns j > i make up for it: column j -= e * P[j, i] / P[i, i]
      3. input i is settled: P -= outer(P[:, i], P[i, :]) / P[i, i]
    """
    # TODO 5. Follow the three steps. Work on a copy of the weights.
    raise NotImplementedError("round_for_answers")


def calibrate(batches, bits):
    """The shifted grid that just holds every value in all batches. `batches` can be read only once."""
    # TODO 6. Keep the lowest and highest value seen so far.
    raise NotImplementedError("calibrate")


def whole_number_layer(weight_codes, weight_grid, value_codes, value_grid):
    """weights @ values, where the matrix product itself only sees whole numbers.

    Both grids have one step for everything. Subtract the zeros, multiply as integers, and scale once at the end.
    """
    # TODO 7. Do not turn the codes back into numbers first.
    raise NotImplementedError("whole_number_layer")


def tokens_per_second(weights, bits, batch, bytes_per_second, flops):
    """Speed of generation, all answers in the batch together.

    One step reads all weights once, whatever the batch, and does 2 operations per weight for every answer.
    Both happen at the same time, so the step takes as long as the slower one. It gives every answer one token.
    """
    # TODO 8. Bits are not bytes.
    raise NotImplementedError("tokens_per_second")
