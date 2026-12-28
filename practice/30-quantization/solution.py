"""Running a rounded model: levels, codes, scales per row, rounding for the answers, calibration, whole-number layers, speed.

Reference answer.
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
    if shifted:
        low, high = min(0.0, low), max(0.0, high)
        top = 2**bits - 1
        step = (high - low) / top or 1.0
        return Grid(step, int(np.round(-low / step)), top)
    half = 2 ** (bits - 1) - 1
    return Grid(max(abs(low), abs(high)) / half or 1.0, half, 2 * half)


def to_codes(x, grid):
    """The code of the nearest level for every number. Numbers outside the range get the outermost code."""
    return np.clip(np.round(np.asarray(x) / grid.step) + grid.zero, 0, grid.top).astype(int)


def from_codes(codes, grid):
    """The numbers that the codes stand for."""
    return grid.step * (codes - grid.zero)


def quantize_rows(weights, bits):
    """Round a matrix, every row on its own symmetric grid. Returns the rounded matrix."""
    out = np.empty(weights.shape)
    for r, row in enumerate(weights):
        reach = np.abs(row).max()
        grid = level_grid(-reach, reach, bits, shifted=False)
        out[r] = from_codes(to_codes(row, grid), grid)
    return out


def round_for_answers(weights, bits, examples):
    """Round a matrix so that weights @ x changes little for the examples (one per row). This is the core of GPTQ.

    H = examples.T @ examples / count, plus 1% of the mean of its diagonal on the diagonal. Start with its inverse, P.
    The grids are those of quantize_rows. Then for every input i, in order:
      1. round column i, and note the error e = before - after, one number per row
      2. the columns j > i make up for it: column j -= e * P[j, i] / P[i, i]
      3. input i is settled: P -= outer(P[:, i], P[i, :]) / P[i, i]
    """
    w = np.array(weights, dtype=float)
    together = examples.T @ examples / len(examples)
    together += 0.01 * np.mean(np.diag(together)) * np.eye(len(together))
    p = np.linalg.inv(together)
    grids = [level_grid(-reach, reach, bits, shifted=False) for reach in np.abs(w).max(axis=1)]
    for i in range(w.shape[1]):
        before = w[:, i].copy()
        w[:, i] = [from_codes(to_codes(v, grid), grid) for v, grid in zip(before, grids)]
        w[:, i + 1 :] -= np.outer(before - w[:, i], p[i + 1 :, i]) / p[i, i]
        p -= np.outer(p[:, i], p[i, :]) / p[i, i]
    return w


def calibrate(batches, bits):
    """The shifted grid that just holds every value in all batches. `batches` can be read only once."""
    low = high = 0.0
    for batch in batches:
        low, high = min(low, float(np.min(batch))), max(high, float(np.max(batch)))
    return level_grid(low, high, bits, shifted=True)


def whole_number_layer(weight_codes, weight_grid, value_codes, value_grid):
    """weights @ values, where the matrix product itself only sees whole numbers.

    Both grids have one step for everything. Subtract the zeros, multiply as integers, and scale once at the end.
    """
    total = (weight_codes - weight_grid.zero) @ (value_codes - value_grid.zero)
    return weight_grid.step * value_grid.step * total


def tokens_per_second(weights, bits, batch, bytes_per_second, flops):
    """Speed of generation, all answers in the batch together.

    One step reads all weights once, whatever the batch, and does 2 operations per weight for every answer.
    Both happen at the same time, so the step takes as long as the slower one. It gives every answer one token.
    """
    read = weights * bits / 8 / bytes_per_second
    compute = batch * 2 * weights / flops
    return batch / max(read, compute)
