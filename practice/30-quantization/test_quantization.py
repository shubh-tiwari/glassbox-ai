"""Run with `pytest` (checks starter.py) or `PRACTICE_IMPL=solution pytest`."""

import importlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))
EXPECTED = json.loads((Path(__file__).parent / "expected.json").read_text())
WEIGHTS = np.array(EXPECTED["weights"])
EXAMPLES = np.array(EXPECTED["examples"])


@pytest.mark.parametrize("case", EXPECTED["grids"], ids=lambda c: f"{c['low']} to {c['high']}, {c['bits']} bits{', shifted' if c['shifted'] else ''}")
def test_level_grid(case):
    grid = impl.level_grid(case["low"], case["high"], case["bits"], case["shifted"])
    assert grid.step == pytest.approx(case["step"])
    assert (grid.zero, grid.top) == (case["zero"], case["top"])


def test_zero_is_always_stored_exactly():
    for low, high in [(-1.3, 0.4), (0.7, 3.1), (-5.0, -2.0), (0.0, 0.0)]:
        for shifted in (True, False):
            grid = impl.level_grid(low, high, 4, shifted)
            assert impl.from_codes(impl.to_codes(np.zeros(2), grid), grid).tolist() == [0, 0]


def test_codes_are_whole_numbers_in_range():
    grid = impl.level_grid(0, 3, 4, True)
    codes = impl.to_codes(np.array([-9.0, 0.0, 0.29, 0.31, 3.0, 50.0]), grid)
    assert np.issubdtype(codes.dtype, np.integer)
    assert codes.tolist() == [0, 0, 1, 2, 15, 15]


def test_a_shift_saves_a_bit_on_values_that_are_never_negative():
    values = np.random.default_rng(0).uniform(0, 1, 2000)

    def off(bits, shifted):
        grid = impl.level_grid(0, values.max(), bits, shifted)
        return np.abs(impl.from_codes(impl.to_codes(values, grid), grid) - values).mean()

    assert off(4, True) < 0.55 * off(4, False)
    assert off(4, True) == pytest.approx(off(5, False), rel=0.05)


@pytest.mark.parametrize("case", EXPECTED["rounded"], ids=lambda c: f"{c['bits']} bits")
def test_quantize_rows(case):
    np.testing.assert_allclose(impl.quantize_rows(WEIGHTS, case["bits"]), case["nearest"], atol=1e-9)


@pytest.mark.parametrize("case", EXPECTED["rounded"], ids=lambda c: f"{c['bits']} bits")
def test_round_for_answers(case):
    before = WEIGHTS.copy()
    np.testing.assert_allclose(impl.round_for_answers(WEIGHTS, case["bits"], EXAMPLES), case["answers"], atol=1e-9)
    np.testing.assert_array_equal(WEIGHTS, before)


def test_rounding_for_answers_beats_nearest_on_new_questions():
    rng = np.random.default_rng(4)
    mix = rng.normal(size=(3, 16))
    inputs = np.maximum(0, rng.normal(size=(600, 3)) @ mix)
    weights = rng.normal(size=(8, 16))
    examples, fresh = inputs[:300], inputs[300:]

    def off(stored):
        return np.linalg.norm(fresh @ (stored - weights).T)

    nearest = impl.quantize_rows(weights, 3)
    clever = impl.round_for_answers(weights, 3, examples)
    assert off(clever) < 0.8 * off(nearest)
    assert np.linalg.norm(clever - weights) > np.linalg.norm(nearest - weights)  # the weights themselves are further off


def test_calibrate_reads_every_batch_once():
    rng = np.random.default_rng(2)
    batches = [rng.uniform(0, 2, 50), np.array([0.5, 6.0]), rng.uniform(0, 1, 50)]
    grid = impl.calibrate(iter(batches), 8)
    assert (grid.zero, grid.top) == (0, 255)
    assert grid.step == pytest.approx(6 / 255)


def test_whole_number_layer():
    rng = np.random.default_rng(3)
    weights, values = rng.normal(size=(5, 7)), rng.uniform(0, 4, size=7)
    a = impl.level_grid(-np.abs(weights).max(), np.abs(weights).max(), 8, False)
    b = impl.level_grid(0, 4, 8, True)
    codes, inputs = impl.to_codes(weights, a), impl.to_codes(values, b)
    got = impl.whole_number_layer(codes, a, inputs, b)
    np.testing.assert_allclose(got, impl.from_codes(codes, a) @ impl.from_codes(inputs, b))
    np.testing.assert_allclose(got, weights @ values, atol=0.15)


@pytest.mark.parametrize("case", EXPECTED["speed"], ids=lambda c: f"{c['bits']} bits, {c['batch']} at once")
def test_tokens_per_second(case):
    got = impl.tokens_per_second(case["weights"], case["bits"], case["batch"], case["bytes_per_second"], case["flops"])
    assert got == pytest.approx(case["tokens_per_second"])
