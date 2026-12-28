"""Run with `pytest` (checks starter.py) or `PRACTICE_IMPL=solution pytest`."""

import importlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))
EXPECTED = json.loads((Path(__file__).parent / "expected.json").read_text())
LEVELS = np.array(EXPECTED["nf4_levels"])
WEIGHTS = np.array(EXPECTED["weights"])
STORED = pytest.mark.parametrize("case", EXPECTED["stored"], ids=lambda c: f"block {c['block']}{', 8-bit scales' if c['double'] else ''}")


def test_nf4_levels():
    np.testing.assert_allclose(impl.nf4_levels(), LEVELS, atol=1e-6)


@STORED
def test_store_and_read_back(case):
    codes, scales = impl.quantize(WEIGHTS, case["block"], LEVELS)
    assert codes.min() >= 0 and codes.max() <= 15
    if case["double"]:
        scales = impl.squeeze_scales(scales)
    np.testing.assert_allclose(impl.dequantize(codes, scales, case["block"], LEVELS), case["weights"], atol=1e-9)


def test_a_block_of_zeros_stays_zero():
    codes, scales = impl.quantize(np.zeros(6), 4, LEVELS)
    assert scales.tolist() == [0, 0]
    assert impl.dequantize(codes, scales, 4, LEVELS).tolist() == [0] * 6


def test_a_huge_weight_harms_only_its_own_block():
    weights = np.random.default_rng(0).normal(size=256)
    spoiled = weights.copy()
    spoiled[0] = 40

    def error_of_the_others(block):
        codes, scales = impl.quantize(spoiled, block, LEVELS)
        return np.abs(impl.dequantize(codes, scales, block, LEVELS) - spoiled)[1:].mean()

    assert error_of_the_others(256) > 3 * error_of_the_others(16)


def test_two_codes_share_a_byte():
    packed = impl.pack(np.array([1, 2, 15, 0, 7]))
    assert packed.dtype == np.uint8
    assert packed.tolist() == [0x12, 0xF0, 0x70]
    assert impl.unpack(packed, 5).tolist() == [1, 2, 15, 0, 7]


def test_squeezed_scales_stay_close_and_leave_the_input_alone():
    scales = np.random.default_rng(1).uniform(0.5, 1, size=600)
    before = scales.copy()
    squeezed = impl.squeeze_scales(scales)
    np.testing.assert_array_equal(scales, before)
    assert 0 < np.abs(squeezed - scales).max() <= 0.5 / 255 + 1e-9
    assert squeezed[:256].max() == pytest.approx(scales[:256].max())


@pytest.mark.parametrize("case", EXPECTED["bits"], ids=lambda c: f"block {c['block']}, double {c['double']}")
def test_bits_per_weight(case):
    assert impl.bits_per_weight(case["block"], case["double"]) == pytest.approx(case["bits"])


def layer(rank=2, seed=3):
    rng = np.random.default_rng(seed)
    made = impl.QLoRALinear(rng.normal(size=(6, 8)) / 3, rank, rng, block=16)
    return made, rng


def test_a_new_adapter_changes_nothing():
    made, rng = layer()
    x = rng.normal(size=8)
    np.testing.assert_allclose(made.forward(x), made.frozen() @ x)
    assert made.packed.nbytes == 24  # 48 weights, 4 bits each


def test_gradients_agree_with_a_nudge():
    made, rng = layer()
    made.B = rng.normal(size=made.B.shape)
    x, dy = rng.normal(size=8), rng.normal(size=6)
    made.forward(x)
    dB, dA, dx = made.backward(dy)

    def slope(array, at):
        old = array[at]
        array[at] = old + 1e-6
        up = dy @ made.forward(x)
        array[at] = old - 1e-6
        down = dy @ made.forward(x)
        array[at] = old
        return (up - down) / 2e-6

    assert dB.shape == made.B.shape and dA.shape == made.A.shape
    assert slope(made.B, (4, 1)) == pytest.approx(dB[4, 1], abs=1e-6)
    assert slope(made.A, (1, 5)) == pytest.approx(dA[1, 5], abs=1e-6)
    assert slope(x, 3) == pytest.approx(dx[3], abs=1e-6)


def test_training_moves_the_adapter_and_not_the_weights():
    rng = np.random.default_rng(5)
    weights = rng.normal(size=(12, 12)) / 3
    goal = weights + np.outer(rng.normal(size=12), rng.normal(size=12)) / 6
    made = impl.QLoRALinear(weights, 2, rng, block=16)
    stored = made.packed.copy()

    def off():
        return np.linalg.norm(made.frozen() + made.B @ made.A - goal) / np.linalg.norm(goal)

    start = off()
    for _ in range(3000):
        x = rng.normal(size=12)
        dB, dA, _ = made.backward((made.forward(x) - goal @ x) / 12)
        made.B -= 0.2 * dB
        made.A -= 0.2 * dA
    np.testing.assert_array_equal(made.packed, stored)
    assert off() < start / 3


@pytest.mark.parametrize("case", EXPECTED["memory"], ids=lambda c: c["name"])
def test_finetune_gib(case):
    got = impl.finetune_gib(case["quantized"], case["kept"], case["trainable"], case["block"], case["double"])
    assert got == pytest.approx(case["gib"], abs=1e-6)
