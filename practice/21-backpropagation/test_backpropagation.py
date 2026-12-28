"""Run with `pytest` (checks starter.py) or `PRACTICE_IMPL=solution pytest`."""

import importlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))
EXPECTED = json.loads((Path(__file__).parent / "expected.json").read_text())
CASES = pytest.mark.parametrize("case", EXPECTED["cases"], ids=lambda c: c["name"])


def build(case):
    return {
        "weights": [np.array(W, dtype=float) for W in EXPECTED["weights"]],
        "biases": [np.array(b, dtype=float) for b in EXPECTED["biases"]],
        "f": case["f"],
        "skip": case["skip"],
    }


def random_net(sizes, f, skip=False, scale=1.0, seed=0):
    rng = np.random.default_rng(seed)
    pairs = list(zip(sizes[1:], sizes))
    return {
        "weights": [rng.normal(size=pair) * scale / np.sqrt(pair[1]) for pair in pairs],
        "biases": [np.zeros(units) for units, _ in pairs],
        "f": f,
        "skip": skip,
    }


@CASES
def test_forward(case):
    values, sums = impl.forward(build(case), EXPECTED["x"])
    assert len(values) == 4 and len(sums) == 3
    assert values[-1][0] == pytest.approx(case["output"], abs=1e-9)


@CASES
def test_backward(case):
    net = build(case)
    weight_grads, bias_grads = impl.backward(net, *impl.forward(net, EXPECTED["x"]), EXPECTED["y"])
    for got, want in zip(weight_grads, case["weight_grads"], strict=True):
        np.testing.assert_allclose(got, want, atol=1e-9)
    for got, want in zip(bias_grads, case["bias_grads"], strict=True):
        np.testing.assert_allclose(got, want, atol=1e-9)


@CASES
def test_nudge_agrees_and_puts_the_weight_back(case):
    net = build(case)
    before = [W.copy() for W in net["weights"]]
    for layer, grads in enumerate(case["weight_grads"]):
        for unit, row in enumerate(grads):
            for i, want in enumerate(row):
                assert impl.nudge(net, EXPECTED["x"], EXPECTED["y"], layer, unit, i) == pytest.approx(want, abs=1e-6)
    for W, old in zip(net["weights"], before):
        np.testing.assert_array_equal(W, old)


@pytest.mark.parametrize("f, skip", [("tanh", False), ("sigmoid", True), ("relu", True)])
def test_your_gradient_passes_your_own_check(f, skip):
    net = random_net([3, 5, 5, 5, 1], f, skip, seed=4)
    x, y = [0.3, -0.7, 0.5], 1.0
    weight_grads, _ = impl.backward(net, *impl.forward(net, x), y)
    for layer, grads in enumerate(weight_grads):
        assert grads.shape == net["weights"][layer].shape
        assert impl.nudge(net, x, y, layer, 0, 1) == pytest.approx(grads[0, 1], abs=1e-6)


def test_sigmoids_starve_the_first_layer_and_skips_feed_it():
    def ratio(skip):
        net = random_net([2] + [8] * 8 + [1], "sigmoid", skip, seed=1)
        grads, _ = impl.backward(net, *impl.forward(net, [0.9, 0.9]), 1.0)
        return np.abs(grads[0]).mean() / np.abs(grads[-1]).mean()

    assert ratio(False) < 1e-4
    assert ratio(True) > 1e-3


def test_one_step_uses_the_mean_gradient():
    case = EXPECTED["cases"][0]
    net = build(case)
    losses = impl.train(net, [(EXPECTED["x"], EXPECTED["y"])] * 3, rate=0.1, steps=1)
    assert losses == [pytest.approx(0.5 * (case["output"] - EXPECTED["y"]) ** 2)]
    for W, old, grad in zip(net["weights"], EXPECTED["weights"], case["weight_grads"]):
        np.testing.assert_allclose(W, np.array(old) - 0.1 * np.array(grad), atol=1e-9)


def test_it_learns_what_no_straight_line_can():
    examples = [([a, b], 1.0 if a * b > 0 else -1.0) for a in (-0.9, 0.9) for b in (-0.9, 0.9)]
    losses = impl.train(random_net([2, 8, 8, 1], "tanh", seed=0), examples, rate=0.1, steps=500)
    assert losses[0] > 0.3
    assert losses[-1] < 0.01
