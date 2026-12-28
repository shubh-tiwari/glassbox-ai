"""Run with `pytest` (checks starter.py) or `PRACTICE_IMPL=solution pytest`."""

import importlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))
EXPECTED = json.loads((Path(__file__).parent / "expected.json").read_text())


def ravine(w):
    return np.array([0.45, 18.0]) * w


def walk(name, rate, steps, scale=1.0):
    """The path of an optimizer down the ravine from the page."""
    w, m, v = np.array([-2.6, 1.0]), np.zeros(2), np.zeros(2)
    path = [w]
    for t in range(1, steps + 1):
        g = scale * ravine(w)
        if name == "adam":
            w, m, v = impl.adamw_step(w, g, m, v, t, rate, beta2=0.99)
        else:
            w, m = impl.momentum_step(w, g, m, rate, beta=0.9 if name == "momentum" else 0.0)
        path.append(w)
    return np.array(path)


@pytest.mark.parametrize("case", EXPECTED["paths"], ids=lambda c: f"{c['optimizer']} at {c['rate']}")
def test_the_same_path_as_on_the_page(case):
    np.testing.assert_allclose(walk(case["optimizer"], case["rate"], len(case["path"]) - 1), case["path"], atol=1e-6)


def test_steps_do_not_change_their_inputs():
    w, g, m, v = np.ones(3), np.ones(3), np.ones(3), np.ones(3)
    impl.momentum_step(w, g, m, 0.1)
    impl.adamw_step(w, g, m, v, 1, 0.1, decay=0.1)
    for a in (w, g, m, v):
        np.testing.assert_array_equal(a, np.ones(3))


def test_adam_does_not_care_about_the_size_of_the_loss():
    np.testing.assert_allclose(walk("adam", 0.1, 50, scale=1000), walk("adam", 0.1, 50), atol=1e-6)


def test_the_first_adam_step_is_one_learning_rate():
    w, _, _ = impl.adamw_step(np.zeros(3), np.array([1e-3, -5.0, 400.0]), np.zeros(3), np.zeros(3), 1, 0.01)
    np.testing.assert_allclose(w, [-0.01, 0.01, -0.01], rtol=1e-4)


def test_decay_shrinks_every_weight_alike_and_stays_out_of_the_averages():
    w, zero = np.array([2.0, -4.0]), np.zeros(2)
    new, m, v = impl.adamw_step(w, zero, zero, zero, 1, 0.1, decay=0.5)
    np.testing.assert_allclose(new, w * 0.95)
    np.testing.assert_array_equal([m, v], np.zeros((2, 2)))


def test_clip_shortens_all_arrays_together():
    grads, length = impl.clip([np.array([3.0, 0.0]), np.array([[0.0], [4.0]])], 1.0)
    assert length == pytest.approx(5)
    np.testing.assert_allclose(grads[0], [0.6, 0])
    np.testing.assert_allclose(grads[1], [[0], [0.8]])


@pytest.mark.parametrize("g", [[3.0, 4.0], [0.0, 0.0]])
def test_clip_leaves_short_gradients_alone(g):
    grads, length = impl.clip([np.array(g)], 10)
    np.testing.assert_array_equal(grads[0], g)
    assert length == pytest.approx(np.hypot(*g))


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_clip_refuses_broken_gradients(bad):
    grads, length = impl.clip([np.ones(2), np.array([bad])], 1.0)
    assert grads is None and not np.isfinite(length)


@pytest.mark.parametrize("case", EXPECTED["rates"], ids=lambda c: f"step {c['step']} of {c['steps']}")
def test_learning_rate(case):
    assert impl.learning_rate(case["step"], case["steps"], case["warmup"], 1.0) == pytest.approx(case["rate"], abs=1e-9)


def test_learning_rate_ends_at_the_floor():
    assert impl.learning_rate(100, 100, 10, 3e-4, floor=3e-5) == pytest.approx(3e-5)


def noisy_line(seed, broken_at=None):
    """Fit y = 3x - 2 from small noisy batches. The gradients come as one array for the slope and one for the shift."""
    rng, calls = np.random.default_rng(seed), []

    def gradients(weights):
        calls.append(1)
        x = rng.uniform(-1, 1, 8)
        off = weights[0][0] * x + weights[1][0] - (3 * x - 2 + rng.normal(0, 0.5, 8))
        if len(calls) == broken_at:
            off = off * np.nan
        return [np.array([np.mean(2 * off * x)]), np.array([np.mean(2 * off)])]

    return gradients


def test_train_finds_the_line():
    slope, shift = impl.train([np.zeros(1), np.zeros(1)], noisy_line(0), steps=600, warmup=30, peak=0.05, limit=1.0)
    assert slope[0] == pytest.approx(3, abs=0.12)
    assert shift[0] == pytest.approx(-2, abs=0.12)


def test_train_survives_a_broken_batch():
    slope, shift = impl.train([np.zeros(1), np.zeros(1)], noisy_line(0, broken_at=100), steps=600, warmup=30, peak=0.05, limit=1.0)
    assert slope[0] == pytest.approx(3, abs=0.12)
    assert shift[0] == pytest.approx(-2, abs=0.12)


def test_a_skipped_step_does_not_count_for_adam():
    # The first gradient is broken, so the second is Adam's first: it moves by exactly one learning rate.
    calls = []

    def gradients(weights):
        calls.append(1)
        return [np.array([np.nan if len(calls) == 1 else 5.0])]

    (w,) = impl.train([np.zeros(1)], gradients, steps=3, warmup=2, peak=0.1)
    np.testing.assert_allclose(w, [-0.1], rtol=1e-6)  # the rate at step 3 of 3 is zero
