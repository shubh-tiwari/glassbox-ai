"""Run with `pytest` (checks starter.py) or `PRACTICE_IMPL=solution pytest`."""

import importlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))
EXPECTED = json.loads((Path(__file__).parent / "expected.json").read_text())


def data():
    vocab = impl.build_vocab(EXPECTED["train"])
    return impl.pair_counts(EXPECTED["train"], vocab), impl.pair_counts(EXPECTED["held_out"], vocab)


def test_pair_counts():
    counts = impl.pair_counts("a b a b a c", ["a", "b", "c"])
    assert counts.tolist() == [[0, 2, 1], [2, 0, 0], [0, 0, 0]]


def test_an_untrained_model_guesses_evenly():
    counts, _ = data()
    size = len(EXPECTED["vocab"])
    assert impl.softmax(np.zeros((2, size))) == pytest.approx(np.full((2, size), 1 / size))
    assert impl.loss(np.zeros((size, size)), counts) == pytest.approx(np.log(size))


def test_gradient_matches_a_small_nudge():
    counts, _ = data()
    logits = np.random.default_rng(0).normal(size=counts.shape)
    grad = impl.gradient(logits, counts)
    for a, b in [(0, 1), (2, 3), (5, 0)]:
        nudged = logits.copy()
        nudged[a, b] += 1e-6
        assert grad[a, b] == pytest.approx((impl.loss(nudged, counts) - impl.loss(logits, counts)) / 1e-6, abs=1e-5)


@pytest.mark.parametrize("run", EXPECTED["runs"], ids=lambda r: f'lr={r["learning_rate"]}')
def test_training_matches_the_visualizer(run):
    counts, held_out = data()
    logits, losses = impl.train(counts, run["learning_rate"], run["steps"])
    assert len(losses) == run["steps"] + 1
    assert [losses[i] for i in (0, 1, 10, 50)] == pytest.approx(run["losses"], abs=1e-9)
    assert impl.loss(logits, held_out) == pytest.approx(run["held_out"], abs=1e-9)


def test_loss_never_goes_below_the_floor():
    counts, _ = data()
    floor = impl.loss_floor(counts)
    assert floor == pytest.approx(EXPECTED["floor"], abs=1e-9)
    _, losses = impl.train(counts, 10, 500)
    assert floor <= losses[-1] < floor + 0.01


def test_training_too_long_overfits():
    counts, held_out = data()
    early, _ = impl.train(counts, 20, 11)
    late, _ = impl.train(counts, 20, 200)
    assert impl.loss(late, counts) < impl.loss(early, counts)
    assert impl.loss(late, held_out) > impl.loss(early, held_out)
