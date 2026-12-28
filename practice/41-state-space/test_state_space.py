"""Run with `pytest` (checks starter.py) or `PRACTICE_IMPL=solution pytest`."""

import importlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))
EXPECTED = json.loads((Path(__file__).parent / "expected.json").read_text())
RNG = np.random.default_rng(0)


def random_text(tokens=50, cells=6):
    return RNG.normal(size=(tokens, cells)), RNG.uniform(0.2, 0.99, size=(tokens, cells))


def test_keep_table():
    keep = impl.keep_table([1, 100], [False, True], [True, False, True])
    assert keep.shape == (3, 2)
    assert keep[:, 0] == pytest.approx(np.exp([-1, -1, -1]))
    assert keep[:, 1] == pytest.approx(np.exp([-0.01, -0.0001, -0.01]))


def test_read_by_hand():
    states = impl.read(np.array([[4.0], [8.0], [0.0]]), np.array([[0.5], [0.75], [0.5]]))
    assert states[:, 0] == pytest.approx([2, 3.5, 1.75])


@pytest.mark.parametrize("case", EXPECTED["cases"], ids=lambda c: c["name"])
def test_same_states_as_the_page(case):
    important = [token < 8 for token in case["tokens"]]
    keep = impl.keep_table(case["speeds"], case["choosy"], important)
    xs = np.array(EXPECTED["weights"])[case["tokens"]]
    assert impl.read(xs, keep)[-1] == pytest.approx(case["final"], abs=1e-9)
    assert impl.influence(keep)[0] == pytest.approx(case["first_token"], abs=1e-12)


def test_influence_explains_the_state():
    xs, keep = random_text()
    share = impl.influence(keep)
    assert share.shape == xs.shape
    assert (share * xs).sum(axis=0) == pytest.approx(impl.read(xs, keep)[-1])
    # What is not there is still the empty start.
    assert share.sum(axis=0) == pytest.approx(1 - keep.prod(axis=0))


def test_influence_does_not_change_its_input():
    _, keep = random_text(5)
    before = keep.copy()
    impl.influence(keep)
    assert np.array_equal(keep, before)


def test_join():
    keep, add = impl.join((0.5, 3.0), (0.25, 1.0))
    for h in (-2.0, 0.0, 7.0):
        assert keep * h + add == pytest.approx(0.25 * (0.5 * h + 3) + 1)


def test_join_order_of_the_stretches_matters_but_not_the_grouping():
    a, b, c = (0.5, 1.0), (0.2, -3.0), (0.9, 2.0)
    assert impl.join(impl.join(a, b), c) == pytest.approx(impl.join(a, impl.join(b, c)))
    assert impl.join(a, b)[1] != pytest.approx(impl.join(b, a)[1])


@pytest.mark.parametrize(("tokens", "rounds"), [(1, 0), (2, 1), (16, 4), (17, 5), (300, 9)])
def test_read_in_rounds(tokens, rounds):
    xs, keep = random_text(tokens)
    before = xs.copy(), keep.copy()
    states, used = impl.read_in_rounds(xs, keep)
    assert used == rounds
    assert states == pytest.approx(impl.read(xs, keep))
    assert np.array_equal(xs, before[0]) and np.array_equal(keep, before[1])


def test_convolve():
    xs, _ = random_text(64)
    keep = np.array([0.1, 0.5, 0.9, 0.99, 0.999, 0.3])
    assert impl.convolve(xs, keep) == pytest.approx(impl.read(xs, np.tile(keep, (64, 1))))


def test_readout_finds_a_simple_rule():
    states = RNG.normal(size=(500, 3))
    answers = (states[:, 1] > 0.0).astype(int)
    weights = impl.fit_readout(states, answers, 2)
    assert weights.shape == (4, 2)
    assert np.mean(impl.answer(states, weights) == answers) > 0.95


def test_readout_uses_the_column_of_ones():
    states = np.array([[5.0], [6.0], [7.0], [8.0]])
    assert impl.answer(states, impl.fit_readout(states, np.array([0, 0, 1, 1]), 2)).tolist() == [0, 0, 1, 1]


def recall(choosy, tokens=100, texts=1500, cells=24):
    """One fact near the start, then filler. How often can it be read at the end of new texts?"""
    rng = np.random.default_rng(1)
    table = rng.normal(size=(20, cells))
    speeds = 32 ** (np.arange(cells) / (cells - 1))
    important = np.arange(tokens) == 2
    keep = impl.keep_table(speeds, np.full(cells, choosy), important)
    share = impl.influence(keep)
    words = np.where(important, rng.integers(0, 8, (texts, tokens)), rng.integers(8, 20, (texts, tokens)))
    final = np.einsum("tc,ntc->nc", share, table[words])
    half = texts // 2
    weights = impl.fit_readout(final[:half], words[:half, 2], 8)
    return np.mean(impl.answer(final[half:], weights) == words[half:, 2])


def test_a_fact_is_lost_without_a_choice():
    assert recall(False) < 0.35


def test_a_fact_survives_if_the_cells_choose():
    assert recall(True) > 0.95
