"""Run with `pytest` (checks starter.py) or `PRACTICE_IMPL=solution pytest`."""

import importlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))
EXPECTED = json.loads((Path(__file__).parent / "expected.json").read_text(), parse_constant=float)
LAW = impl.CHINCHILLA


def number(v):
    return np.inf if v == "inf" else v


@pytest.mark.parametrize("case", EXPECTED["losses"], ids=lambda c: f"{c['n']:.0e} params")
def test_loss(case):
    assert impl.loss(LAW, case["n"], case["d"]) == pytest.approx(case["loss"], abs=1e-9)


def test_loss_works_on_arrays():
    out = impl.loss(LAW, np.array([1e9, 1e10]), np.array([1e11, 1e11]))
    assert out.shape == (2,) and out[0] > out[1]


@pytest.mark.parametrize("case", EXPECTED["splits"], ids=lambda c: f"{c['budget']:.0e}")
def test_best_split(case):
    n, d = impl.best_split(LAW, case["budget"])
    assert n == pytest.approx(case["n"], rel=1e-9)
    assert d == pytest.approx(case["d"], rel=1e-9)
    assert 6 * n * d == pytest.approx(case["budget"], rel=1e-9)


def test_best_split_really_is_lowest():
    budget = 1e24
    n, d = impl.best_split(LAW, budget)
    for f in (0.8, 1.25):
        assert impl.loss(LAW, n, d) < impl.loss(LAW, n * f, budget / (6 * n * f))


def test_chinchilla_was_about_twenty_tokens_per_parameter():
    n, d = impl.best_split(LAW, 5.76e23)
    assert 15 < d / n < 25


def test_fit_finds_a_law_without_noise():
    rng = np.random.default_rng(0)
    sizes = 10 ** rng.uniform(7, 9.5, 40)
    tokens = 10 ** rng.uniform(9, 11.5, 40)
    found = impl.fit(sizes, tokens, impl.loss(LAW, sizes, tokens))
    # A thousand times beyond the runs, the prediction must still hold.
    assert impl.loss(found, 30e9, 5.6e12) == pytest.approx(impl.loss(LAW, 30e9, 5.6e12), abs=0.003)
    assert found["floor"] == pytest.approx(LAW["floor"], abs=0.05)


def test_fit_on_the_test_runs_of_the_page():
    runs = EXPECTED["runs"]
    found = impl.fit([r["n"] for r in runs], [r["d"] for r in runs], [r["loss"] for r in runs])
    plan = EXPECTED["fitted"]["plan"]
    assert impl.loss(found, plan["size"], plan["tokens"]) == pytest.approx(EXPECTED["fitted"]["predicted"], abs=0.004)


def test_fit_returns_a_law():
    runs = EXPECTED["runs"]
    found = impl.fit([r["n"] for r in runs], [r["d"] for r in runs], [r["loss"] for r in runs])
    assert set(found) == {"floor", "a", "alpha", "b", "beta"}
    assert found["a"] >= 0 and found["b"] >= 0


@pytest.mark.parametrize("case", EXPECTED["worth"], ids=lambda c: f"{c['read'] / c['text']:.1f} passes")
def test_worth(case):
    assert impl.worth(case["read"], case["text"]) == pytest.approx(case["worth"], rel=1e-9)


def test_worth_never_passes_the_limit():
    assert impl.worth(1e20, 1e12) <= 1e12 * (1 + impl.REPEAT_LIMIT)
    assert impl.worth(4e12, 1e12) / 4e12 > 0.9  # four passes: almost as good as new text


@pytest.mark.parametrize("case", EXPECTED["reach"], ids=lambda c: f"{c['n']:.0e}")
def test_tokens_to_reach(case):
    want = number(case["tokens"])
    got = impl.tokens_to_reach(LAW, case["target"], case["n"], case["text"])
    if np.isinf(want):
        assert np.isinf(got)
    else:
        assert got == pytest.approx(want, rel=1e-6)


def test_tokens_to_reach_with_endless_text():
    target = impl.loss(LAW, 30e9, 1e12)
    assert impl.tokens_to_reach(LAW, target, 30e9) == pytest.approx(1e12, rel=1e-9)


def test_life_dollars():
    assert impl.life_dollars(1e9, 1e12, 0) == pytest.approx(6e21 / 4e14 / 3600 * 2)
    assert impl.life_dollars(1e9, 0, 1e12) == pytest.approx(2e21 / 1e14 / 3600 * 2)


@pytest.mark.parametrize("case", EXPECTED["cheapest"], ids=lambda c: f"writes {c['written']:.0e}")
def test_cheapest_size(case):
    assert impl.cheapest_size(LAW, case["target"], case["sizes"], case["written"], case["text"]) == case["n"]


def test_traffic_makes_the_cheapest_model_smaller():
    quiet, busy = (impl.cheapest_size(LAW, c["target"], c["sizes"], c["written"], c["text"]) for c in EXPECTED["cheapest"])
    assert busy < quiet
