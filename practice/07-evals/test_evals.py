"""Run with `pytest` (checks starter.py) or `PRACTICE_IMPL=solution pytest`."""

import importlib
import json
import os
from pathlib import Path

import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))
EXPECTED = json.loads((Path(__file__).parent / "expected.json").read_text())


@pytest.mark.parametrize("case", EXPECTED["wilson"], ids=lambda c: f'{c["passes"]} of {c["n"]}')
def test_wilson_matches_the_visualizer(case):
    low, high = impl.wilson(case["passes"], case["n"])
    assert low == pytest.approx(case["low"], abs=1e-9)
    assert high == pytest.approx(case["high"], abs=1e-9)


def test_four_times_the_tasks_halves_the_interval():
    def width(passes, n):
        low, high = impl.wilson(passes, n)
        return high - low

    assert width(700, 1000) / width(2800, 4000) == pytest.approx(2, rel=0.01)


@pytest.mark.parametrize("case", EXPECTED["pass_all"], ids=lambda c: f'p={c["p"]} k={c["k"]}')
def test_pass_all(case):
    assert impl.pass_all(case["p"], case["k"]) == pytest.approx(case["value"])


@pytest.mark.parametrize("case", EXPECTED["tasks_needed"], ids=lambda c: f'{c["p_a"]} vs {c["p_b"]}')
def test_tasks_needed(case):
    assert impl.tasks_needed(case["p_a"], case["p_b"]) == case["tasks"]


def test_equal_models_can_never_be_told_apart():
    assert impl.tasks_needed(0.7, 0.7) == float("inf")


@pytest.mark.parametrize("case", EXPECTED["simulated"], ids=lambda c: f'p={c["p"]} n={c["n"]} seed={c["seed"]}')
def test_simulated_eval_matches_the_visualizer(case):
    results = impl.simulate_eval(case["p"], case["n"], case["seed"])
    assert len(results) == case["n"]
    assert sum(results) == case["passes"]


@pytest.mark.parametrize("case", EXPECTED["wrong_winner"], ids=lambda c: f'{c["p_better"]} vs {c["p_worse"]} n={c["n"]}')
def test_wrong_winner_rate_matches_the_visualizer(case):
    args = (case["p_better"], case["p_worse"], case["n"], case["runs"], case["seed"])
    assert impl.score_gaps(*args)[:8] == case["first_gaps"]
    assert impl.wrong_winner_rate(*args) == pytest.approx(case["rate"])
