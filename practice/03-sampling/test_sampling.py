"""Run with `pytest` (checks starter.py) or `PRACTICE_IMPL=solution pytest`."""

import importlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))
EXPECTED = json.loads((Path(__file__).parent / "expected.json").read_text())
LOGITS = EXPECTED["logits"]


def test_softmax_sums_to_one_and_keeps_the_order():
    probs = impl.softmax(LOGITS)
    assert probs.sum() == pytest.approx(1)
    assert list(np.argsort(-probs)) == list(range(len(LOGITS)))


def test_temperature_sharpens_and_flattens():
    cold, normal, hot = (impl.softmax(LOGITS, t)[0] for t in (0.5, 1.0, 2.0))
    assert cold > normal > hot


def test_softmax_survives_large_logits():
    assert impl.softmax([1000.0, 999.0])[0] == pytest.approx(1 / (1 + np.exp(-1)))


def test_top_k_keeps_exactly_k():
    probs = impl.top_k(impl.softmax(LOGITS), 3)
    assert np.count_nonzero(probs) == 3
    assert probs.sum() == pytest.approx(1)
    assert probs[3:] == pytest.approx(0)


def test_top_p_keeps_the_smallest_set_that_reaches_p():
    base = impl.softmax(LOGITS)
    kept = np.count_nonzero(impl.top_p(base, 0.9))
    assert base[:kept].sum() >= 0.9
    assert base[: kept - 1].sum() < 0.9


def test_top_p_always_keeps_the_most_likely_token():
    probs = impl.top_p(impl.softmax(LOGITS), 0.01)
    assert probs[0] == pytest.approx(1)


@pytest.mark.parametrize("case", EXPECTED["cases"], ids=lambda c: f'T={c["temperature"]} k={c["k"]} p={c["p"]}')
def test_matches_the_visualizer(case):
    probs = impl.next_token_probs(LOGITS, case["temperature"], case["k"], case["p"])
    assert probs == pytest.approx(np.array(case["probs"]), abs=1e-9)


@pytest.mark.parametrize("case", EXPECTED["draws_at_temperature_1"], ids=lambda c: f'u={c["u"]}')
def test_draw_matches_the_visualizer(case):
    assert impl.sample(impl.softmax(LOGITS), case["u"]) == case["index"]


def test_draw_never_returns_a_removed_token():
    probs = impl.top_k(impl.softmax(LOGITS), 2)
    assert {impl.sample(probs, u) for u in np.linspace(0, 0.999999, 200)} == {0, 1}


def test_draw_frequencies_follow_the_probabilities():
    probs = impl.softmax(LOGITS, 1.5)
    rng = np.random.default_rng(0)
    counts = np.bincount([impl.sample(probs, u) for u in rng.random(20000)], minlength=len(probs))
    assert counts / 20000 == pytest.approx(probs, abs=0.015)
