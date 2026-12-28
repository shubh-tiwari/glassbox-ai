"""Run with `pytest` (checks starter.py) or `PRACTICE_IMPL=solution pytest`."""

import importlib
import json
import math
import os
from pathlib import Path

import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))
EXPECTED = json.loads((Path(__file__).parent / "expected.json").read_text())
Q = [0.3, -1.2, 0.8, 0.5, -0.4, 0.9, 1.1, 0.2]
K = [1.0, 0.4, -0.6, 0.7, 0.5, -0.3, 0.2, 1.3]


@pytest.mark.parametrize("case", EXPECTED["speeds"], ids=lambda c: f"dim {c['dim']}, base {c['base']}")
def test_speeds(case):
    assert impl.speeds(case["dim"], case["base"]) == pytest.approx(case["speeds"])


def test_position_zero_changes_nothing():
    assert impl.turn(Q, 0, impl.speeds(8)) == pytest.approx(Q)


def test_a_quarter_turn():
    assert impl.turn([1, 0, 0, 2], 1, [math.pi / 2, math.pi / 2]) == pytest.approx([0, 1, -2, 0])


def test_turning_keeps_every_pair_as_long_as_it_was():
    turned = impl.turn(Q, 37, impl.speeds(8))
    for i in range(0, 8, 2):
        assert math.hypot(turned[i], turned[i + 1]) == pytest.approx(math.hypot(Q[i], Q[i + 1]))


@pytest.mark.parametrize("case", EXPECTED["same_word"], ids=lambda c: f"{c['distance']} apart")
def test_score_of_the_same_word(case):
    word = [1, 0] * 8
    got = impl.score(word, case["distance"], word, 0, impl.speeds(16)) / 8
    assert got == pytest.approx(case["score"])


def test_only_the_distance_counts():
    w = impl.speeds(8)
    here = impl.score(Q, 9, K, 4, w)
    assert impl.score(Q, 1009, K, 1004, w) == pytest.approx(here)
    assert impl.score(Q, 10, K, 4, w) != pytest.approx(here)


def test_order_matters():
    w = impl.speeds(8)
    assert impl.score(Q, 5, K, 3, w) != pytest.approx(impl.score(Q, 3, K, 5, w))


def test_the_cache_gives_the_same_scores_as_doing_it_all_at_once():
    w = impl.speeds(8)
    keys = [[x + i for x in K] for i in range(6)]
    cache = impl.KeyCache(w)
    cache.add(keys[:4])  # the prompt
    for key in keys[4:]:  # then one token at a time
        cache.add([key])
    assert cache.scores(Q) == pytest.approx([impl.score(Q, 5, key, i, w) for i, key in enumerate(keys)])


@pytest.mark.parametrize("case", EXPECTED["stretch"], ids=lambda c: c["name"])
def test_stretch(case):
    got = impl.stretch(impl.speeds(case["dim"], case["base"]), case["trained"], case["factor"])
    assert got == pytest.approx(case["speeds"])


def test_after_stretching_no_angle_is_new():
    before = impl.speeds(16)
    for old, new in zip(before, impl.stretch(before, 2048, 4)):
        assert old * 2048 >= 2 * math.pi or new * 8192 == pytest.approx(old * 2048)
