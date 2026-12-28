"""Run with `pytest` (checks starter.py) or `PRACTICE_IMPL=solution pytest`."""

import importlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))
EXPECTED = json.loads((Path(__file__).parent / "expected.json").read_text())
SCORES = np.array(EXPECTED["scores"], dtype=float)
EYE = np.eye(SCORES.shape[1])  # with R = identity, the tokens are their own scores


@pytest.mark.parametrize("case", EXPECTED["routes"], ids=lambda c: f"{c['active']} per token")
def test_route(case):
    chosen, weights = impl.route(SCORES, EYE, case["active"])
    np.testing.assert_array_equal(chosen, case["chosen"])
    np.testing.assert_allclose(weights, case["weights"], atol=1e-9)


def test_the_bonus_changes_the_choice_but_not_the_weights():
    x = np.array([[2.0, 1.0, 0.0]])
    chosen, weights = impl.route(x, np.eye(3), 2, bonus=np.array([0.0, 0.0, 5.0]))
    assert chosen.tolist() == [[2, 0]]
    np.testing.assert_allclose(weights, [[1 / (1 + np.e**2), np.e**2 / (1 + np.e**2)]])


@pytest.mark.parametrize("case", EXPECTED["rooms"], ids=lambda c: f"{c['tokens']} tokens, {c['factor']}x")
def test_room_for(case):
    assert impl.room_for(case["tokens"], case["active"], case["experts"], case["factor"]) == case["room"]


def test_admit():
    case = EXPECTED["admit"]
    kept = impl.admit(np.array(case["chosen"]), case["experts"], case["room"])
    assert np.asarray(kept).tolist() == case["kept"]


def times(factor, calls=None):
    def expert(x):
        if calls is not None:
            calls.append(len(x))
        return factor * x

    return expert


def test_moe_adds_weighted_answers():
    x = np.array([[1.0, 0.0], [0.0, 3.0]])
    out = impl.moe(x, np.eye(2), [times(10), times(20)], active=2, room=99)
    odds = [np.e / (np.e + 1), np.e**3 / (np.e**3 + 1)]
    np.testing.assert_allclose(out[0], (10 * odds[0] + 20 * (1 - odds[0])) * x[0])
    np.testing.assert_allclose(out[1], (10 * (1 - odds[1]) + 20 * odds[1]) * x[1])


def test_moe_runs_each_expert_once_and_idle_ones_never():
    calls = [[], [], []]
    x = np.array([[1.0, 0, 0], [2.0, 0, 0], [0, 0, 1.0]])
    impl.moe(x, np.eye(3), [times(1, c) for c in calls], active=1, room=99)
    assert calls == [[2], [], [1]]


def test_a_token_without_a_place_gets_nothing():
    x = np.array([[1.0, 0.0], [2.0, 0.0], [0.0, 1.0]])
    out = impl.moe(x, np.eye(2), [times(5), times(7)], active=1, room=1)
    np.testing.assert_allclose(out, [[5, 0], [0, 0], [0, 7]])


def test_extra_loss():
    scores = np.zeros((8, 4))
    assert impl.extra_loss(scores, np.arange(8).reshape(8, 1) % 4) == pytest.approx(1)
    scores[:, 0] = 9.0  # everyone loves expert 0
    assert impl.extra_loss(scores, np.zeros((8, 1), dtype=int)) == pytest.approx(4, abs=0.01)


def test_nudge_moves_each_bonus_by_the_rate():
    bonus = np.zeros(4)
    new = impl.nudge(bonus, np.array([[0], [0], [0], [1]]), 0.1)
    np.testing.assert_allclose(new, [-0.1, 0, 0.1, 0.1])
    np.testing.assert_array_equal(bonus, np.zeros(4))


def test_nudging_brings_every_expert_back_to_work():
    rng = np.random.default_rng(0)
    x, R = rng.normal(size=(512, 6)), rng.normal(size=(6, 8)) * 0.5
    x = np.hstack([x, np.ones((512, 1))])
    R = np.vstack([R, [3, 0, 0, 0, 0, 0, 0, -3]])  # one favourite, one nobody likes
    bonus = np.zeros(8)

    def busiest():
        chosen, _ = impl.route(x, R, 2, bonus)
        load = np.bincount(chosen.ravel(), minlength=8)
        return load.max() / load.mean(), load.min()

    before, idle = busiest()
    for _ in range(300):
        bonus = impl.nudge(bonus, impl.route(x, R, 2, bonus)[0], 0.02)
    after, least = busiest()
    assert before > 2 and idle < 20
    assert after < 1.15 and least > 100
