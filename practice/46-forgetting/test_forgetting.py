"""Run with `pytest` (checks starter.py) or `PRACTICE_IMPL=solution pytest`."""

import importlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))
PAGE = json.loads((Path(__file__).parent / "expected.json").read_text())


def error(w, task):
    x, y = task
    return ((x @ w - y) ** 2).mean()


def tasks():
    """Two tasks that can both be solved by one set of weights. The old one only depends on weights 0 to 2."""
    random = np.random.default_rng(3)
    truth = np.array([1.0, -2.0, 0.5, 1.5, -1.0, 2.0])
    old_x = random.normal(size=(200, 6)) * [1, 1, 1, 0.05, 0.05, 0.05]
    new_x = random.normal(size=(4, 6))
    old, new = (old_x, old_x @ truth), (new_x, new_x @ truth)
    start = np.linalg.lstsq(old_x[:, :3], old[1], rcond=None)[0]
    return np.concatenate([start, np.zeros(3)]), old, new


def test_importance_by_hand():
    assert impl.importance(np.array([[1.0, -2.0, 0.0], [-1.0, 4.0, 0.0]])) == pytest.approx([1, 10, 0])


def test_importance_finds_what_the_old_task_uses():
    _, (x, _), _ = tasks()
    found = impl.importance(x)
    assert found.shape == (6,)
    assert found[:3].min() > 100 * found[3:].max()


def test_pull_by_hand():
    cost, gradient = impl.pull(np.array([3.0, 1.0]), np.array([1.0, 0.0]), np.array([0.5, 0.0]), 2.0)
    assert cost == pytest.approx(4)
    assert gradient == pytest.approx([4, 0])


def test_pull_matches_the_page():
    trained, start, matters = (np.array(PAGE[k]) for k in ("trained", "start", "matters"))
    assert impl.pull(trained, start, matters, PAGE["strength"])[0] == pytest.approx(PAGE["cost"])


def test_pull_gradient_is_the_slope_of_the_cost():
    random = np.random.default_rng(0)
    w, start, matters = random.normal(size=5), random.normal(size=5), random.random(5)
    _, gradient = impl.pull(w, start, matters, 1.7)
    for i in range(5):
        step = np.eye(5)[i] * 1e-6
        up, down = impl.pull(w + step, start, matters, 1.7)[0], impl.pull(w - step, start, matters, 1.7)[0]
        assert gradient[i] == pytest.approx((up - down) / 2e-6, abs=1e-5)


def test_finetune_learns_the_new_task_and_forgets_the_old():
    start, old, new = tasks()
    before = start.copy()
    w = impl.finetune(start, new)
    assert error(w, new) < 1e-4
    assert error(w, old) > 20 * error(start, old)
    assert (start == before).all()


def test_the_pull_ends_where_the_formula_says():
    # (w - 5)^2 pulls to 5, and 3 * (w - 1)^2 back to 1.
    w = impl.finetune(np.array([1.0]), (np.array([[1.0]]), np.array([5.0])), matters=np.array([1.0]), strength=3.0)
    assert w == pytest.approx([2.0])


def test_holding_what_matters_beats_holding_all_alike():
    start, old, new = tasks()
    matters = impl.importance(old[0])
    alike = np.full(6, matters.mean())
    by_use = impl.finetune(start, new, matters=matters, strength=0.3)
    same = impl.finetune(start, new, matters=alike, strength=0.3)
    assert error(by_use, new) < error(same, new) / 2
    assert error(by_use, old) < error(same, old) / 2


def test_replay_counts_both_means_equally():
    # One old example says 0, three new ones say 4. Each group has the same say, so the result is 2.
    new, old = (np.ones((3, 1)), np.full(3, 4.0)), (np.ones((1, 1)), np.zeros(1))
    assert impl.finetune(np.zeros(1), new, old=old) == pytest.approx([2.0])


def test_replay_protects():
    start, old, new = tasks()
    few = (old[0][:6], old[1][:6])
    w = impl.finetune(start, new, old=few, steps=6000)
    assert error(w, old) < error(impl.finetune(start, new), old) / 10
    assert error(w, new) < 0.05


def test_mix():
    a, b = np.array([1.0, 2.0]), np.array([3.0, -2.0])
    assert impl.mix(a, b, 0) == pytest.approx(a)
    assert impl.mix(a, b, 1) == pytest.approx(b)
    assert impl.mix(a, b, 0.25) == pytest.approx([1.5, 1.0])


def test_mix_matches_the_page():
    assert impl.mix(np.array(PAGE["start"]), np.array(PAGE["trained"]), PAGE["mix"]) == pytest.approx(PAGE["mixed"])


def test_keep_sample_keeps_short_streams():
    assert impl.keep_sample(iter("abc"), 5, np.random.default_rng(0)) == ["a", "b", "c"]


def test_keep_sample_gives_everyone_the_same_chance():
    random = np.random.default_rng(1)
    counts = np.zeros(10)
    for _ in range(5000):
        kept = impl.keep_sample(iter(range(10)), 3, random)
        assert len(set(kept)) == 3
        counts[kept] += 1
    assert counts / 5000 == pytest.approx(np.full(10, 0.3), abs=0.03)


def test_mean_forgetting_matches_the_page():
    assert impl.mean_forgetting(PAGE["table"]) == pytest.approx(PAGE["forgetting"])


def test_mean_forgetting_ignores_luck_before_learning():
    # Task 1 scored 0.9 before it was learned. That was not a skill.
    assert impl.mean_forgetting([[1, 0.9, 0], [1, 0.8, 0], [0.5, 0.8, 1]]) == pytest.approx(0.25)


def test_old_tasks_can_get_better():
    assert impl.mean_forgetting([[0.6, 0], [0.8, 1]]) == pytest.approx(-0.2)
