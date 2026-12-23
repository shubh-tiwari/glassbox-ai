"""Run with `pytest` (checks starter.py) or `PRACTICE_IMPL=solution pytest`."""

import importlib
import os
import random

import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))


def test_agreement_by_hand():
    accuracy, kappa = impl.judge_agreement([True, True, False, False], [True, False, False, False])
    assert accuracy == 0.75
    assert kappa == pytest.approx(0.5)


def test_a_judge_that_always_says_yes_has_no_skill():
    accuracy, kappa = impl.judge_agreement([True] * 10, [True] * 9 + [False])
    assert accuracy == 0.9
    assert kappa == pytest.approx(0)
    assert impl.judge_agreement([True] * 3, [True] * 3) == (1.0, 0.0)


def test_corrected_rate_undoes_the_judge():
    for true in (0.0, 0.3, 0.8, 1.0):
        measured = true * 0.95 + (1 - true) * 0.2
        assert impl.corrected_rate(measured, 0.95, 0.8) == pytest.approx(true)


def test_corrected_rate_stays_a_share():
    assert impl.corrected_rate(0.99, 0.9, 0.9) == 1.0
    assert impl.corrected_rate(0.01, 0.9, 0.9) == 0.0


def test_paired_comparison_counts_only_differences():
    old = {"a": True, "b": True, "c": False, "d": False, "e": False, "f": False}
    new = {"a": True, "b": False, "c": True, "d": True, "e": True, "f": False}
    assert impl.paired_z(old, new) == pytest.approx(1.0)
    assert impl.paired_z(new, old) == pytest.approx(-1.0)
    assert impl.paired_z(old, old) == 0.0


def test_gate_ships_and_blocks():
    old = {f"t{i}": True for i in range(20)}
    worse = {t: i >= 9 for i, t in enumerate(old)}
    assert impl.gate(old, old, [], -1.645) == (True, "ok")
    assert impl.gate(old, worse, [], -1.645) == (False, "worse")


def test_must_pass_tasks_beat_a_better_score():
    old = {f"t{i}": False for i in range(50)} | {"no refunds over $500": True, "no private data": True}
    new = {t: True for t in old} | {"no refunds over $500": False, "no private data": False}
    assert impl.paired_z(old, new) > 5
    assert impl.gate(old, new, ["no refunds over $500", "no private data"], -1.645) == (
        False,
        "must-pass: no private data, no refunds over $500",
    )


def test_canary_is_stable_and_the_right_size():
    users = [f"user-{i}" for i in range(20_000)]
    first = {u for u in users if impl.in_canary(u, "v42", 0.05)}
    assert first == {u for u in users if impl.in_canary(u, "v42", 0.05)}
    assert 0.04 < len(first) / len(users) < 0.06


def test_canary_grows_without_dropping_anyone_and_changes_between_releases():
    users = [f"user-{i}" for i in range(5_000)]
    small = {u for u in users if impl.in_canary(u, "v42", 0.05)}
    assert small <= {u for u in users if impl.in_canary(u, "v42", 0.25)}
    other = {u for u in users if impl.in_canary(u, "v43", 0.05)}
    assert len(small & other) < len(small) / 2


def test_monitor_waits_for_a_full_window():
    monitor = impl.Monitor(expected=0.8, window=100, limit=3)
    assert [monitor.add(False) for _ in range(100)] == [False] * 99 + [True]


def test_monitor_notices_a_drop_but_not_noise():
    rng = random.Random(1)
    monitor = impl.Monitor(expected=0.8, window=400, limit=4)
    assert not any(monitor.add(rng.random() < 0.8) for _ in range(5_000))
    assert any(monitor.add(rng.random() < 0.6) for _ in range(1_000))


def test_failures_become_tasks():
    tasks = ["Where is my order?"]
    failures = ["Cancel my plan", "where is  my order?", "Change the date", "change the date", "Pay by invoice"]
    assert impl.add_failures(tasks, failures, 2) == ["Where is my order?", "Change the date", "Cancel my plan"]
    assert tasks == ["Where is my order?"]
