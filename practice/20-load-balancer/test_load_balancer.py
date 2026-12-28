"""Run with `pytest` (checks starter.py) or `PRACTICE_IMPL=solution pytest`."""

import importlib
import json
import os
import random
from pathlib import Path

import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))
EXPECTED = json.loads((Path(__file__).parent / "expected.json").read_text())


def test_least_picks_the_emptiest_allowed_server():
    assert impl.pick_least([5, 0, 2, 2], [0, 1, 2, 3]) == 1
    assert impl.pick_least([5, 0, 2, 2], [0, 2, 3]) == 2


def test_two_choices_never_takes_the_busiest():
    rng = random.Random(0)
    picks = {impl.pick_two([9, 1, 1, 1], [0, 1, 2, 3], rng) for _ in range(200)}
    assert picks == {1, 2, 3}


def test_two_choices_works_with_one_server_left():
    assert impl.pick_two([4, 4], [1], random.Random(0)) == 1


def test_two_choices_spreads_far_better_than_one():
    def fullest(pick):
        loads = [0] * 100
        for _ in range(10_000):
            loads[pick(loads)] += 1
        return max(loads)

    rng, everyone = random.Random(1), list(range(100))
    assert fullest(lambda loads: rng.choice(everyone)) > 115  # the average is 100
    assert fullest(lambda loads: impl.pick_two(loads, everyone, rng)) <= 106


def test_old_news_makes_everyone_run_to_the_same_server():
    report, everyone, rng = [3, 1, 2, 2], [0, 1, 2, 3], random.Random(2)
    assert {impl.pick_least(report, everyone) for _ in range(100)} == {1}
    picks = [impl.pick_two(report, everyone, rng) for _ in range(300)]
    assert 100 < picks.count(1) < 200  # popular, but not swamped


def test_one_bad_probe_is_forgiven():
    checker = impl.HealthChecker(3)
    for ok in [False, True, False, True]:
        checker.report(1, ok)
    assert checker.allowed() == [0, 1, 2]


def test_two_in_a_row_take_a_server_out_and_two_bring_it_back():
    checker = impl.HealthChecker(3)
    checker.report(1, False)
    checker.report(1, False)
    assert checker.allowed() == [0, 2]
    checker.report(1, True)
    assert checker.allowed() == [0, 2]
    checker.report(1, True)
    assert checker.allowed() == [0, 1, 2]


def test_if_all_look_dead_use_them_all():
    checker = impl.HealthChecker(2, needed=1)
    checker.report(0, False)
    checker.report(1, False)
    assert checker.allowed() == [0, 1]


def test_the_budget_starts_full_and_runs_out():
    budget = impl.RetryBudget(share=0.5, reserve=2)
    assert [budget.spend() for _ in range(3)] == [True, True, False]
    budget.earn()
    assert not budget.spend()
    budget.earn()
    assert budget.spend()


def test_the_budget_never_passes_its_reserve():
    budget = impl.RetryBudget(share=1, reserve=2)
    for _ in range(50):
        budget.earn()
    assert [budget.spend() for _ in range(3)] == [True, True, False]


def failing(*bad):
    sent = []

    def send(server):
        sent.append(server)
        if server in bad:
            raise impl.ServerError(f"server {server}")
        return f"answer from {server}"

    return send, sent


def test_a_retry_goes_to_another_server():
    send, sent = failing(0)
    assert impl.call(send, min, [0, 1, 2], retries=1, budget=impl.RetryBudget()) == "answer from 1"
    assert sent == [0, 1]


def test_no_retry_means_no_retry():
    send, sent = failing(0)
    with pytest.raises(impl.ServerError):
        impl.call(send, min, [0, 1, 2], retries=0, budget=impl.RetryBudget())
    assert sent == [0]


def test_when_all_have_failed_start_again():
    send, sent = failing(0, 1)
    with pytest.raises(impl.ServerError):
        impl.call(send, min, [0, 1], retries=3, budget=impl.RetryBudget())
    assert sent[:2] == [0, 1] and len(sent) == 4


def test_an_outage_does_not_multiply_the_traffic():
    def attempts(budget):
        send, sent = failing(0, 1, 2)
        for _ in range(1000):
            with pytest.raises(impl.ServerError):
                impl.call(send, min, [0, 1, 2], retries=3, budget=budget)
        return len(sent)

    assert attempts(impl.RetryBudget(share=1, reserve=1e9)) == 4000  # no real limit
    assert 1100 <= attempts(impl.RetryBudget(share=0.1, reserve=10)) <= 1111


@pytest.mark.parametrize("case", EXPECTED["sizes"], ids=lambda c: c["name"])
def test_servers_needed(case):
    got = impl.servers_needed(case["per_second"], case["seconds"], case["slots"], case["target"], case["spare"])
    assert got == case["servers"]
