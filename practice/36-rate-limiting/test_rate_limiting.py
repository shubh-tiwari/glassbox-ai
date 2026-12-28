"""Run with `pytest` (checks starter.py) or `PRACTICE_IMPL=solution pytest`."""

import importlib
import json
import math
import os
import sys
import threading
from pathlib import Path

import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))
EXPECTED = json.loads((Path(__file__).parent / "expected.json").read_text())


def make(method, rate, burst, window=4):
    if method == "bucket":
        return impl.TokenBucket(rate, burst)
    return {"fixed": impl.FixedWindow, "sliding": impl.SlidingWindow}[method](rate * window, window)


@pytest.mark.parametrize("case", EXPECTED["runs"], ids=lambda c: c["method"])
def test_the_same_answers_as_on_the_page(case):
    gate = make(case["method"], case["rate"], case["burst"])
    for now, need, ok, wait in case["asks"]:
        got = gate.ask(now, need)
        assert bool(got[0]) == ok, f"at {now}"
        assert got[1] == pytest.approx(wait), f"at {now}"


@pytest.mark.parametrize("method", ["fixed", "sliding", "bucket"])
def test_too_large_never_fits_and_costs_nothing(method):
    gate = make(method, 2, 8)
    assert tuple(gate.ask(1, 9)) == (False, math.inf)
    assert gate.ask(1, 8)[0]


def test_twice_the_limit_passes_around_a_border():
    times = [3.9] * 20 + [4.0] * 20
    fixed, sliding = make("fixed", 2, 0), make("sliding", 2, 0)
    assert sum(fixed.ask(t)[0] for t in times) == 16
    assert sum(sliding.ask(t)[0] for t in times) == 8


def test_the_sliding_log_does_not_grow_forever():
    gate = make("sliding", 2, 0)
    for i in range(1000):
        gate.ask(i * 0.1)
    assert len(gate.log) <= 8


@pytest.mark.parametrize("case", EXPECTED["estimates"], ids=lambda c: f"{c['before']} and {c['now']}")
def test_sliding_estimate(case):
    assert impl.sliding_estimate(case["before"], case["now"], case["along"]) == pytest.approx(case["estimate"])


def test_waiting_exactly_as_told_is_enough():
    gate = impl.TokenBucket(rate=3, size=1)
    now = 0
    for _ in range(50):
        ok, wait = gate.ask(now)
        if not ok:
            now += wait
            assert gate.ask(now)[0]


def test_a_clock_that_runs_behind_gives_no_free_tokens():
    gate = impl.TokenBucket(rate=1, size=5)
    assert gate.ask(10, 5)[0]
    assert not gate.ask(8, 1)[0]
    assert not gate.ask(10.5, 1)[0]  # half a token since 10, not two and a half since 8
    assert gate.ask(11, 1)[0]


def test_many_threads_never_take_more_than_there_is():
    before = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        for _ in range(5):
            gate, passed = impl.TokenBucket(rate=1, size=100), []
            start = threading.Barrier(8)

            def work():
                start.wait()
                passed.extend(ok for ok, _ in (gate.ask(0) for _ in range(200)) if ok)

            threads = [threading.Thread(target=work) for _ in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            assert len(passed) == 100
    finally:
        sys.setswitchinterval(before)


def test_give_back():
    gate = impl.TokenBucket(rate=1, size=10)
    gate.ask(0, 10)
    gate.give_back(2, 3)  # 2 dripped in, 3 came back
    assert not gate.ask(2, 5.5)[0]
    assert gate.ask(2, 5)[0]
    gate.give_back(2, 99)
    assert not gate.ask(2, 10.5)[0] and gate.ask(2, 10)[0]


def test_budget_reserves_the_most_and_returns_the_rest():
    budget = impl.Budget(rate=100, size=1000)
    assert budget.begin("ana", 0, prompt=200, most=800)[0]
    ok, wait = budget.begin("ana", 0, prompt=100, most=100)
    assert not ok and wait == pytest.approx(2)
    budget.finish("ana", 1, most=800, written=300)  # 100 dripped in, 500 came back
    assert budget.begin("ana", 1, prompt=100, most=500)[0]
    assert not budget.begin("ana", 1, prompt=1, most=1)[0]


def test_every_user_has_a_budget_of_their_own():
    budget = impl.Budget(rate=1, size=100)
    assert budget.begin("script", 0, 50, 50)[0]
    assert not budget.begin("script", 0, 50, 50)[0]
    assert budget.begin("ana", 0, 50, 50)[0]


def test_the_client_waits_as_told_and_a_little_longer():
    seen = []

    def send(now):
        seen.append(now)
        return (True, 0) if len(seen) == 3 else (False, 2)

    assert impl.call(send, 10, spread=1, chance=lambda: 0.5) == (15, 3)
    assert seen == [10, 12.5, 15]


def test_the_client_gives_up():
    assert impl.call(lambda now: (False, 1), 0, tries=4, chance=lambda: 0) == (None, 4)
    assert impl.call(lambda now: (False, 20), 0, patience=30, chance=lambda: 0) == (None, 2)
    assert impl.call(lambda now: (False, math.inf), 0) == (None, 1)


def test_a_random_extra_saves_knocks():
    def knocks(spread):
        # Ten clients start together, and the earliest always goes next.
        numbers = iter([0.13, 0.87, 0.42, 0.66, 0.05, 0.95, 0.31, 0.74, 0.58, 0.22] * 100)
        gate, sent = impl.TokenBucket(rate=4, size=1), 0
        waiting = [0.0] * 10
        while waiting:
            waiting.sort()
            now = waiting.pop(0)
            sent += 1
            done, _ = impl.call(gate.ask, now, tries=1)
            if done is None:
                waiting.append(now + gate.ask(now)[1] + next(numbers) * spread)
        return sent

    assert knocks(2) < 0.75 * knocks(0)
