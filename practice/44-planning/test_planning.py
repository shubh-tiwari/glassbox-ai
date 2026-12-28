"""Run with `pytest` (checks starter.py) or `PRACTICE_IMPL=solution pytest`."""

import importlib
import json
import os
from pathlib import Path

import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))
DAYS = json.loads((Path(__file__).parent / "expected.json").read_text())["days"]


def streets_of(roads):
    streets = {}
    for a, b in roads:
        streets.setdefault(a, set()).add(b)
        streets.setdefault(b, set()).add(a)
    return streets


# 0 - 1 - 2 - 3 in a row, and a longer way round from 1 to 3 over 4, 5 and 6.
ROW = streets_of([(0, 1), (1, 2), (2, 3), (1, 4), (4, 5), (5, 6), (3, 6)])


def day_of(case):
    needs = {case["stops"][i]: case["stops"][i - 1] for i in range(1, len(case["stops"]), 2)}
    return streets_of(case["roads"]), needs, {tuple(r) for r in case["closed"]}


def test_distances():
    assert impl.distances(ROW, 0) == {0: 0, 1: 1, 2: 2, 3: 3, 4: 2, 5: 3, 6: 4}
    assert impl.distances(ROW, 3, {(2, 3)}) == {3: 0, 6: 1, 5: 2, 4: 3, 1: 4, 0: 5, 2: 5}
    assert impl.distances(ROW, 0, {(0, 1)}) == {0: 0}


def test_best_order_looks_ahead():
    line = streets_of([(i, i + 1) for i in range(9)])
    # From 4, the nearest stop is 3. But then it is better to clear one side first.
    steps, order = impl.best_order(line, 4, 4, [3, 9, 0], {})
    assert steps == 18
    assert order in ([3, 0, 9], [9, 3, 0], [9, 0, 3], [0, 3, 9])


def test_best_order_respects_what_is_needed_first():
    line = streets_of([(i, i + 1) for i in range(6)])
    assert impl.best_order(line, 0, 0, [2, 5], {2: 5}) == (10, [5, 2])
    assert impl.best_order(line, 0, 6, [2], {2: 5}) == (6, [2])  # 5 is not in the list, so it is done already
    assert impl.best_order(line, 1, 4, [], {}) == (3, [])


@pytest.mark.parametrize("case", DAYS, ids=lambda c: f"town {c['seed']}")
def test_best_order_is_as_short_as_on_the_page(case):
    streets, needs, closed = day_of(case)
    assert impl.best_order(streets, case["home"], case["home"], case["stops"], needs, closed)[0] == case["best"]


def test_run_without_surprises_makes_one_plan():
    day = impl.run(ROW, 0, [3, 2], {}, set())
    assert sorted(day.pop("visited")) == [2, 3]
    assert day == {"walked": 6, "plans": 1, "learned": set()}


def test_run_thinks_again_in_front_of_a_closed_road():
    day = impl.run(ROW, 0, [3], {}, {(2, 3)})
    # 0, 1, 2, closed. Back to 1, 4, 5, 6, 3. Home the same way: 6, 5, 4, 1, 0.
    assert day == {"walked": 12, "plans": 2, "visited": [3], "learned": {(2, 3)}}


def test_run_with_notes_goes_the_right_way_at_once():
    day = impl.run(ROW, 0, [3], {}, {(2, 3)}, known={(2, 3)})
    assert day == {"walked": 10, "plans": 1, "visited": [3], "learned": set()}


def test_a_surprise_on_the_way_home_needs_no_new_plan():
    # Out over 0, 1, 2, 3. The short way home from 3 over 9 is closed, so it goes back the way it came.
    streets = streets_of([(0, 1), (1, 2), (2, 3), (3, 9), (0, 9)])
    day = impl.run(streets, 0, [1, 3], {3: 1}, {(3, 9)})
    assert day == {"walked": 6, "plans": 1, "visited": [1, 3], "learned": {(3, 9)}}


@pytest.mark.parametrize("case", DAYS, ids=lambda c: f"town {c['seed']}")
def test_run_does_everything_and_never_beats_the_best(case):
    streets, needs, closed = day_of(case)
    day = impl.run(streets, case["home"], case["stops"], needs, closed)
    assert sorted(day["visited"]) == sorted(case["stops"])
    assert all(day["visited"].index(first) < day["visited"].index(then) for then, first in needs.items())
    assert day["learned"] <= closed
    assert case["best"] <= day["walked"] <= 2 * case["best"]
    assert 1 <= day["plans"] <= 1 + len(day["learned"])
    # Whoever knows everything needs one plan and walks the best route.
    wise = impl.run(streets, case["home"], case["stops"], needs, closed, known=closed)
    assert (wise["walked"], wise["plans"], wise["learned"]) == (case["best"], 1, set())


def test_run_leaves_its_arguments_alone():
    stops, known = [3, 2], {(1, 4)}
    impl.run(ROW, 0, stops, {}, {(2, 3), (1, 4)} - {(2, 3)}, known)
    assert (stops, known) == ([3, 2], {(1, 4)})


def test_attempt():
    seen = []

    def work(problems):
        seen.append(problems)
        return len(problems)

    check = lambda n: None if n == 2 else f"{n} is too small"  # noqa: E731
    assert impl.attempt(work, check, 5) == (2, True, 3)
    assert seen == [[], ["0 is too small"], ["0 is too small", "1 is too small"]]


def test_attempt_admits_failure():
    assert impl.attempt(lambda _: "x", lambda _: "wrong", 3) == ("x", False, 3)


def test_attempt_keeps_its_own_list():
    def work(problems):
        n = len(problems)
        problems.clear()
        return n

    assert impl.attempt(work, lambda n: None if n == 3 else "again", 9) == (3, True, 4)


def test_reflect():
    notes = {(1, 2): 1, (3, 4): 4, (5, 6): 3}
    new = impl.reflect(notes, {(7, 8), (3, 4)}, {(5, 6)}, today=5, keep=3)
    assert new == {(3, 4): 5, (7, 8): 5}
    assert notes == {(1, 2): 1, (3, 4): 4, (5, 6): 3}
    assert impl.reflect({(1, 2): 2}, set(), set(), today=5, keep=3) == {(1, 2): 2}


def test_chance_without_mistake():
    assert impl.chance_without_mistake(20, 0.95) == pytest.approx(0.3585, abs=1e-4)
    assert impl.chance_without_mistake(20, 0.95, 0.9) == pytest.approx(0.9046, abs=1e-4)
    assert impl.chance_without_mistake(50, 0.9, 1) == 1
