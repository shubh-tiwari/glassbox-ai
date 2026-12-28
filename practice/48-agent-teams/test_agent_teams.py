"""Run with `pytest` (checks starter.py) or `PRACTICE_IMPL=solution pytest`."""

import importlib
import json
import os
import threading
import time
from pathlib import Path

import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))
EXPECTED = json.loads((Path(__file__).parent / "expected.json").read_text())

# Two chapters with three steps each: 0, 1, 2 and 3, 4, 5.
CHAPTERS = [[], [0], [1], [], [3], [4]]


@pytest.mark.parametrize("case", EXPECTED["jobs"], ids=lambda c: f"{c['kind']} {c['seed']}")
def test_longest_chain_as_on_the_page(case):
    assert impl.longest_chain(case["seconds"], case["needs"]) == case["chain"]


def test_longest_chain():
    assert impl.longest_chain([5, 9, 2], [[], [], []]) == 9
    assert impl.longest_chain([1, 2, 3, 4], [[], [0], [0], [1, 2]]) == 8


@pytest.mark.parametrize("case", EXPECTED["shares"], ids=lambda c: f"{c['workers']} workers")
def test_share_out_as_on_the_page(case):
    assert impl.share_out(list(range(8)), case["workers"]) == case["topics"]


def test_share_out_leaves_nothing_out():
    for workers in range(1, 12):
        runs = impl.share_out(list("abcdefghij"), workers)
        assert len(runs) == workers
        assert sum(runs, []) == list("abcdefghij")
        assert max(map(len, runs)) - min(map(len, runs)) <= 1


def test_schedule_by_chapter_has_no_waiting():
    assert impl.schedule([10] * 6, CHAPTERS, [0, 0, 0, 1, 1, 1], handoff=5) == [0, 10, 20, 0, 10, 20]


def test_schedule_by_step_waits_for_every_handoff():
    # Worker 0 finds, worker 1 checks, worker 2 writes.
    assert impl.schedule([10] * 6, CHAPTERS, [0, 1, 2, 0, 1, 2], handoff=5) == [0, 15, 30, 10, 25, 40]


def test_schedule_with_a_chain_gains_nothing():
    chain = [[], [0], [1], [2]]
    assert impl.schedule([10, 20, 30, 40], chain, [0, 0, 0, 0], handoff=3) == [0, 10, 30, 60]
    assert impl.schedule([10, 20, 30, 40], chain, [0, 1, 0, 1], handoff=3) == [0, 13, 36, 69]


def test_schedule_never_beats_the_longest_chain():
    for case in EXPECTED["jobs"]:
        for workers in (1, 2, 4, 24):
            owner = [p * workers // 24 for p in range(24)]
            starts = impl.schedule(case["seconds"], case["needs"], owner, handoff=0)
            end = max(s + t for s, t in zip(starts, case["seconds"]))
            assert case["chain"] <= end <= sum(case["seconds"])


@pytest.mark.parametrize("case", EXPECTED["tokens"], ids=lambda c: f"{c['workers']} workers")
def test_team_tokens_as_on_the_page(case):
    assert impl.team_tokens(case["workers"], 24) == case["tokens"]


def test_team_tokens_with_other_sizes():
    assert impl.team_tokens(0, 2, setup=1, plan=10, brief=100, part=1000, summary=7, final=5) == 2006
    assert impl.team_tokens(3, 2, setup=1, plan=10, brief=100, part=1000, summary=7, final=5) == 2006 + 3 + 10 + 600 + 28


def test_best_team():
    assert impl.best_team(2160, 15, 50) == 12
    assert impl.best_team(2160, 15, 8) == 8
    assert impl.best_team(2, 1, 9) == 1  # one and two workers both need 3


def test_run_team_keeps_the_order():
    def work(brief):
        time.sleep(0.03 if brief == "slow" else 0)
        return brief.upper()

    assert impl.run_team(["slow", "a", "b"], work, 3) == [("ok", "SLOW"), ("ok", "A"), ("ok", "B")]


def test_run_team_runs_side_by_side():
    meet = threading.Barrier(4, timeout=2)
    # Nobody gets past the barrier until all four are there.
    results = impl.run_team([1, 2, 3, 4], lambda n: (meet.wait(), n)[1], 4)
    assert results == [("ok", 1), ("ok", 2), ("ok", 3), ("ok", 4)]


def test_run_team_respects_the_limit():
    lock, now, most = threading.Lock(), [0], [0]

    def work(_):
        with lock:
            now[0] += 1
            most[0] = max(most[0], now[0])
        time.sleep(0.01)
        with lock:
            now[0] -= 1

    impl.run_team(range(8), work, 2)
    assert most[0] <= 2


def test_run_team_survives_a_failure():
    def work(n):
        if n == 2:
            raise ValueError("no access")
        return n * 10

    assert impl.run_team([1, 2, 3], work, 2) == [("ok", 10), ("failed", "no access"), ("ok", 30)]


def test_review():
    reports = [{"price": 5, "size": "L"}, {"size": "L", "colour": "red", "weather": "sunny"}, {"colour": "blue"}]
    assert impl.review(["size", "price", "colour", "weight", "age"], reports) == {"missing": ["age", "weight"], "doubled": ["size"], "conflict": ["colour"]}


def test_review_when_all_is_well():
    assert impl.review(["a", "b"], [{"a": None}, {"b": 0}]) == {"missing": [], "doubled": [], "conflict": []}
