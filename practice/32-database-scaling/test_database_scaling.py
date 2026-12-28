"""Run with `pytest` (checks starter.py) or `PRACTICE_IMPL=solution pytest`."""

import importlib
import json
import math
import os
from pathlib import Path

import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))
EXPECTED = json.loads((Path(__file__).parent / "expected.json").read_text())
KEYS = [f"customer-{i}" for i in range(EXPECTED["keys"])]


# Part 1


def test_a_copy_answers_and_may_be_behind():
    group = impl.Group(copies=1)
    assert [group.write("cart", 1), group.write("cart", 2)] == [1, 2]
    group.catch_up(group.copies[0], most=1)
    assert group.read("cart") == 1


def test_your_own_change_is_never_missing():
    group = impl.Group(copies=2)
    first = group.write("cart", 1)
    second = group.write("cart", 2)
    group.catch_up(group.copies[1], most=1)
    assert group.read("cart", at_least=first) == 1, "the second copy is far enough"
    assert group.read("cart", at_least=second) == 2, "only the leader is far enough"


def test_a_missing_key_is_none():
    assert impl.Group().read("nothing") is None


def test_catching_up_twice_applies_nothing_twice():
    group = impl.Group(copies=1)
    group.write("a", 1)
    group.write("b", 2)
    for _ in range(3):
        group.catch_up(group.copies[0])
    assert group.copies[0].log == [("a", 1), ("b", 2)]


def test_waiting_for_a_copy():
    group = impl.Group(copies=2)
    group.write("a", 1, wait_for=1)
    assert [len(c.log) for c in group.copies] == [1, 0]


def test_the_copy_that_is_furthest_takes_over():
    group = impl.Group(copies=2)
    for i in range(4):
        group.write("n", i)
    group.catch_up(group.copies[0], most=1)
    group.catch_up(group.copies[1], most=3)
    best = group.copies[1]
    assert group.fail_over() == [("n", 3)]
    assert group.leader is best and len(group.copies) == 1
    assert group.write("n", 9) == 4, "the new leader goes on after its own last change"
    group.catch_up(group.copies[0])
    assert group.read("n") == 9


def test_nothing_is_lost_if_a_copy_had_it():
    group = impl.Group(copies=2)
    group.write("a", 1, wait_for=1)
    assert group.fail_over() == []
    assert group.leader.data == {"a": 1}


# Part 2


@pytest.mark.parametrize("case", EXPECTED["moves"], ids=lambda c: f"{c['from']} to {c['to']} shards")
def test_how_many_customers_move(case):
    before, after = case["from"], case["to"]
    assert impl.moved(KEYS, lambda k: impl.by_remainder(k, before), lambda k: impl.by_remainder(k, after)) == case["remainder"]
    assert impl.moved(KEYS, impl.Ring(before).find, impl.Ring(after).find) == case["ring"]


def test_the_ring_only_moves_keys_to_the_new_shard():
    ring = impl.Ring(4)
    before = {k: ring.find(k) for k in KEYS}
    ring.add(4)
    after = {k: ring.find(k) for k in KEYS}
    assert {after[k] for k in KEYS if after[k] != before[k]} == {4}


def test_the_ring_is_a_circle():
    ring = impl.Ring(3, points=1)
    first, last = ring.places[0], ring.places[-1]
    beyond = next(f"x{i}" for i in range(10_000) if impl.place(f"x{i}") > last[0])
    assert ring.find(beyond) == first[1]


def test_a_key_exactly_on_a_place_belongs_to_it():
    ring = impl.Ring(5)
    assert all(ring.find(f"shard-{s}/{i}") == s for s in range(5) for i in range(100))


# Part 3


def test_newest_of_all_shards():
    shards = [[(1, "a"), (5, "b")], [], [(2, "c"), (3, "d"), (9, "e")]]
    assert impl.newest(shards, 3) == [(9, "e"), (5, "b"), (3, "d")]
    assert impl.newest(shards, 99)[-1] == (1, "a")
    assert impl.newest(shards, 0) == []


def test_only_the_end_of_each_shard_is_read():
    class Shard(list):
        taken = 0

        def __getitem__(self, i):
            part = super().__getitem__(i)
            self.taken += len(part) if isinstance(i, slice) else 1
            return part

        def __iter__(self):
            raise AssertionError("do not go through a whole shard, take a slice of its end")

    shard = Shard((t, "x") for t in range(1000))
    assert [t for t, _ in impl.newest([shard], 3)] == [999, 998, 997]
    assert shard.taken <= 3


# Part 4


@pytest.mark.parametrize("case", EXPECTED["loads"], ids=lambda c: c["name"])
def test_load_on_paper(case):
    given = [case[k] for k in ("reads", "writes", "shards")]
    times = [case[k] for k in ("read_time", "write_time")]
    assert impl.machine_load(*given, case["copies"], *times, case["ask_all"]) == pytest.approx(case["load"])
    needed = math.inf if case["needed"] is None else case["needed"]
    assert impl.copies_needed(*given, *times, 0.7, case["ask_all"]) == needed
