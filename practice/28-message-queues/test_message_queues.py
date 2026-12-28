"""Run with `pytest` (checks starter.py) or `PRACTICE_IMPL=solution pytest`."""

import importlib
import json
import math
import os
import random
from pathlib import Path

import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))
EXPECTED = json.loads((Path(__file__).parent / "expected.json").read_text())


def filled(*bodies, **options):
    queue = impl.Queue(**options)
    for body in bodies:
        queue.send(body, now=0)
    return queue


def test_oldest_first_and_each_only_once():
    queue = filled("a", "b")
    assert [queue.take(1)[1], queue.take(1)[1], queue.take(1)] == ["a", "b", None]


def test_a_confirmed_message_is_gone():
    queue = filled("a", hide=10)
    receipt, _, _ = queue.take(0)
    assert queue.confirm(receipt)
    assert queue.take(100) is None


def test_a_message_nobody_confirms_comes_back():
    queue = filled("a", hide=10)
    assert queue.take(0)[2] == 1
    assert queue.take(9.9) is None
    assert queue.take(10)[1:] == ("a", 2)


def test_an_old_receipt_is_worth_nothing():
    queue = filled("a", hide=10)
    slow, _, _ = queue.take(0)
    quick, _, _ = queue.take(10)
    assert not queue.confirm(slow)
    assert not queue.extend(slow, 11)
    assert not queue.give_back(slow, 11)
    assert queue.take(11) is None  # still hidden for the second worker
    assert queue.confirm(quick)


def test_a_worker_can_ask_for_more_time():
    queue = filled("a", hide=10)
    receipt, _, _ = queue.take(0)
    assert queue.extend(receipt, 8)
    assert queue.take(17) is None
    assert queue.take(18)[2] == 2


def test_given_back_with_a_pause():
    queue = filled("a", "b", hide=10)
    receipt, _, _ = queue.take(0)
    assert queue.give_back(receipt, 1, wait=5)
    assert queue.take(1)[1] == "b"
    assert queue.take(5.9) is None
    assert queue.take(6)[1] == "a"


def test_tried_too_often_is_set_aside_and_blocks_nobody():
    queue = filled("broken", "good", hide=10, max_tries=2)
    for _ in range(2):
        receipt, body, _ = queue.take(0)
        assert body == "broken"
        queue.give_back(receipt, 0)
    assert queue.take(0)[1] == "good"
    assert [m["body"] for m in queue.aside] == ["broken"]
    assert queue.take(9) is None


def test_pauses_double_up_to_a_limit():
    rng = random.Random(0)
    for tries, middle in [(1, 1), (2, 2), (4, 8), (7, 60), (50, 60)]:
        waits = [impl.pause(tries, rng) for _ in range(500)]
        assert middle * 0.5 <= min(waits) < middle * 0.6
        assert middle * 1.4 < max(waits) <= middle * 1.5


def test_the_same_key_is_charged_once():
    firm = impl.CardFirm()
    first = firm.charge("order-1", 20)
    assert firm.charge("order-1", 20) == first
    assert firm.charge("order-2", 5) != first
    assert firm.charges == [("order-1", 20), ("order-2", 5)]


def test_a_firm_that_is_down_charges_nobody_and_remembers_nothing():
    firm = impl.CardFirm()
    firm.up = False
    with pytest.raises(impl.WorkFailed):
        firm.charge("order-1", 20)
    firm.up = True
    firm.charge("order-1", 20)
    assert firm.charges == [("order-1", 20)]


def test_a_worker_does_the_work_then_confirms():
    queue, seen = filled("a"), []
    assert impl.work(queue, seen.append, 0, random.Random(0)) == "done"
    assert impl.work(queue, seen.append, 1000, random.Random(0)) == "nothing"
    assert seen == ["a"]


def test_a_failure_is_tried_again_after_a_pause():
    def fail(body):
        raise impl.WorkFailed(body)

    queue, rng = filled("a", hide=1000), random.Random(0)
    assert impl.work(queue, fail, 0, rng) == "failed"
    assert queue.take(0.4) is None
    assert queue.take(1.5)[2] == 2


def test_a_crash_after_the_charge_loses_nothing_and_charges_once():
    class Crash(Exception):
        pass

    queue, firm = filled("order-1", hide=10), impl.CardFirm()

    def charge_then_crash(body):
        firm.charge(body, 20)
        raise Crash

    with pytest.raises(Crash):
        impl.work(queue, charge_then_crash, 0, random.Random(0))
    assert impl.work(queue, lambda body: firm.charge(body, 20), 5, random.Random(0)) == "nothing"
    assert impl.work(queue, lambda body: firm.charge(body, 20), 10, random.Random(0)) == "done"
    assert firm.charges == [("order-1", 20)]


def test_good_orders_survive_an_outage_and_broken_ones_do_not_stay():
    queue, firm, rng = filled("order-1", "broken", "order-2", hide=30, max_tries=6), impl.CardFirm(), random.Random(3)

    def handle(body):
        if body == "broken":
            raise impl.WorkFailed(body)
        firm.charge(body, 20)

    for now in range(200):
        firm.up = now >= 8
        while impl.work(queue, handle, now, rng) != "nothing":
            pass
    assert sorted(key for key, _ in firm.charges) == ["order-1", "order-2"]
    assert [m["body"] for m in queue.aside] == ["broken"]
    assert queue.messages == []


@pytest.mark.parametrize("case", EXPECTED["drains"], ids=lambda c: c["name"])
def test_drain_seconds(case):
    got = impl.drain_seconds(case["per_second"], case["burst_per_second"], case["burst_seconds"], case["workers"], case["work"])
    assert got == pytest.approx(math.inf if case["seconds"] is None else case["seconds"])
