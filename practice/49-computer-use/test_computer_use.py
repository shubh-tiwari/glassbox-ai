"""Run with `pytest` (checks starter.py) or `PRACTICE_IMPL=solution pytest`."""

import importlib
import json
import os
from pathlib import Path

import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))
EXPECTED = json.loads((Path(__file__).parent / "expected.json").read_text())
SCREEN = (1280, 720)


def test_to_screen():
    assert impl.to_screen((0, 0), SCREEN, SCREEN) == pytest.approx((0.5, 0.5))
    assert impl.to_screen((99, 49), (640, 360), SCREEN) == pytest.approx((199, 99))
    assert impl.to_screen((100, 100), (1000, 500), (2000, 2000)) == pytest.approx((201, 402))


@pytest.mark.parametrize("case", EXPECTED["chances"], ids=lambda c: f"{c['w']}x{c['h']} off by {c['error']:.1f}")
def test_hit_chance_matches_the_page(case):
    assert impl.hit_chance((700, 80, case["w"], case["h"]), case["error"]) == pytest.approx(case["chance"], abs=1e-9)


def test_close_up_puts_the_target_in_the_middle():
    assert impl.close_up((632, 352, 16, 16), SCREEN, 4) == pytest.approx((480, 270, 320, 180))


def test_close_up_stays_on_the_screen():
    assert impl.close_up((0, 0, 16, 16), SCREEN, 4) == pytest.approx((0, 0, 320, 180))
    assert impl.close_up((1264, 300, 16, 20), SCREEN, 2) == pytest.approx((640, 130, 640, 360))
    assert impl.close_up((600, 700, 80, 20), SCREEN, 2) == pytest.approx((320, 360, 640, 360))


@pytest.mark.parametrize("case", EXPECTED["clicks"], ids=lambda c: f"{c['x']},{c['y']}")
def test_element_at_matches_the_page(case):
    elements = [(e["id"], (e["x"], e["y"], e["w"], e["h"])) for e in EXPECTED["elements"]]
    assert impl.element_at(elements, case["x"], case["y"]) == case["hit"]


def test_element_at_edges():
    elements = [("a", (10, 10, 20, 20)), ("b", (30, 10, 20, 20))]
    assert impl.element_at(elements, 10, 10) == "a"
    assert impl.element_at(elements, 30, 29) == "b"
    assert impl.element_at(elements, 30, 30) is None


class Clock:
    """A screen that changes at given times, and a sleep that only moves the clock."""

    def __init__(self, *changes):
        self.pauses, self.every, self.changes = 0, 0, changes

    @property
    def now(self):
        return round(self.pauses * self.every, 6)

    def sleep(self, seconds):
        self.every = seconds
        self.pauses += 1

    def picture(self):
        return sum(c <= self.now for c in self.changes)


@pytest.mark.parametrize("changes, stop", [((), 0.5), ((0.3,), 0.8), ((0.3, 0.7, 1.2), 1.7), ((0.3, 0.9), 0.8)])
def test_wait_until_still(changes, stop):
    clock = Clock(*changes)
    assert impl.wait_until_still(clock.picture, clock.sleep, 0.5, 10) is True
    assert clock.now == pytest.approx(stop)


def test_wait_gives_up():
    clock = Clock(*[i / 10 for i in range(1000)])
    assert impl.wait_until_still(clock.picture, clock.sleep, 0.5, 3) is False
    assert clock.now == pytest.approx(3)


def test_run_repeats_until_it_works():
    # The box needs a second click, since the first one misses.
    state = {"clicks": 0, "sent": False}

    def act(action):
        if action == "tick":
            state["clicks"] += 1
        else:
            state["sent"] = True

    look = lambda: (state["clicks"] >= 2, state["sent"])  # noqa: E731
    decide = lambda seen: None if seen[1] else "send" if seen[0] else "tick"  # noqa: E731
    assert impl.run(look, decide, act) == ("done", ["tick", "tick", "send"])


def test_run_notices_that_it_is_stuck():
    assert impl.run(lambda: "form", lambda _: "tick", lambda _: None) == ("stuck", ["tick"] * 3)


def test_the_same_action_is_fine_if_the_screen_changes():
    page = [0]
    act = lambda _: page.__setitem__(0, page[0] + 1)  # noqa: E731
    assert impl.run(lambda: page[0], lambda seen: None if seen == 9 else "scroll", act) == ("done", ["scroll"] * 9)


def test_run_has_a_limit():
    page = [0]
    act = lambda _: page.__setitem__(0, page[0] + 1)  # noqa: E731
    assert impl.run(lambda: page[0], lambda _: "scroll", act, limit=7) == ("limit", ["scroll"] * 7)
    page[0] = 0
    assert impl.run(lambda: page[0], lambda seen: None if seen == 7 else "scroll", act, limit=7)[0] == "done"


def test_nothing_to_do():
    assert impl.run(lambda: "sent", lambda _: None, lambda _: 1 / 0) == ("done", [])


def test_picture_tokens_sent():
    assert impl.picture_tokens_sent(40, 1000) == 820_000
    assert impl.picture_tokens_sent(40, 1000, keep=3) == 117_000
    assert impl.picture_tokens_sent(2, 500, keep=3) == 1500
