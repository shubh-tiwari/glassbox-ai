"""Run with `pytest` (checks starter.py) or `PRACTICE_IMPL=solution pytest`."""

import importlib
import json
import os
from pathlib import Path

import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))
DATA = json.loads((Path(__file__).parent / "expected.json").read_text())
REQUESTS = DATA["requests"]


def ask(arrive, prompt, answer):
    return {"arrive": arrive, "prompt": prompt, "answer": answer}


def close(felt, expected):
    assert len(felt) == len(expected)
    for got, want in zip(felt, expected):
        assert got == pytest.approx(want, abs=1e-6)


def test_step_seconds():
    assert impl.step_seconds(0, 0, 0) == pytest.approx(0.008)
    assert impl.step_seconds(8000, 0, 0) == pytest.approx(0.328)
    assert impl.step_seconds(0, 50, 35_000) == pytest.approx(0.008 + 35_000 * 131_072 / 2e12 + 0.002)


def test_move_seconds():
    assert impl.move_seconds(8000, 100) == pytest.approx(0.0838861, abs=1e-6)
    assert impl.move_seconds(8000, 10) == pytest.approx(0.838861, abs=1e-5)


def test_plan_step_with_chunks():
    assert impl.plan_step([700], 256) == [256]
    assert impl.plan_step([100, 700, 50], 256) == [100, 156]
    assert impl.plan_step([100, 156, 50], 256) == [100, 156]
    assert impl.plan_step([], 256) == []


def test_plan_step_with_whole_prompts():
    assert impl.plan_step([9000, 10], 0) == [9000]
    assert impl.plan_step([1000, 1048, 1], 0) == [1000, 1048]
    assert impl.plan_step([1000, 9000, 10], 0) == [1000]
    assert impl.plan_step([], 0) == []


def test_feel():
    assert impl.feel(1.0, [1.5, 1.6, 2.0, 2.1]) == pytest.approx((0.5, 0.4))


def test_shared_alone():
    first, pause = impl.serve_shared([ask(2.0, 500, 3)], 0)[0]
    assert first == pytest.approx(0.028)
    assert pause == pytest.approx(0.008 + 1 / 25_000 + 502 * 131_072 / 2e12)


def test_a_long_prompt_stops_the_others():
    requests = [ask(0, 500, 60), ask(0.1, 8000, 5)]
    whole = impl.serve_shared(requests, 0)
    bites = impl.serve_shared(requests, 256)
    assert whole[0][1] > 0.32
    assert bites[0][1] < 0.02
    assert bites[1][0] > whole[1][0]


@pytest.mark.parametrize("chunk", ["0", "1024", "256"])
def test_shared_like_the_page(chunk):
    close(impl.serve_shared(REQUESTS, int(chunk)), DATA["shared"][chunk])


def test_read_and_move():
    # The second prompt has been read while the first cache was still on its way.
    a = 0.008 + 8000 / 25_000
    move = impl.move_seconds(8000, 10)
    arrived = impl.read_and_move([ask(0, 8000, 5), ask(0, 8000, 5)], 10)
    assert arrived == pytest.approx([a + move, a + 2 * move])
    assert impl.read_and_move([ask(3, 500, 5)], 100) == pytest.approx([3.028 + impl.move_seconds(500, 100)])


@pytest.mark.parametrize("link", ["10", "100"])
def test_split_like_the_page(link):
    close(impl.serve_split(REQUESTS, int(link)), DATA["split"][link])


def test_split_never_pauses_for_long():
    assert max(pause for _, pause in impl.serve_split(REQUESTS, 100)) < 0.03
    assert max(pause for _, pause in impl.serve_shared(REQUESTS, 0)) > 0.3


def test_in_time():
    felt = [(0.5, 0.02), (1.0, 0.03), (1.1, 0.02), (0.2, 0.5)]
    assert impl.in_time(felt, 1.0, 0.03) == 0.5


def test_readers_needed():
    assert impl.readers_needed(15, 6000) == 6
    assert impl.readers_needed(15, 6100) == 7
    assert impl.readers_needed(0.1, 500) == 1


def test_the_requests_are_left_alone():
    before = json.dumps(REQUESTS)
    impl.serve_shared(REQUESTS, 256)
    impl.serve_split(REQUESTS, 100)
    assert json.dumps(REQUESTS) == before
