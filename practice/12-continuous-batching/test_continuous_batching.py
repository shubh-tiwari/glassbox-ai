"""Run with `pytest` (checks starter.py) or `PRACTICE_IMPL=solution pytest`."""

import importlib
import json
import os
from pathlib import Path

import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))
EXPECTED = json.loads((Path(__file__).parent / "expected.json").read_text())
RUNS = {r["name"]: r for r in EXPECTED["runs"]}


def serve(run):
    times = impl.simulate(run["requests"], run["slots"], run["policy"], run["chunk"])
    return times, impl.summarize(run["requests"], times)


def request(arrival):
    return {"arrival": arrival, "prompt": 10, "output": 5}


def test_static_batching_waits_for_every_lane():
    lanes, waiting = [None, request(0)], [request(0)]
    impl.admit(lanes, waiting, 100, "static")
    assert lanes[0] is None and len(waiting) == 1


def test_continuous_batching_fills_any_empty_lane():
    lanes, waiting = [None, request(0)], [request(5), request(6)]
    impl.admit(lanes, waiting, 100, "continuous")
    assert lanes[0]["arrival"] == 5 and len(waiting) == 1


@pytest.mark.parametrize("policy", ["static", "continuous"])
def test_requests_that_have_not_arrived_stay_out(policy):
    lanes, waiting = [None, None], [request(50), request(200)]
    impl.admit(lanes, waiting, 100, policy)
    assert lanes[0]["arrival"] == 50 and lanes[1] is None and len(waiting) == 1


def test_reading_budget_is_first_come_first_served():
    assert impl.share_reading([100, 300, 50], None) == [100, 300, 50]
    assert impl.share_reading([100, 300, 50], 256) == [100, 156, 0]


def test_step_time():
    assert impl.step_time(200, 4) == pytest.approx(42)


@pytest.mark.parametrize("name", RUNS)
def test_schedule_matches_the_visualizer(name):
    run = RUNS[name]
    times, summary = serve(run)
    assert [len(t) for t in times] == [r["output"] for r in run["requests"]]
    assert [t[0] for t in times] == pytest.approx(run["first"])
    assert [t[-1] for t in times] == pytest.approx(run["last"])
    assert summary == pytest.approx(run["summary"])


def test_continuous_batching_writes_more_and_waits_less():
    static, continuous = (serve(RUNS[f"{p}, mixed lengths"])[1] for p in ("static", "continuous"))
    assert continuous["tokens_per_second"] > 1.3 * static["tokens_per_second"]
    assert continuous["mean_first_token"] < static["mean_first_token"] / 2


def test_chunks_shorten_the_pause_a_long_prompt_causes():
    whole, chunks = serve(RUNS["long prompt"])[1], serve(RUNS["long prompt in chunks"])[1]
    assert whole["longest_pause"] > 600 and chunks["longest_pause"] < 50
