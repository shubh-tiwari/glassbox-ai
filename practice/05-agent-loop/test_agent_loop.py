"""Run with `pytest` (checks starter.py) or `PRACTICE_IMPL=solution pytest`."""

import importlib
import json
import os
from pathlib import Path

import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))
EXPECTED = json.loads((Path(__file__).parent / "expected.json").read_text())


def scripted(*replies):
    """A stand-in for a model: gives the next reply each time and records what it was shown."""
    seen = []

    def model(messages):
        seen.append(list(messages))
        return replies[len(seen) - 1]

    return model, seen


def test_loop_calls_the_tool_and_returns_the_answer():
    model, seen = scripted({"tool": "add", "args": {"a": 2, "b": 3}}, {"answer": "5"})
    answer, messages = impl.run_agent(model, {"add": lambda a, b: a + b}, "What is 2 + 3?")
    assert answer == "5"
    assert [m["role"] for m in messages] == ["user", "assistant", "tool", "assistant"]
    assert messages[2]["content"] == "5"
    assert len(seen[1]) == 3  # on the second turn the model sees the task, its own call and the result


def test_a_failing_tool_does_not_crash_the_loop():
    def broken():
        raise ValueError("disk full")

    model, _ = scripted({"tool": "broken"}, {"tool": "missing"}, {"answer": "gave up"})
    answer, messages = impl.run_agent(model, {"broken": broken}, "try")
    assert answer == "gave up"
    results = [m["content"] for m in messages if m["role"] == "tool"]
    assert results[0].startswith("error:") and "disk full" in results[0]
    assert results[1].startswith("error:")


def test_the_loop_stops_at_max_turns():
    calls = []

    def model(messages):
        calls.append(1)
        return {"tool": "noop"}

    answer, _ = impl.run_agent(model, {"noop": lambda: "ok"}, "loop forever", max_turns=4)
    assert answer is None
    assert len(calls) == 4


@pytest.mark.parametrize("case", EXPECTED["runs"], ids=lambda c: c["name"])
def test_accounting_matches_the_visualizer(case):
    rows, failed_at = impl.simulate(**case["args"])
    assert [row["input"] for row in rows] == case["inputs"]
    assert [row["turn"] for row in rows if row["compacted"]] == case["compacted_turns"]
    assert rows[-1]["cumulative_cost"] == pytest.approx(case["total_cost"])
    assert failed_at == case["failed_at"]


def test_cached_and_new_tokens_add_up_to_the_input():
    rows, _ = impl.simulate(6000, 500, 3000, 10, 128_000, caching=True)
    assert rows[0]["cache_read"] == 0
    assert all(row["cache_read"] + row["cache_write"] == row["input"] for row in rows)
