"""Run with `pytest` (checks starter.py) or `PRACTICE_IMPL=solution pytest`."""

import importlib
import json
import os
from pathlib import Path

import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))
EXPECTED = json.loads((Path(__file__).parent / "expected.json").read_text())
SCORES = {"send_email": 0.2, "find_mail": 0.7, "add_event": 0, "find_docs": 0.7, "find_people": 0.4}


def test_the_best_come_first():
    assert impl.shortlist(SCORES, 2) == ["find_mail", "find_docs"]


def test_a_score_of_zero_is_never_loaded():
    assert impl.shortlist(SCORES, 10) == ["find_mail", "find_docs", "find_people", "send_email"]


def test_found_at_k():
    cases = [(SCORES, "find_mail"), (SCORES, "find_people"), (SCORES, "add_event"), (SCORES, None), (SCORES, "send_email")]
    assert impl.found_at_k(cases, 1) == 0.25
    assert impl.found_at_k(cases, 3) == 0.5
    assert impl.found_at_k(cases, 10) == 0.75


@pytest.mark.parametrize("case", EXPECTED["choices"], ids=lambda c: c["name"])
def test_chances(case):
    names = [f"tool_{i}" for i in range(len(case["scores"]))]
    got = impl.chances(dict(zip(names, case["scores"])), case["temperature"], case["no_tool"])
    assert [got[name] for name in names] + [got[None]] == pytest.approx(case["chances"], abs=1e-9)


def test_no_tool_loaded_means_no_tool_used():
    assert impl.chances({}, 0.04, 0.25) == {None: 1}


def test_a_long_run_needs_every_step():
    assert impl.chance_of_run([0.9] * 8) == pytest.approx(0.43046721)
    assert impl.chance_of_run([1, 1, 0]) == 0


TOOLS = [("send", "Send mail."), ("find_docs", "Find a page."), ("add", "Add a day."), ("query_kb", "Find help."), ("drop", "Delete.")]


def test_merge():
    given = list(TOOLS)
    assert impl.merge(given, {"query_kb", "find_docs"}, "find") == [("send", "Send mail."), ("find", "Find a page. Find help."), ("add", "Add a day."), ("drop", "Delete.")]
    assert given == TOOLS


@pytest.mark.parametrize("case", EXPECTED["runs"], ids=lambda c: c["name"])
def test_cost_of_a_run(case):
    sizes = {f"tool_{i}": size for i, size in enumerate(case["sizes"])}
    steps = [[f"tool_{i}" for i in step] for step in case["steps"]]
    assert impl.cost_in_front(steps, sizes, case["base"], case["per_step"]) == pytest.approx(case["front"], abs=1e-6)
    assert impl.cost_at_end(steps, sizes, case["base"], case["per_step"]) == pytest.approx(case["end"], abs=1e-6)
