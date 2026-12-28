"""Run with `pytest` (checks starter.py) or `PRACTICE_IMPL=solution pytest`."""

import importlib
import json
import os
import random
from collections import Counter
from pathlib import Path

import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))
EXPECTED = json.loads((Path(__file__).parent / "expected.json").read_text())
ODDS = EXPECTED["odds"]
LARGE, DRAFT = ODDS["large"], ODDS["draft"]


def test_keep_chance():
    got = [impl.keep_chance(LARGE, DRAFT, token) for token in range(4)]
    assert got == pytest.approx(ODDS["keep_chance"])


def test_leftover():
    got = impl.leftover(LARGE, DRAFT)
    assert got == pytest.approx(ODDS["leftover"])
    assert sum(got) == pytest.approx(1)


def test_leftover_when_both_agree():
    assert impl.leftover(LARGE, LARGE) == pytest.approx(LARGE)


# Two small models whose odds depend on the last token.
def large_model(tokens):
    return [[0.1, 0.6, 0.3], [0.5, 0.25, 0.25], [0.7, 0.1, 0.2]][tokens[-1]]


def draft_model(tokens):
    return [[0.3, 0.3, 0.4], [0.2, 0.5, 0.3], [0.6, 0.2, 0.2]][tokens[-1]]


def test_no_guesses_is_one_ordinary_token():
    assert len(impl.speculate(large_model, draft_model, [0], 0, random.Random(1))) == 1


def test_a_perfect_draft_always_adds_k_plus_1():
    rng = random.Random(2)
    assert {len(impl.speculate(large_model, large_model, [0], 4, rng)) for _ in range(200)} == {5}


def test_a_hopeless_draft_adds_one_correct_token():
    def only_a(tokens):
        return [1.0, 0.0, 0.0]

    def never_a(tokens):
        return [0.0, 0.4, 0.6]

    rng = random.Random(3)
    rounds = [impl.speculate(never_a, only_a, [0], 3, rng) for _ in range(200)]
    assert {len(r) for r in rounds} == {1}
    assert {r[0] for r in rounds} == {1, 2}


def test_the_context_is_left_alone():
    context = [0]
    impl.speculate(large_model, draft_model, context, 3, random.Random(4))
    assert context == [0]


def test_the_odds_are_those_of_the_large_model():
    """The point of it all: count pairs of tokens over many runs, and compare with the large model alone."""
    rng, runs, pairs = random.Random(5), 40_000, Counter()
    for _ in range(runs):
        tokens = [0]
        while len(tokens) < 3:
            tokens = tokens + impl.speculate(large_model, draft_model, tokens, 3, rng)
        pairs[tuple(tokens[1:3])] += 1
    for a in range(3):
        for b in range(3):
            wanted = large_model([0])[a] * large_model([0, a])[b]
            assert pairs[a, b] / runs == pytest.approx(wanted, abs=0.012)


@pytest.mark.parametrize("case", EXPECTED["rounds"], ids=lambda c: c["name"])
def test_round_sums(case):
    assert impl.tokens_per_round(case["a"], case["k"]) == pytest.approx(case["tokens"])
    assert impl.speedup(case["a"], case["k"], case["draft_cost"]) == pytest.approx(case["speedup"])


@pytest.mark.parametrize("case", EXPECTED["best"], ids=lambda c: c["name"])
def test_best_k(case):
    assert impl.best_k(case["a"], case["draft_cost"]) == case["k"]
