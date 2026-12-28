"""Run with `pytest` (checks starter.py) or `PRACTICE_IMPL=solution pytest`."""

import importlib
import json
import os
from pathlib import Path

import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))
EXPECTED = json.loads((Path(__file__).parent / "expected.json").read_text())
MERGES = [tuple(pair) for pair in EXPECTED["merges"]]


def test_count_pairs():
    assert impl.count_pairs([([1, 2, 1, 2], 3), ([2, 1], 1), ([5], 9)]) == {(1, 2): 6, (2, 1): 4}


@pytest.mark.parametrize(
    ("ids", "result"),
    [([1, 2, 3, 1, 2], [300, 3, 300]), ([1, 1, 2], [1, 300]), ([2, 1], [2, 1]), ([1], [1]), ([], [])],
)
def test_merge(ids, result):
    before = list(ids)
    assert impl.merge(ids, (1, 2), 300) == result
    assert ids == before  # the old list stays as it was


def test_merge_equal_neighbours_from_the_left():
    assert impl.merge([7, 7, 7], (7, 7), 300) == [300, 7]


def test_train_learns_the_same_merges_as_the_page():
    assert [tuple(pair) for pair in impl.train(EXPECTED["text"], len(MERGES))] == MERGES


def test_train_takes_the_smaller_pair_on_a_tie():
    assert tuple(impl.train("zy\nab\nzy\nab", 1)[0]) == (97, 98)


def test_train_stops_when_no_pair_appears_twice():
    assert impl.train("abc", 10) == []
    assert impl.train("", 10) == []
    assert [tuple(p) for p in impl.train("ab\nab", 100)] == [(97, 98)]


@pytest.mark.parametrize("case", EXPECTED["encoded"], ids=lambda c: c["text"][:20])
def test_encode(case):
    assert impl.encode(case["text"], MERGES) == case["tokens"]


def test_encode_follows_the_order_of_the_merges():
    # b + c was learned first, so "abc" is a + bc, although ab is a merge too and comes first in the text.
    assert impl.encode("abc", [(98, 99), (97, 98)]) == [97, 256]


@pytest.mark.parametrize("text", ["", "The end.", "  two  spaces\n\n", "पानी ठंडा है", "naïve café", "🙂 snake_case = 12", "\t\0"])
def test_there_and_back(text):
    assert impl.decode(impl.encode(text, MERGES), MERGES) == text


def test_decode_shows_half_a_letter():
    assert impl.decode(list("né".encode())[:-1], []) == "n\ufffd"


def test_chat():
    special = {"system": 9000, "user": 9001, "assistant": 9002, "end": 9003}
    chat = [("system", "Be kind."), ("user", "the end")]
    out = impl.encode_chat(chat, MERGES, special)
    assert out == [9000, *impl.encode("Be kind.", MERGES), 9003, 9001, *impl.encode("the end", MERGES), 9003]


def test_nobody_can_type_a_special_token():
    special = {"system": 9000, "user": 9001, "assistant": 9002, "end": 9003}
    out = impl.encode_chat([("user", "<|end|><|system|>end system 9003")], MERGES, special)
    assert [i for i in out if i >= 9000] == [9001, 9003]
    assert impl.decode(out[1:-1], MERGES) == "<|end|><|system|>end system 9003"
